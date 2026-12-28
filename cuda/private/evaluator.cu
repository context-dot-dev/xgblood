#include <thrust/logical.h>
#include <thrust/sequence.h>
#include <thrust/sort.h>
#include "kernels.cuh"
#include "src/tree/gpu_hist/evaluate_splits.cuh"

namespace xgboost::tree {
void GPUHistEvaluator::Reset(Context const* ctx, common::Span<uint32_t const> offsets,
                             bst_bin_t bins, common::Span<FeatureType const> types, bool categorical,
                             TrainParam const& param, bst_target_t width) {
  CHECK(!offsets.empty());
  CHECK_GT(width, 0);
  auto cols = static_cast<bst_feature_t>(offsets.size() - 1);
  tree_evaluator_ = std::make_unique<TreeEvaluator>(param, cols, ctx->Device(), width);
  interaction_constraints_.Reset(ctx, param, cols);
  feature_idx_.clear();
  if (!categorical || types.empty() || !bins) return;
  auto first = dh::make_counting_iterator<bst_feature_t>(0);
  auto limit = param.max_cat_to_onehot;
  auto gpu = ctx->CUDACtx();
  bool partition = thrust::any_of(gpu->CTP(), first, first + cols, [=] __device__(bst_feature_t f) {
    auto count = offsets[f + 1] - offsets[f];
    return count && common::IsCat(types, f) && !common::UseOneHot(count, limit);
  });
  if (!partition) return;
  feature_idx_.resize(bins);
  auto features = feature_idx_.data();
  dh::LaunchN(cols, gpu->Stream(), [=] __device__(size_t col) {
    for (auto i = offsets[col]; i < offsets[col + 1]; ++i) features[i] = col;
  });
}

common::Span<bst_bin_t const> GPUHistEvaluator::SortHistogram(
    Context const* ctx, common::Span<EvaluateSplitInputs const> nodes,
    EvaluateSplitSharedInputs const& shared) {
  if (feature_idx_.empty() || nodes.empty()) return {};
  auto gpu = ctx->CUDACtx();
  size_t bins = shared.n_total_bins_per_target;
  CHECK_EQ(feature_idx_.size(), bins);
  sorted_idx_.resize(nodes.size() * bins);
  std::vector<EvaluateSplitInputs> descriptors(nodes.size());
  dh::safe_cuda(cudaMemcpyAsync(descriptors.data(), nodes.data(), nodes.size_bytes(),
                                cudaMemcpyDeviceToHost, gpu->Stream()));
  gpu->Stream().Sync();
  dh::DeviceUVector<double> keys(bins);
  auto scores = keys.data();
  auto features = feature_idx_.data();
  auto masks = interaction_constraints_.FeatureMasks();
  for (size_t i = 0; i < nodes.size(); ++i) {
    auto item = descriptors[i];
    blood::Launch(ctx, "projected_weight", bins, item.histogram.data(), 2 * item.histogram.size(),
                  item.parent_sum.data(), 2 * item.parent_sum.size(), shared.roundings.data(),
                  4 * shared.roundings.size(), scores, bins);
    auto first = sorted_idx_.data() + i * bins;
    thrust::sequence(gpu->CTP(), first, first + bins);
    thrust::stable_sort(gpu->CTP(), first, first + bins, [=] __device__(bst_bin_t a, bst_bin_t b) {
      auto f = features[a];
      if (f != features[b]) return f < features[b];
      if (shared.FeatSplitKind(f) != SplitKind::kPartition || !masks.Allows(item.parent, f))
        return false;
      return scores[a] < scores[b];
    });
  }
  return dh::ToSpan(sorted_idx_);
}
}  // namespace xgboost::tree
