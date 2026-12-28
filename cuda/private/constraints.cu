#include "kernels.cuh"
#include "src/common/optional_weight.h"
#include "src/tree/constraints.h"
#include "src/tree/gpu_hist/evaluate_splits.cuh"

namespace xgboost {
using Constraints = FeatureInteractionConstraintDevice;

Constraints::State::State(Context const* ctx, std::string const& spec, bst_feature_t width)
    : constraints{spec}, n_multiprocessors{0} {
  std::vector<std::vector<bst_feature_t>> sets;
  ParseInteractionConstraint(spec, &sets);
  std::vector<GroupId> ids;
  std::vector<bst_feature_t> columns;
  std::vector<size_t> starts{0}, offsets(width + 1, 0);
  for (auto& set : sets) {
    std::sort(set.begin(), set.end());
    set.erase(std::unique(set.begin(), set.end()), set.end());
    for (auto f : set) {
      CHECK_LT(f, width);
      ++offsets[f + 1];
    }
    columns.insert(columns.end(), set.begin(), set.end());
    starts.push_back(columns.size());
  }
  ids.resize(columns.size());
  for (size_t f = 1; f < offsets.size(); ++f) {
    max_groups_per_feature = std::max(max_groups_per_feature, offsets[f]);
    offsets[f] += offsets[f - 1];
  }
  auto cursor = offsets;
  for (size_t g = 0; g < sets.size(); ++g) {
    for (auto f : sets[g]) ids[cursor[f]++] = g;
  }
  auto stream = ctx->CUDACtx()->Stream();
  dh::CopyTo(ids, &groups, stream);
  dh::CopyTo(offsets, &feature_ptr, stream);
  dh::CopyTo(columns, &members, stream);
  dh::CopyTo(starts, &group_ptr, stream);
  stream.Sync();
}

bst_feature_t Constraints::Features() const {
  if (!state_) return 0;
  return state_->feature_ptr.size() - 1;
}

void Constraints::Reset(Context const* ctx, tree::TrainParam const& p, bst_feature_t width) {
  auto const& spec = p.interaction_constraints;
  if (spec.empty()) {
    state_.reset();
    return;
  }
  if (!state_ || Features() != width || state_->constraints != spec) state_.emplace(ctx, spec, width);
  auto& state = *state_;
  state.n_nodes = p.MaxNodes();
  state.node_groups.clear();
  state.node_constraints.clear();
  state.node_constraints.resize(LBitField64::ComputeStorageSize(width) * state.n_nodes, 0,
                                 ctx->CUDACtx()->Stream());
}

void Constraints::Update(Context const* ctx, common::Span<tree::EvaluateSplitInputs const> nodes,
                         common::Span<tree::GPUExpandEntry const> splits, bst_node_t last) {
  if (!state_ || nodes.empty()) return;
  auto& s = *state_;
  CHECK_EQ(nodes.size(), splits.size());
  CHECK_LT(last, s.n_nodes);
  auto stream = ctx->CUDACtx()->Stream();
  size_t width = LBitField64::ComputeStorageSize(s.group_ptr.size() - 1);
  auto n = (last + 1) * width;
  if (s.node_groups.size() < n) s.node_groups.resize(n, 0, stream);
  dh::DeviceUVector<int32_t> path(nodes.size() * 3);
  auto data = path.data();
  dh::LaunchN(nodes.size(), stream, [=] __device__(size_t i) {
    data[3 * i] = splits[i].nidx;
    data[3 * i + 1] = splits[i].split.loss_chg > 0 ? splits[i].findex : -1;
    data[3 * i + 2] = nodes[i].parent;
  });
  auto fp = dh::ToSpan(s.feature_ptr);
  auto g = dh::ToSpan(s.groups);
  auto gp = dh::ToSpan(s.group_ptr);
  auto f = dh::ToSpan(s.members);
  auto masks = FeatureMasks();
  if (width)
    blood::Launch(ctx, "active_groups", nodes.size(), data, path.size(), fp.data(), fp.size(),
                  g.data(), g.size(), width, s.node_groups.data(), s.node_groups.size());
  blood::Launch(ctx, "active_features", nodes.size(), data, path.size(), fp.data(), fp.size(),
                g.data(), g.size(), gp.data(), gp.size(), f.data(), f.size(), s.node_groups.data(),
                s.node_groups.size(), width, masks.words_per_node, masks.words.data(), masks.words.size());
}

namespace linalg::cuda_impl {
void SmallHistogram(Context const* ctx, MatrixView<float const> labels,
                    common::OptionalWeights const& weights, VectorView<float> bins) {
  CHECK(labels.Contiguous());
  blood::Launch(ctx, "class_bins", bins.Size(), labels.Values().data(), labels.Size(),
                weights.Data(), weights.Size(), double(weights.dft), bins.Stride(0),
                bins.Values().data(), bins.Values().size());
}
}  // namespace linalg::cuda_impl
}  // namespace xgboost
