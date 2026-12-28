#include "kernels.cuh"
#include "src/tree/gpu_hist/evaluate_splits.cuh"
#include "src/tree/hist/scan_bins.h"
#include "src/tree/split_gain.h"
#include "xgboost/tree_model.h"

namespace xgboost::tree {
namespace {
struct BinScan {
  EvaluateSplitInputs node;
  EvaluateSplitSharedInputs shared;
  GradientPairInt64 const* prefix;
  bst_feature_t feature;
  bst_bin_t begin, end;
  SplitKind kind;

  __device__ GradientPairInt64 Sum(bst_bin_t bin, DefaultDirection dir, size_t t) const {
    size_t start = t * shared.n_total_bins_per_target;
    auto p = prefix + start;
    if (kind == SplitKind::kOneHot) {
      auto pair = node.histogram[start + bin];
      return dir == kLeftDir ? pair : p[end - 1] - pair;
    }
    bool forward = (kind == SplitKind::kNumerical) == (dir == kRightDir);
    if (forward) return p[bin];
    return bin == begin ? p[end - 1] : p[end - 1] - p[bin - 1];
  }

  __device__ DeviceSplitCandidate Best(TreeEvaluator::SplitEvaluator<EvalParam> evaluator) const {
    DeviceSplitCandidate best;
    if (begin >= end) return best;
    auto targets = shared.Targets();
    QuantizedGradientSum<common::dynamic_extent> parent{node.parent_sum.data(), shared.roundings};
    double base = evaluator.CalcGain(node.nidx, shared.param, parent);
    auto count = end - begin;
    bool reverse = kind == SplitKind::kPartition;
    if (reverse) count = PartitionScanSize(count, shared.param.max_cat_threshold);
    if (!reverse && !shared.is_dense) {
      for (size_t t = 0; t < targets; ++t)
        if (!(prefix[t * shared.n_total_bins_per_target + end - 1] == node.parent_sum[t]))
          reverse = true;
    }
    auto dir = kind == SplitKind::kNumerical ? kRightDir : kLeftDir;
    for (int pass = 0; pass <= int(reverse); ++pass) {
      for (int k = 0; k < count; ++k) {
        auto bin = pass && kind != SplitKind::kOneHot ? end - 1 - k : begin + k;
        double gain = 0, lh = 0, rh = 0;
        for (size_t t = 0; t < targets; ++t) {
          auto child = Sum(bin, dir, t);
          auto left = dir == kRightDir ? child : node.parent_sum[t] - child;
          auto a = shared.roundings[t].ToFloatingPoint(left);
          auto b = shared.roundings[t].ToFloatingPoint(node.parent_sum[t] - left);
          lh += a.GetHess();
          rh += b.GetHess();
          gain += evaluator.CalcTargetSplitGain(shared.param, node.nidx, feature, t, targets == 1,
                                                 a, b);
        }
        float delta = gain - base;
        if (isfinite(delta) && IsValidSplit(shared.param, lh, rh, targets))
          best.Update(delta, bin, dir, kind);
      }
      dir = dir == kRightDir ? kLeftDir : kRightDir;
    }
    best.loss_chg = ThresholdLossChange(best.loss_chg, base, targets);
    return best;
  }
};

__device__ BinScan Scan(EvaluateSplitInputs node, EvaluateSplitSharedInputs shared,
                        GradientPairInt64 const* prefix, bst_feature_t feature) {
  return {node, shared, prefix, feature, static_cast<bst_bin_t>(shared.feature_segments[feature]),
          static_cast<bst_bin_t>(shared.feature_segments[feature + 1]), shared.FeatSplitKind(feature)};
}
}  // namespace

void GPUHistEvaluator::EvaluateSplits(Context const* ctx, common::Span<EvaluateSplitInputs const> nodes,
                                      EvaluateSplitSharedInputs const& shared, bst_node_t last,
                                      common::Span<GPUExpandEntry> out) {
  CHECK_EQ(nodes.size(), out.size());
  if (nodes.empty()) return;
  auto stream = ctx->CUDACtx()->Stream();
  auto width = shared.Targets();
  auto bins = static_cast<size_t>(shared.n_total_bins_per_target);
  CHECK_EQ(width, Targets());
  node_cat_storage_size_ = shared.cat_storage_size;
  Grow(&node_weights_, last, 3 * width);
  Grow(&split_sums_, last, width);
  Grow(&split_cats_, last, node_cat_storage_size_);
  auto sums = dh::ToSpan(split_sums_);
  auto cats = dh::ToSpan(split_cats_);
  auto weights = GetNodeWeights();
  auto order = SortHistogram(ctx, nodes, shared);
  auto masks = interaction_constraints_.FeatureMasks();
  auto evaluator = GetEvaluator();
  std::vector<EvaluateSplitInputs> descriptors(nodes.size());
  dh::safe_cuda(cudaMemcpyAsync(descriptors.data(), nodes.data(), nodes.size_bytes(),
                                cudaMemcpyDeviceToHost, stream));
  stream.Sync();
  scan_sums_.resize(bins * width);
  auto prefix = scan_sums_.data();
  dh::DeviceUVector<DeviceSplitCandidate> best(shared.max_active_feature);
  auto results = best.data();
  for (size_t i = 0; i < nodes.size(); ++i) {
    auto node = descriptors[i];
    auto sorted = order.empty() ? order : order.subspan(i * bins, bins);
    auto segments = shared.feature_segments;
    auto cols = node.feature_set.size();
    CHECK_LE(cols, shared.max_active_feature);
    if (bins && cols) {
      blood::Launch(ctx, "feature_scan", (segments.size() - 1) * width, node.histogram.data(),
                    2 * node.histogram.size(), segments.data(), segments.size(), sorted.data(),
                    sorted.size(), bins, prefix, 2 * scan_sums_.size());
      dh::LaunchN(cols, stream, [=] __device__(size_t j) {
        auto f = node.feature_set[j];
        results[j] = masks.Allows(node.parent, f) ? Scan(node, shared, prefix, f).Best(evaluator)
                                                : DeviceSplitCandidate{};
      });
    }
    dh::LaunchN(1, stream, [=] __device__(size_t) {
      auto id = node.nidx;
      GPUExpandEntry winner{id, node.depth};
      for (size_t j = 0; bins && j < cols; ++j) {
        if (results[j].loss_chg > winner.split.loss_chg) {
          winner.split = results[j];
          winner.findex = node.feature_set[j];
        }
      }
      auto split = winner.split;
      for (size_t t = 0; t < width; ++t) {
        auto scale = shared.roundings[t];
        auto parent = scale.ToFloatingPoint(node.parent_sum[t]);
        weights.Base(id)[t] = evaluator.CalcWeight(id, t, shared.param, parent);
        if (winner.findex < 0) {
          winner.left_hess += parent.GetHess();
          continue;
        }
        auto scan = Scan(node, shared, prefix, winner.findex);
        auto child = scan.Sum(split.bin, split.dir, t);
        sums[id * width + t] = child;
        auto left = split.dir == kRightDir ? child : node.parent_sum[t] - child;
        auto a = scale.ToFloatingPoint(left);
        auto b = scale.ToFloatingPoint(node.parent_sum[t] - left);
        auto [lw, rw] = evaluator.CalcSplitWeights(shared.param, id, winner.findex, t, a, b);
        weights.Left(id)[t] = lw;
        weights.Right(id)[t] = rw;
        winner.left_hess += a.GetHess();
        winner.right_hess += b.GetHess();
      }
      if (winner.findex >= 0) {
        auto start = static_cast<bst_bin_t>(shared.feature_segments[winner.findex]);
        if (split.kind == SplitKind::kNumerical) {
          auto cut = split.bin - (split.dir == kLeftDir);
          winner.fvalue = cut < start ? -INFINITY : shared.feature_values[cut];
        } else {
          winner.fvalue = NAN;
          auto n = shared.cat_storage_size;
          auto bits = cats.subspan(id * n, n);
          for (size_t b = 0; b < n; ++b) bits[b] = 0;
          common::CatBitField flags{bits};
          bool one = split.kind == SplitKind::kOneHot;
          auto count = one ? 1 : PartitionRightSize(split.bin - start, split.dir == kLeftDir);
          for (bst_bin_t k = 0; k < count; ++k) {
            auto bin = one ? split.bin : sorted[start + k];
            flags.Set(common::AsCat(shared.feature_values[bin]));
          }
        }
      }
      out[i] = winner;
    });
  }
  interaction_constraints_.Update(ctx, nodes, out, last);
}

void GPUHistEvaluator::CopyToHost(Context const* ctx, bst_node_t first, bst_node_t last) {
  CHECK_GE(first, 0);
  CHECK_LE(first, last);
  auto stream = ctx->CUDACtx()->Stream();
  auto retrieve = [&](auto const& src, auto& dst, size_t stride) {
    if (!stride) return;
    size_t offset = stride * first;
    size_t n = stride * (last - first + 1);
    CHECK_LE(offset + n, src.size());
    if (dst.size() < offset + n) dst.resize(offset + n);
    dh::safe_cuda(cudaMemcpyAsync(dst.data() + offset, src.data() + offset, n * sizeof(*dst.data()),
                                  cudaMemcpyDeviceToHost, stream));
  };
  retrieve(node_weights_, h_node_weights_, 3 * Targets());
  retrieve(split_cats_, h_split_cats_, node_cat_storage_size_);
}

void GPUHistEvaluator::ApplyTreeSplit(Context const* ctx, RegTree const* tree,
                                      common::Span<GPUExpandEntry const> candidates) {
  if (candidates.empty()) return;
  auto host = h_splits_.GetSpan<NodeSplit>(candidates.size());
  bst_node_t last = 0;
  for (size_t i = 0; i < candidates.size(); ++i) {
    auto const& entry = candidates[i];
    auto id = entry.nidx;
    host[i] = {id, tree->LeftChild(id), tree->RightChild(id),
               static_cast<bst_feature_t>(entry.findex), entry.split.dir};
    last = std::max(last, std::max(host[i].left_nidx, host[i].right_nidx));
  }
  auto stream = ctx->CUDACtx()->Stream();
  d_splits_.resize(host.size());
  auto records = d_splits_.data();
  dh::safe_cuda(cudaMemcpyAsync(records, host.data(), host.size_bytes(), cudaMemcpyHostToDevice,
                                stream));
  auto weights = GetNodeWeights();
  tree_evaluator_->AddSplits(host.size(), last, [=] XGBOOST_DEVICE(size_t i, bst_target_t t) {
    auto node = records[i];
    return TreeEvaluator::SplitBounds{node.nidx, node.left_nidx, node.right_nidx, node.fidx,
                                      weights.Left(node.nidx)[t], weights.Right(node.nidx)[t]};
  });
  AllocNodeSum(last);
  auto sum = node_sums_.data();
  auto child = split_sums_.data();
  auto width = Targets();
  dh::LaunchN(host.size() * width, stream, [=] __device__(size_t index) {
    auto node = records[index / width];
    auto t = index % width;
    auto parent = node.nidx * width + t;
    auto left = node.dir == kRightDir ? child[parent] : sum[parent] - child[parent];
    sum[node.left_nidx * width + t] = left;
    sum[node.right_nidx * width + t] = sum[parent] - left;
  });
}
}  // namespace xgboost::tree
