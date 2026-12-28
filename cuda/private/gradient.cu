#include "kernels.cuh"
#include "private-kernels.h"
#include "src/collective/aggregator.h"
#include "src/tree/gpu_hist/leaf_sum.cuh"

namespace xgboost::tree {
static_assert(sizeof(GradientQuantiser) == 4 * sizeof(double));
static_assert(sizeof(GradientPair) == 2 * sizeof(float));
static_assert(sizeof(GradientPairInt64) == 2 * sizeof(int64_t));

GradientQuantiserGroup::GradientQuantiserGroup(Context const* ctx,
                                               linalg::MatrixView<GradientPair const> grad) {
  size_t rows = grad.Shape(0), width = grad.Shape(1);
  auto stream = ctx->CUDACtx()->Stream();
  size_t tiles = std::clamp<size_t>((rows + 127) / 128, 1, 4096);
  dh::DeviceUVector<double> partial(width * tiles * 4), reduced(width * 4);
  blood::Launch(ctx, "gradient_mass", width * tiles, grad.Values().data(), 2 * grad.Values().size(),
                rows, width, grad.Stride(0), grad.Stride(1), tiles, partial.data(), partial.size());
  blood::Launch(ctx, "mass_reduce", reduced.size(), partial.data(), partial.size(), tiles,
                reduced.data(), reduced.size());
  std::vector<double> mass(reduced.size()), scales(reduced.size());
  dh::safe_cuda(cudaMemcpyAsync(mass.data(), reduced.data(), mass.size() * sizeof(double),
                                cudaMemcpyDeviceToHost, stream));
  dh::safe_cuda(cudaStreamSynchronize(stream));
  collective::SafeColl(collective::GlobalSum(ctx, linalg::MakeVec(mass.data(), mass.size())));
  collective::SafeColl(collective::GlobalSum(ctx, linalg::MakeVec(&rows, 1)));
  CHECK(xgn_scales(mass.data(), mass.size(), rows, scales.data(), scales.size()));
  h_quantizers_.reserve(width);
  for (size_t i = 0; i < scales.size(); i += 4)
    h_quantizers_.emplace_back(GradientPairPrecise{scales[i], scales[i + 1]},
                               GradientPairPrecise{scales[i + 2], scales[i + 3]});
  d_quantizers_.resize(width);
  dh::safe_cuda(cudaMemcpyAsync(d_quantizers_.data(), h_quantizers_.data(),
                                width * sizeof(GradientQuantiser), cudaMemcpyHostToDevice, stream));
}

GradientQuantiserGroup::GradientQuantiserGroup(Context const* ctx,
                                               linalg::VectorView<GradientPair const> grad)
    : GradientQuantiserGroup(ctx, linalg::MakeTensorView(ctx, grad.Values(), grad.Size(), 1UL)) {}

void CalcQuantizedGpairs(Context const* ctx, linalg::MatrixView<GradientPair const> grad,
                         common::Span<GradientQuantiser const> scales,
                         linalg::Matrix<GradientPairInt64>* dst) {
  CHECK_EQ(scales.size(), grad.Shape(1));
  if (dst->Empty())
    *dst = linalg::Matrix<GradientPairInt64>{grad.Shape(), ctx->Device(), linalg::kF};
  else
    dst->Reshape(grad.Shape());
  auto out = dst->View(ctx->Device());
  CHECK(out.FContiguous());
  blood::Launch(ctx, "quantise", grad.Size(), grad.Values().data(), 2 * grad.Values().size(),
                grad.Shape(0), grad.Stride(0), grad.Stride(1), scales.data(), 4 * scales.size(),
                out.Values().data(), 2 * out.Size());
}

namespace cuda_impl {
void LeafGradSum(Context const* ctx, std::vector<LeafInfo> const& leaves,
                 common::Span<GradientQuantiser const> scales, RowBuffers<RowIndexT const> ids,
                 linalg::MatrixView<GradientPair const> grad,
                 linalg::MatrixView<GradientPairInt64> out) {
  CHECK_EQ(leaves.size(), out.Shape(0));
  CHECK_EQ(scales.size(), grad.Shape(1));
  CHECK_EQ(scales.size(), out.Shape(1));
  std::vector<uint32_t> spans;
  spans.reserve(leaves.size() * 3);
  for (auto const& leaf : leaves) {
    auto const& node = leaf.node;
    spans.insert(spans.end(), {node.segment.begin, node.segment.end, uint32_t(node.buffer)});
  }
  dh::device_vector<uint32_t> storage(spans);
  blood::Launch(ctx, "leaf_sum", out.Size(), dh::ToSpan(storage).data(), spans.size(),
                ids[0].data(), ids[0].size(), ids[1].data(), ids[1].size(), grad.Values().data(),
                2 * grad.Values().size(), grad.Stride(0), grad.Stride(1), scales.data(),
                4 * scales.size(), out.Stride(0), out.Stride(1), out.Values().data(),
                2 * out.Values().size());
}

void LeafWeight(Context const* ctx, EvalParam const& param,
                TreeEvaluator::SplitEvaluator<EvalParam> evaluator,
                common::Span<bst_node_t const> nodes, common::Span<GradientQuantiser const> scales,
                linalg::MatrixView<GradientPairInt64 const> sums, linalg::MatrixView<float> out) {
  CHECK_EQ(nodes.size(), sums.Shape(0));
  CHECK_EQ(scales.size(), sums.Shape(1));
  CHECK_EQ(out.Shape(0), sums.Shape(0));
  CHECK_EQ(out.Shape(1), sums.Shape(1));
  auto bounds = evaluator.has_constraint ? size_t{UINT32_MAX} * scales.size() : 0;
  blood::Launch(ctx, "leaf_weight", out.Size(), nodes.data(), nodes.size(), evaluator.lower,
                bounds, evaluator.upper, bounds, scales.data(), 4 * scales.size(),
                sums.Values().data(), 2 * sums.Values().size(), sums.Stride(0), sums.Stride(1),
                out.Stride(0), out.Stride(1), double(param.min_child_weight), double(param.reg_alpha),
                double(param.reg_lambda), double(param.max_delta_step), out.Values().data(),
                out.Values().size());
}
}  // namespace cuda_impl
}  // namespace xgboost::tree
