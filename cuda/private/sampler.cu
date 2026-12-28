#include <thrust/sort.h>
#include "kernels.cuh"
#include "private-kernels.h"
#include "src/tree/gpu_hist/sampler.cuh"
#include "src/tree/param.h"

namespace xgboost::tree::cuda_impl {
size_t CalculateThresholdIndex(Context const* ctx, common::Span<float> sorted,
                               common::Span<float> scratch, bst_idx_t rows, bst_idx_t budget) {
  CHECK_EQ(sorted.size(), rows + 1);
  CHECK_EQ(scratch.size(), rows);
  CHECK_LE(budget, rows);
  auto stream = ctx->CUDACtx()->Stream();
  std::vector<float> host(rows + 1);
  dh::safe_cuda(cudaMemcpyAsync(host.data(), sorted.data(), rows * sizeof(float),
                                cudaMemcpyDeviceToHost, stream));
  dh::safe_cuda(cudaStreamSynchronize(stream));
  auto pos = xgn_sampling_threshold(host.data(), host.size(), budget);
  CHECK_LE(pos, rows);
  dh::safe_cuda(cudaMemcpyAsync(sorted.data() + pos, &host[pos], sizeof(float),
                                cudaMemcpyHostToDevice, stream));
  return pos;
}

namespace {
template <typename T>
void Apply(Context const* ctx, SamplingInfo info, linalg::MatrixView<T> pairs) {
  auto rows = pairs.Shape(0);
  if (!rows) return;
  dh::DeviceUVector<float> factors(rows);
  auto data = factors.data();
  dh::LaunchN(rows, ctx->CUDACtx()->Stream(), [=] __device__(size_t i) {
    float p = info.Probability(i);
    data[i] = !info.IsSampled(i, p) ? 0.0f
              : p >= 1 || info.method == SamplingMethod::kUniform ? 1.0f
                                                                   : 1.0f / p;
  });
  auto kernel = std::is_same_v<T, GradientPairInt64> ? "sample_fixed" : "sample_float";
  blood::Launch(ctx, kernel, rows, data, rows, pairs.Stride(0), pairs.Stride(1), pairs.Shape(1),
                pairs.Values().data(), 2 * pairs.Values().size());
}
}  // namespace

void UniformSampling::Sample(Context const* ctx, linalg::MatrixView<GradientPairInt64> pairs,
                             common::Span<GradientQuantiser const>) {
  CHECK_EQ(pairs.Shape(0), n_samples_);
  seed_ = ctx->Rng()();
  Apply(ctx, GetSamplingInfo(), pairs);
}
void UniformSampling::ApplySampling(Context const* ctx, linalg::Matrix<GradientPair>* values) {
  CHECK_EQ(values->Shape(0), n_samples_);
  Apply(ctx, GetSamplingInfo(), values->View(ctx->Device()));
}

GradientBasedSampling::GradientBasedSampling(size_t n, float ratio)
    : subsample_{ratio}, reg_abs_grad_(n), thresholds_(n + 1), grad_csum_(n) {}

SamplingInfo GradientBasedSampling::GetSamplingInfo() const {
  return {SamplingMethod::kGradientBased, subsample_, seed_, dh::ToSpan(thresholds_),
          dh::ToSpan(reg_abs_grad_), threshold_index_};
}

void GradientBasedSampling::Sample(Context const* ctx, linalg::MatrixView<GradientPairInt64> pairs,
                                   common::Span<GradientQuantiser const> scales) {
  size_t rows = pairs.Shape(0);
  CHECK_EQ(rows, reg_abs_grad_.size());
  CHECK_EQ(pairs.Shape(1), scales.size());
  seed_ = ctx->Rng()();
  auto mass = dh::ToSpan(reg_abs_grad_);
  auto sorted = dh::ToSpan(thresholds_);
  blood::Launch(ctx, "row_energy", rows, pairs.Values().data(), 2 * pairs.Values().size(),
                pairs.Stride(0), pairs.Stride(1), scales.data(), 4 * scales.size(), mass.data(), rows);
  auto gpu = ctx->CUDACtx();
  dh::LaunchN(rows, gpu->Stream(), [=] __device__(size_t i) {
    sorted[i] = mass[i] = sqrtf(mass[i]);
  });
  thrust::sort(gpu->TP(), thresholds_.begin(), thresholds_.begin() + rows);
  threshold_index_ = CalculateThresholdIndex(ctx, sorted, dh::ToSpan(grad_csum_), rows,
                                              static_cast<bst_idx_t>(rows * subsample_));
  Apply(ctx, GetSamplingInfo(), pairs);
}

void GradientBasedSampling::ApplySampling(Context const* ctx, linalg::Matrix<GradientPair>* values) {
  CHECK_EQ(values->Shape(0), reg_abs_grad_.size());
  Apply(ctx, GetSamplingInfo(), values->View(ctx->Device()));
}

Sampler::Sampler(bst_idx_t rows, float ratio, int method) {
  if (ratio >= 1.0f)
    strategy_ = std::make_unique<SamplingStrategy>();
  else if (method == TrainParam::kUniform)
    strategy_ = std::make_unique<UniformSampling>(rows, ratio);
  else {
    CHECK_EQ(method, TrainParam::kGradientBased);
    strategy_ = std::make_unique<GradientBasedSampling>(rows, ratio);
  }
}

void Sampler::Sample(Context const* ctx, linalg::MatrixView<GradientPairInt64> pairs,
                     common::Span<GradientQuantiser const> scales) {
  strategy_->Sample(ctx, pairs, scales);
}

void Sampler::ApplySampling(Context const* ctx, linalg::Matrix<GradientPair>* values) {
  strategy_->ApplySampling(ctx, values);
}

SamplingInfo Sampler::GetSamplingInfo() const { return strategy_->GetSamplingInfo(); }
}  // namespace xgboost::tree::cuda_impl
