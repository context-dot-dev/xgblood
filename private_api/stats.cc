#include <xgboost/c_api.h>
#include <xgboost/context.h>
#include <xgboost/linalg.h>

#include "src/common/stats.h"
#include "xgb.h"
#ifdef XGBOOST_USE_CUDA
#include <cuda_runtime_api.h>
#endif

namespace xgboost::common {
namespace {
void Columns(Context const* ctx, linalg::Matrix<float> const& values, Span<float const> weights,
             linalg::Vector<float>* out) {
  out->SetDevice(ctx->Device());
  auto matrix = values.HostView();
  CHECK(matrix.CContiguous());
  auto x = matrix.Values();
  std::size_t cols = std::max<std::size_t>(values.Shape(1), 1);
  std::vector<double> state(cols + 1);
  CHECK(xgn_mean_state(x.data(), x.size(), weights.data(), weights.size(), state.data(),
                       state.size()));
  if (XGCommunicatorGetWorldSize() > 1)
    CHECK_EQ(XGCommunicatorAllreduce(state.data(), state.size(), 2, 2), 0) << XGBGetLastError();
  out->Reshape(cols);
  auto result = out->HostView().Values();
  CHECK(xgn_mean_value(state.data(), state.size(), result.data(), result.size()))
      << "weights must contain at least one non-zero value.";
}
}  // namespace

void Mean(Context const* ctx, linalg::VectorView<float const> v, linalg::Vector<float>* out) {
  out->SetDevice(ctx->Device());
  out->Reshape(1);
#ifdef XGBOOST_USE_CUDA
  if (v.Device().IsCUDA()) {
    std::vector<float> values(v.Values().size());
    CHECK_EQ(cudaMemcpy(values.data(), v.Values().data(), v.Values().size_bytes(),
                        cudaMemcpyDeviceToHost), cudaSuccess);
    out->HostView()(0) = xgn_mean(values.data(), values.size(), v.Size(), v.Stride(0));
    return;
  }
#endif
  out->HostView()(0) = xgn_mean(v.Values().data(), v.Values().size(), v.Size(), v.Stride(0));
}

void Median(Context const* ctx, linalg::Matrix<float> const& v, HostDeviceVector<float> const& w,
            linalg::Vector<float>* out) {
  out->SetDevice(ctx->Device());
  CHECK(v.HostView().CContiguous());
  out->Reshape(v.Shape(1));
  auto x = v.HostView().Values();
  auto result = out->HostView().Values();
  CHECK(xgn_median(x.data(), x.size(), w.ConstHostSpan().data(), w.Size(), result.data(),
                   result.size()));
}

void SampleMean(Context const* ctx, linalg::Matrix<float> const& v, linalg::Vector<float>* out) {
  Columns(ctx, v, {}, out);
}

void WeightedSampleMean(Context const* ctx, linalg::Matrix<float> const& v,
                        HostDeviceVector<float> const& weights, linalg::Vector<float>* out) {
  CHECK_EQ(v.Shape(0), weights.Size());
  Columns(ctx, v, weights.ConstHostSpan(), out);
}
}  // namespace xgboost::common
