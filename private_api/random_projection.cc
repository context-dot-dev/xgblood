#include <xgboost/c_api.h>

#include "src/common/kernel.h"
#include "src/common/linalg_op.h"
#include "src/gbm/random_projection.h"
#include "xgb.h"
#ifdef XGBOOST_USE_CUDA
#include <cuda_runtime_api.h>
#endif

namespace xgboost::gbm {
linalg::Matrix<double> MakeRandomProjection(Context const* ctx, std::size_t targets,
                                            std::size_t components) {
  CHECK_GT(components, 0);
  CHECK_LE(components, targets);
  CHECK_LE(targets, SIZE_MAX / components);
  uint32_t seed = ctx->Rng()();
  if (XGCommunicatorGetWorldSize() > 1)
    CHECK_EQ(XGCommunicatorBroadcast(&seed, sizeof(seed), 0), 0) << XGBGetLastError();
  auto cpu = ctx->MakeCPU();
  auto basis = linalg::Empty<double>(&cpu, targets, components);
  auto out = basis.HostView().Values();
  CHECK(xgn_projection_basis(targets, components, seed, out.data(), out.size()));
  return basis;
}

namespace {
void Project(Context const* ctx, linalg::MatrixView<GradientPair const> input,
             linalg::MatrixView<double const> basis, linalg::MatrixView<GradientPair> output) {
#ifdef XGBOOST_USE_CUDA
  if (ctx->IsCUDA()) {
    CHECK(input.CContiguous() && output.CContiguous() && basis.CContiguous());
    static_assert(sizeof(GradientPair) == 2 * sizeof(float));
    std::vector<float> in(input.Size() * 2), result(output.Size() * 2);
    std::vector<double> matrix(basis.Size());
    CHECK_EQ(cudaMemcpy(in.data(), input.Values().data(), input.Values().size_bytes(),
                        cudaMemcpyDeviceToHost), cudaSuccess);
    CHECK_EQ(cudaMemcpy(matrix.data(), basis.Values().data(), basis.Values().size_bytes(),
                        cudaMemcpyDeviceToHost), cudaSuccess);
    CHECK(xgn_project(in.data(), in.size(), matrix.data(), matrix.size(), basis.Shape(0),
                      basis.Shape(1), result.data(), result.size()));
    CHECK_EQ(cudaMemcpy(output.Values().data(), result.data(), output.Values().size_bytes(),
                        cudaMemcpyHostToDevice), cudaSuccess);
    return;
  }
#endif
  CHECK_EQ(input.Shape(0), output.Shape(0));
  CHECK_EQ(input.Shape(1), basis.Shape(0));
  CHECK_EQ(output.Shape(1), basis.Shape(1));
  std::vector<float> pairs, result(2 * output.Size());
  pairs.reserve(2 * input.Size());
  for (auto it = linalg::cbegin(input); it != linalg::cend(input); ++it) {
    pairs.push_back((*it).GetGrad());
    pairs.push_back((*it).GetHess());
  }
  std::vector<double> matrix(linalg::cbegin(basis), linalg::cend(basis));
  CHECK(xgn_project(pairs.data(), pairs.size(), matrix.data(), matrix.size(), basis.Shape(0),
                    basis.Shape(1), result.data(), result.size()));
  auto it = linalg::begin(output);
  for (std::size_t i = 0; i < result.size(); i += 2)
    *it++ = GradientPair{result[i], result[i + 1]};
}

common::KernelRegistration<ProjectGradientKernel> const kProjection{DeviceOrd::kCPU, &Project};
#ifdef XGBOOST_USE_CUDA
common::KernelRegistration<ProjectGradientKernel> const kCudaProjection{DeviceOrd::kCUDA, &Project};
#endif
}  // namespace
}  // namespace xgboost::gbm
