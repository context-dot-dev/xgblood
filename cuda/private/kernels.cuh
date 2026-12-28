#pragma once
#include <cuda_runtime.h>
#include <cstdint>

#include "src/common/cuda_context.cuh"
#include "src/common/device_helpers.cuh"

namespace xgboost::blood {
inline cudaLibrary_t Kernels() {
  static auto lib = [] {
    char const* ptx =
#include "private-kernels.inc"
        ;
    cudaLibrary_t loaded{};
    dh::safe_cuda(cudaLibraryLoadData(&loaded, ptx, nullptr, nullptr, 0, nullptr, nullptr, 0));
    return loaded;
  }();
  return lib;
}

template <typename... Args>
void Launch(Context const* ctx, char const* name, std::size_t n, Args... args) {
  if (!n) return;
  CHECK_LE(n, UINT32_MAX);
  static_assert(((sizeof(Args) == 8) && ...));
  cudaKernel_t fn{};
  dh::safe_cuda(cudaLibraryGetKernel(&fn, Kernels(), name));
  void* params[] = {&args...};
  dh::safe_cuda(cudaLaunchKernel(fn, (n + 127) / 128, 128, params, 0, ctx->CUDACtx()->Stream()));
}
}  // namespace xgboost::blood
