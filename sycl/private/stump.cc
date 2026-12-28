#include "plugin/sycl/device_manager.h"
#include "src/tree/fit_stump.h"
#include "xgb.h"

namespace xgboost::tree {
void FitStumpSycl(Context const* ctx, linalg::Matrix<GradientPair> const& gpair,
                  bst_target_t width, linalg::Vector<float>* out) {
  sycl::DeviceManager manager;
  auto queue = manager.GetQueue(ctx->Device());
  static_assert(sizeof(GradientPair) == 2 * sizeof(float));
  std::vector<float> pairs(2 * gpair.Size()), weights(width);
  auto input = gpair.View(ctx->Device());
  queue->memcpy(pairs.data(), input.Values().data(), pairs.size() * sizeof(float)).wait_and_throw();
  CHECK(xgn_fit_stump(pairs.data(), pairs.size(), weights.data(), weights.size()));
  out->SetDevice(ctx->Device());
  out->Reshape(width);
  queue->memcpy(out->Data()->DevicePointer(), weights.data(), width * sizeof(float)).wait_and_throw();
}
}  // namespace xgboost::tree


namespace xgboost::blood {
void SubmitHostUpdate(DeviceOrd device, std::function<void()> update) {
  sycl::DeviceManager manager;
  auto queue = manager.GetQueue(device);
  std::exception_ptr error;
  queue->submit([&](::sycl::handler& h) {
    h.host_task([&] {
      try {
        update();
      } catch (...) {
        error = std::current_exception();
      }
    });
  }).wait_and_throw();
  if (error) std::rethrow_exception(error);
}
}  // namespace xgboost::blood
