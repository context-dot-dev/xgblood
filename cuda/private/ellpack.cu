#include "src/data/ellpack_page.cuh"
#include "src/data/gradient_index.h"

namespace xgboost::blood {
// Preserve the Blood cut boundaries when moving a histogram index to the device.
std::shared_ptr<EllpackPage> Compress(Context const* ctx, GHistIndexMatrix const& index,
                                     HostDeviceVector<FeatureType> const& features) {
  auto page = std::make_shared<EllpackPage>();
  features.SetDevice(ctx->Device());
  *page->Impl() = EllpackPageImpl{ctx, index, features.ConstDeviceSpan()};
  return page;
}
}  // namespace xgboost::blood
