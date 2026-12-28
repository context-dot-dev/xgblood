#include "src/common/numeric.h"
#include "xgb.h"

namespace xgboost::common {
double Reduce(Context const*, HostDeviceVector<float> const& values) {
  auto const& host = values.ConstHostVector();
  return xgn_sum(host.data(), host.size());
}
}  // namespace xgboost::common
