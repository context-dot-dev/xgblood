#pragma once

#include <xgboost/c_api.h>
#include <xgboost/learner.h>

#include <memory>
#include <stdexcept>
#include <vector>

#include "real.h"

namespace xgboost::blood {
using Mat = std::shared_ptr<DMatrix>;

inline void Check(int rc) {
  if (rc != 0) throw dmlc::Error(XGBGetLastError());
}

DMatrixHandle Native(DMatrix const* matrix);
void Sync(DMatrix const* matrix);
Mat AdoptMatrix(DMatrixHandle handle, bool proxy);
Learner* AdoptBooster(BoosterHandle handle);
BoosterHandle Booster(BoosterHandle handle);

inline DMatrixHandle Matrix(DMatrixHandle handle) {
  return handle ? Native(static_cast<Mat*>(handle)->get()) : nullptr;
}

inline std::vector<DMatrixHandle> Matrices(const DMatrixHandle* handles, bst_ulong n) {
  std::vector<DMatrixHandle> out;
  if (handles) {
    out.reserve(n);
    for (bst_ulong i = 0; i < n; ++i) out.push_back(Matrix(handles[i]));
  }
  return out;
}
}  // namespace xgboost::blood
