#include "src/common/cuda_context.cuh"
#include "src/collective/comm.cuh"
#include "src/collective/comm_group.h"

namespace xgboost::collective {
Comm::Comm(std::string const& host, int port, std::chrono::seconds timeout, int retry,
           std::string task) {
  tracker_ = proto::PeerInfo{host, port, -1};
  timeout_ = timeout;
  retry_ = retry;
  task_id_ = std::move(task);
}

Comm* DeviceComm(Context const* ctx, Comm const& host, std::shared_ptr<Coll> coll) {
  return new NCCLComm(ctx, host, std::move(coll), DefaultNcclName());
}

std::shared_ptr<Coll> CommGroup::Backend(DeviceOrd device) const {
  if (device.IsCPU()) return backend_;
  CHECK(device.IsCUDA());
  if (!gpu_coll_) gpu_coll_.reset(backend_->MakeCUDAVar());
  return gpu_coll_;
}

Comm const& CommGroup::Ctx(Context const* ctx, DeviceOrd device) const {
  if (device.IsCPU()) return *comm_;
  CHECK(device.IsCUDA() && ctx->IsCUDA());
  if (!gpu_comm_ || gpu_comm_->World() != comm_->World())
    gpu_comm_.reset(comm_->MakeCUDAVar(ctx, backend_));
  return *gpu_comm_;
}
}  // namespace xgboost::collective
