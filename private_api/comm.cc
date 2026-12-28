#include <xgboost/c_api.h>
#include <xgboost/context.h>
#include <algorithm>
#include <cstring>

#include "src/collective/comm_group.h"

namespace xgboost::collective {
#ifdef XGBOOST_USE_NCCL
Comm* DeviceComm(Context const*, Comm const&, std::shared_ptr<Coll>);
#endif

namespace {
Result Status(int rc) { return rc == 0 ? Success() : Fail(XGBGetLastError()); }

class Host final : public HostComm {
 public:
  Host() {
    rank_ = XGCommunicatorGetRank();
    auto n = XGCommunicatorGetWorldSize();
    world_ = n > 1 ? n : -1;
  }
  Result LogTracker(std::string msg) const override { return Status(XGCommunicatorPrint(msg.c_str())); }
  Result Block() const override { return Success(); }
  Result Shutdown() override { return Status(XGCommunicatorFinalize()); }
#ifdef XGBOOST_USE_NCCL
  Comm* MakeCUDAVar(Context const* ctx, std::shared_ptr<Coll> coll) const override {
    return DeviceComm(ctx, *this, std::move(coll));
  }
#else
  Comm* MakeCUDAVar(Context const*, std::shared_ptr<Coll>) const override {
    throw dmlc::Error("GPU collectives are unavailable on the host backend");
  }
#endif
};
}  // namespace

CommGroup::CommGroup() : comm_{std::make_shared<Host>()}, backend_{std::make_shared<Coll>()} {}

#ifndef XGBOOST_USE_NCCL
std::shared_ptr<Coll> CommGroup::Backend(DeviceOrd device) const {
  CHECK(device.IsCPU());
  return backend_;
}

Comm const& CommGroup::Ctx(Context const*, DeviceOrd device) const {
  CHECK(device.IsCPU());
  return *comm_;
}

Coll* Coll::MakeCUDAVar() {
  throw dmlc::Error("GPU collectives are unavailable on the host backend");
}
#endif

std::unique_ptr<CommGroup>& GlobalCommGroup() {
  thread_local std::unique_ptr<CommGroup> group;
  if (!group || group->Rank() != XGCommunicatorGetRank() ||
      group->World() != XGCommunicatorGetWorldSize())
    group = std::make_unique<CommGroup>();
  return group;
}

Result Coll::Allreduce(Context const*, Comm const&, common::Span<int8_t> data,
                       ArrayInterfaceHandler::Type type, Op op) {
  constexpr size_t widths[] = {2, 4, 8, 0, 1, 2, 4, 8, 1, 2, 4, 8};
  auto id = static_cast<size_t>(type);
  if (id >= std::size(widths) || !widths[id] || data.size() % widths[id])
    return Fail("Invalid allreduce data type or size");
  return Status(XGCommunicatorAllreduce(data.data(), data.size() / widths[id], id, static_cast<int>(op)));
}

Result Coll::Broadcast(Context const*, Comm const&, common::Span<int8_t> bytes, int32_t root) {
  return Status(XGCommunicatorBroadcast(bytes.data(), bytes.size(), root));
}

Result Coll::Allgather(Context const*, Comm const& comm, common::Span<int8_t> bytes) {
  auto n = comm.World();
  if (bytes.size() % n) return Fail("Unequal gather segment lengths");
  size_t size = bytes.size() / n;
  for (int i = 0; i < n; ++i) {
    if (size && XGCommunicatorBroadcast(bytes.data() + size * i, size, i)) return Fail(XGBGetLastError());
  }
  return Success();
}

Result Coll::AllgatherV(Context const*, Comm const& comm, common::Span<int8_t const> data,
                        common::Span<int64_t const> sizes, common::Span<int64_t> offsets,
                        common::Span<int8_t> recv, AllgatherVAlgo) {
  size_t world = comm.World();
  if (sizes.size() != world || offsets.size() != world + 1) return Fail("Invalid gather layout");
  offsets[0] = 0;
  for (size_t i = 0; i < world; ++i) {
    if (sizes[i] < 0 || static_cast<size_t>(sizes[i]) > recv.size() - offsets[i])
      return Fail("Invalid gather size");
    offsets[i + 1] = offsets[i] + sizes[i];
  }
  size_t count = sizes[comm.Rank()];
  if (count > data.size()) return Fail("Invalid sender size");
  if (count) std::memmove(recv.data() + offsets[comm.Rank()], data.data(), count);
  for (size_t i = 0; i < world; ++i) {
    if (sizes[i] && XGCommunicatorBroadcast(recv.data() + offsets[i], sizes[i], i))
      return Fail(XGBGetLastError());
  }
  return Success();
}
}  // namespace xgboost::collective
