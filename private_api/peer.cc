#include <xgboost/c_api.h>
#include <xgboost/context.h>

#include <algorithm>
#include <thread>
#include <utility>
#include <vector>

#include "src/collective/allgather.h"
#include "src/collective/allreduce.h"
#include "src/collective/broadcast.h"
#include "src/collective/communicator-inl.h"
#include "src/collective/tracker.h"

namespace xgboost::collective {
namespace {
// RabitComm's fixed constructor takes the tracker address but has no argument
// for a session. Forward explicit worker credentials only during construction.
thread_local Json const* worker_session = nullptr;
struct WorkerSession {
  explicit WorkerSession(Json const* token) : saved{std::exchange(worker_session, token)} {}
  ~WorkerSession() { worker_session = saved; }
  Json const* saved;
};

Result BroadcastBytes(void* ptr, size_t size, int root) {
  if (size && XGCommunicatorBroadcast(ptr, size, root)) return Fail(XGBGetLastError());
  return Success();
}

// Each higher rank connects to every lower rank. Reserve the source ports
// before broadcasting them so accept order cannot change channel ownership.
auto ExchangeChannels(Comm const& comm, int worker_port) {
  int world = comm.World(), rank = comm.Rank();
  auto domain = comm.Domain();
  StringView address{domain == SockDomain::kV6 ? "::1" : "127.0.0.1"};
  std::vector<std::shared_ptr<TCPSocket>> sockets(world);
  std::vector<int32_t> local(rank + 1);
  for (int i = 0; i < rank; ++i) {
    sockets[i] = std::make_shared<TCPSocket>(TCPSocket::Create(domain));
    SafeColl(sockets[i]->Bind(address, &local[i]));
  }
  auto listener = TCPSocket::Create(domain);
  local[rank] = worker_port;
  SafeColl(listener.Bind(address, &local[rank]));
  SafeColl(listener.Listen(world));
  SafeColl(listener.RecvTimeout(comm.Timeout()));
  std::vector<int32_t> peer_ports(world);
  for (int root = 0; root < world; ++root) {
    std::vector<int32_t> ports(root + 1);
    if (root == rank) ports = local;
    SafeColl(BroadcastBytes(ports.data(), ports.size() * sizeof(int32_t), root));
    peer_ports[root] = ports[std::min(root, rank)];
  }
  for (int i = 0; i < rank; ++i) {
    SafeColl(Connect(address, peer_ports[i], comm.Retry(), comm.Timeout(), sockets[i].get()));
  }
  for (int i = rank + 1; i < world; ++i) {
    auto incoming = std::make_shared<TCPSocket>();
    SockAddress addr;
    SafeColl(listener.Accept(incoming.get(), &addr));
    auto port = addr.IsV4() ? addr.V4().Port() : addr.V6().Port();
    auto it = std::find(peer_ports.begin() + rank + 1, peer_ports.end(), port);
    CHECK(it != peer_ports.end()) << "Unknown peer connecting to worker";
    auto id = it - peer_ports.begin();
    CHECK(!sockets[id]) << "Duplicate connection from rank " << id;
    sockets[id] = std::move(incoming);
  }
  std::vector<std::shared_ptr<Channel>> channels(world);
  for (int i = 0; i < world; ++i) {
    if (i == rank) continue;
    SafeColl(sockets[i]->NonBlocking(true));
    SafeColl(sockets[i]->SetNoDelay());
    channels[i] = std::make_shared<Channel>(comm, std::move(sockets[i]));
  }
  return channels;
}
}  // namespace

Result Tracker::WaitUntilReady() const {
  auto start = std::chrono::steady_clock::now();
  while (!Ready()) {
    if (timeout_.count() > 0 && std::chrono::steady_clock::now() - start > timeout_)
      return Fail("Tracker readiness timed out");
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  return Success();
}

RabitComm::RabitComm(std::string const& host, int port, std::chrono::seconds timeout, int retry,
                     std::string task, StringView nccl, int worker_port)
    : nccl_path_{nccl.c_str()}, worker_port_{worker_port} {
  Json cfg{Object{}};
  cfg["dmlc_tracker_uri"] = String{host};
  cfg["dmlc_tracker_port"] = Integer{port};
#ifdef XGBOOST_USE_NCCL
  // The host tracker waits for all ranks to finish device teardown. Keep its
  // control channel independent of the per-call NCCL deadline in timeout_.
  cfg["dmlc_timeout"] = Integer{DefaultTimeoutSec()};
#else
  cfg["dmlc_timeout"] = Integer{timeout.count()};
#endif
  cfg["dmlc_task_id"] = String{task};
  if (worker_session) cfg["local_session"] = *worker_session;
  Init(cfg);
  timeout_ = timeout;
  retry_ = retry;
  tracker_ = proto::PeerInfo{host, port, -1};
  task_id_ = std::move(task);
  world_ = GetWorldSize();
  rank_ = GetRank();
  domain_ = host == "::1" ? SockDomain::kV6 : SockDomain::kV4;
  try {
    loop_ = std::make_shared<Loop>(timeout);
    channels_ = ExchangeChannels(*this, worker_port_);
  } catch (...) {
    XGCommunicatorFinalize();
    throw;
  }
}
RabitComm::~RabitComm() noexcept(false) { SafeColl(Shutdown()); }
Result RabitComm::Shutdown() {
  if (!IsDistributed()) return Success();
  ResetState();
  return XGCommunicatorFinalize() == 0 ? Success() : Fail(XGBGetLastError());
}
Result RabitComm::LogTracker(std::string msg) const {
  return XGCommunicatorPrint(msg.c_str()) == 0 ? Success() : Fail(XGBGetLastError());
}
Result RabitComm::SignalError(Result const& err) { return LogTracker(err.Report()); }
#ifndef XGBOOST_USE_NCCL
Comm* RabitComm::MakeCUDAVar(Context const*, std::shared_ptr<Coll>) const {
  throw dmlc::Error("Host channel cannot create a CUDA communicator");
}
#endif

CommGroup* CommGroup::Create(Json cfg) {
  auto const& obj = get<Object const>(cfg);
  if (!obj.count("dmlc_tracker_port")) return new CommGroup();
  auto number = [&](char const* key, int fallback) {
    return obj.count(key) ? static_cast<int>(get<Integer const>(obj.at(key))) : fallback;
  };
  auto text = [&](char const* key) {
    return obj.count(key) ? get<String const>(obj.at(key)) : std::string{};
  };
  WorkerSession session{obj.count("local_session") ? &obj.at("local_session") : nullptr};
  auto comm = std::make_shared<RabitComm>(
      text("dmlc_tracker_uri"), number("dmlc_tracker_port", 0),
      std::chrono::seconds(number("dmlc_timeout", DefaultTimeoutSec())), number("dmlc_retry", 3),
      text("dmlc_task_id"), DefaultNcclName(), number("dmlc_worker_port", 0));
  return new CommGroup(comm, std::make_shared<Coll>());
}

Result cpu_impl::Broadcast(Comm const&, common::Span<int8_t> data, int root) {
  return BroadcastBytes(data.data(), data.size(), root);
}

Result cpu_impl::RingAllreduce(Comm const& comm, common::Span<int8_t> data, Func const& op,
                               ArrayInterfaceHandler::Type) {
  // The custom reduction callback is type-erased by the caller.
  std::vector<int8_t> local(data.begin(), data.end()), buffer(data.size());
  for (int root = 0; root < comm.World(); ++root) {
    if (root == comm.Rank()) std::copy(local.begin(), local.end(), buffer.begin());
    auto rc = BroadcastBytes(buffer.data(), buffer.size(), root);
    if (!rc.OK()) return rc;
    if (root != comm.Rank()) op(common::Span{buffer}, data);
  }
  return Success();
}

Result cpu_impl::RingAllgather(Comm const& comm, common::Span<int8_t> data, size_t size, int,
                               std::shared_ptr<Channel>, std::shared_ptr<Channel>) {
  for (int i = 0; i < comm.World(); ++i) {
    auto count = i + 1 == comm.World() ? data.size() - size * i : size;
    if (!count) continue;
    auto rc = BroadcastBytes(data.data() + size * i, count, i);
    if (!rc.OK()) return rc;
  }
  return Success();
}

Result detail::RingAllgatherV(Comm const& comm, common::Span<int64_t const> sizes,
                              common::Span<int64_t const> offsets, common::Span<int8_t> bytes) {
#ifdef XGBOOST_USE_NCCL
  if (!dynamic_cast<HostComm const*>(&comm)) {
    // NCCL groups these transfers on its own stream. Device addresses cannot
    // pass through the socket broadcast implementation.
    int rank = comm.Rank();
    for (int peer = 0; peer < comm.World(); ++peer) {
      if (peer == rank) continue;
      auto channel = comm.Chan(peer);
      if (sizes[rank]) {
        auto rc = channel->SendAll(bytes.data() + offsets[rank], sizes[rank]);
        if (!rc.OK()) return rc;
      }
      if (sizes[peer]) {
        auto rc = channel->RecvAll(bytes.data() + offsets[peer], sizes[peer]);
        if (!rc.OK()) return rc;
      }
    }
    return Success();
  }
#endif
  for (int i = 0; i < comm.World(); ++i) {
    if (!sizes[i]) continue;
    auto rc = BroadcastBytes(bytes.data() + offsets[i], sizes[i], i);
    if (!rc.OK()) return rc;
  }
  return Success();
}

std::vector<std::vector<char>> VectorAllgatherV(Context const*, CommGroup const& comm,
                                                std::vector<std::vector<char>> const& input) {
  std::vector<std::vector<char>> result;
  for (int rank = 0; rank < comm.World(); ++rank) {
    size_t count = input.size();
    SafeColl(BroadcastBytes(&count, sizeof(count), rank));
    for (size_t i = 0; i < count; ++i) {
      size_t n = rank == comm.Rank() ? input[i].size() : 0;
      SafeColl(BroadcastBytes(&n, sizeof(n), rank));
      auto& block = result.emplace_back(n);
      if (rank == comm.Rank()) block = input[i];
      SafeColl(BroadcastBytes(block.data(), n, rank));
    }
  }
  return result;
}
std::vector<std::vector<char>> VectorAllgatherV(Context const* ctx,
                                                std::vector<std::vector<char>> const& input) {
  return VectorAllgatherV(ctx, *GlobalCommGroup(), input);
}
}  // namespace xgboost::collective
