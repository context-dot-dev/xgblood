#include <mutex>
#include <unordered_map>

#include "bridge.h"
#include "src/collective/communicator-inl.h"
#include "src/collective/tracker.h"

namespace xgboost::collective {
namespace {
// Private in-process C++ clients get only a host and port. Keep the local
// session token in the process that created the Blood tracker.
struct Session {
  TrackerHandle handle;
  Json args;
};
std::mutex lock;
std::unordered_map<int, Session> sessions;

int Option(Json const& config, char const* field, int fallback) {
  auto const& obj = get<Object const>(config);
  auto it = obj.find(field);
  return it == obj.end() ? fallback : get<Integer const>(it->second);
}
}  // namespace

// Private constructors receive only host and port, including when a tracker
// was created through the public C API. Retain its worker arguments until free.
extern "C" decltype(XGTrackerWorkerArgs) __real_XGTrackerWorkerArgs;
extern "C" decltype(XGTrackerFree) __real_XGTrackerFree;

extern "C" int __wrap_XGTrackerWorkerArgs(TrackerHandle handle, char const** args) {
  auto rc = __real_XGTrackerWorkerArgs(handle, args);
  if (rc != 0) return rc;
  auto doc = Json::Load(StringView{*args});
  int port = get<Integer>(doc["dmlc_tracker_port"]);
  std::lock_guard guard{lock};
  sessions.emplace(port, Session{handle, std::move(doc)});
  return 0;
}

extern "C" int __wrap_XGTrackerFree(TrackerHandle handle) {
  {
    std::lock_guard guard{lock};
    for (auto it = sessions.begin(); it != sessions.end(); ++it) {
      if (it->second.handle == handle) {
        sessions.erase(it);
        break;
      }
    }
  }
  return __real_XGTrackerFree(handle);
}

Result GetHostAddress(std::string* out) {
  char const* name;
  if (XGCommunicatorGetProcessorName(&name)) return Fail(XGBGetLastError());
  *out = name;
  return Success();
}

Tracker::Tracker(Json const& config)
    : sortby_{static_cast<SortBy>(Option(config, "sortby", 0))},
      n_workers_{Option(config, "n_workers", 0)},
      port_{Option(config, "port", 0)},
      timeout_{Option(config, "timeout", 0)} {}

RabitTracker::RabitTracker(Json const& config) : Tracker(config) {
  auto const& obj = get<Object const>(config);
  host_ = obj.count("host") ? get<String const>(obj.at("host")) : "127.0.0.1";
}

std::future<Result> RabitTracker::Run() {
  Json config{Object{}};
  config["host"] = String{host_};
  config["n_workers"] = Integer{n_workers_};
  config["port"] = Integer{port_};
  config["sortby"] = Integer{static_cast<int>(sortby_)};
  config["timeout"] = Integer{timeout_.count()};
  TrackerHandle handle;
  blood::Check(XGTrackerCreate(Json::Dump(config).c_str(), &handle));
  try {
    blood::Check(XGTrackerRun(handle, "{}"));
    char const* args;
    blood::Check(XGTrackerWorkerArgs(handle, &args));
    auto state = Json::Load(StringView{args});
    port_ = get<Integer>(state["dmlc_tracker_port"]);
    std::lock_guard guard{lock};
    sessions.emplace(port_, Session{handle, state});
    ready_ = true;
  } catch (...) {
    XGTrackerFree(handle);
    throw;
  }
  return std::async(std::launch::async, [handle, port = port_] {
    auto rc = XGTrackerWaitFor(handle, "{}");
    auto result = rc == 0 ? Success() : Fail(XGBGetLastError());
    std::lock_guard guard{lock};
    if (sessions.erase(port)) __real_XGTrackerFree(handle);
    return result;
  });
}

Json RabitTracker::WorkerArgs() const {
  std::lock_guard guard{lock};
  return sessions.at(port_).args;
}

Result RabitTracker::Stop() {
  std::lock_guard guard{lock};
  auto session = sessions.extract(port_);
  if (session && __real_XGTrackerFree(session.mapped().handle) != 0) return Fail(XGBGetLastError());
  ready_ = false;
  return Success();
}

void Init(Json const& config) {
  auto copy = Json::Load(Json::Dump(config));
  auto port = Option(config, "dmlc_tracker_port", 0);
  if (port && !get<Object const>(config).count("local_session")) {
    std::lock_guard guard{lock};
    auto it = sessions.find(port);
    if (it != sessions.end()) {
      copy["local_session"] = it->second.args["local_session"];
    } else {
      throw dmlc::Error("Connection refused: no local tracker listening on port " +
                        std::to_string(port));
    }
  }
  blood::Check(XGCommunicatorInit(Json::Dump(copy).c_str()));
}

void Finalize() { blood::Check(XGCommunicatorFinalize()); }
int32_t GetRank() noexcept { return XGCommunicatorGetRank(); }
int32_t GetWorldSize() noexcept { return XGCommunicatorGetWorldSize(); }
bool IsDistributed() noexcept { return XGCommunicatorIsDistributed(); }
void Print(std::string const& msg) { blood::Check(XGCommunicatorPrint(msg.c_str())); }
std::string GetProcessorName() {
  char const* name;
  blood::Check(XGCommunicatorGetProcessorName(&name));
  return name;
}
}  // namespace xgboost::collective
