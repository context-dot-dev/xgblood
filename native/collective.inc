// A single-host CPU collective. The tracker relays bounded chunks and combines
// them in rank order. Worker arguments are private to this loopback protocol.
#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <utility>
#include <future>

namespace {
namespace local_comm {
using Clock = std::chrono::steady_clock;
using Seconds = std::chrono::seconds;
constexpr size_t chunk_size = 1U << 20;
constexpr int broadcast = -1, finish = -2;

int option(J obj, char const* key, int fallback = 0) {
  auto v = get(obj, key);
  if (!v) return fallback;
  auto n = number(v);
  require(n <= INT32_MAX, string("Invalid ") + key);
  return int(n);
}

// The machine hostname identifies this host only. Always bind and connect
// through loopback, including for private clients that supply gethostname().
string local_hostname() {
  char host[1024] = {};
  require(!gethostname(host, sizeof(host) - 1), "Unable to get local hostname");
  return host;
}

struct Address {
  sockaddr_storage storage{};
  socklen_t size;
  int family;
  sockaddr* addr() { return reinterpret_cast<sockaddr*>(&storage); }
  Address(string const& host, int port) {
    require(port >= 0 && port <= 65535, "Invalid tracker port");
    if (host == "::1") {
      family = AF_INET6;
      auto& v6 = *reinterpret_cast<sockaddr_in6*>(&storage);
      size = sizeof(v6);
      v6.sin6_family = AF_INET6;
      v6.sin6_addr = in6addr_loopback;
      v6.sin6_port = htons(port);
    } else {
      require(host == "127.0.0.1" || host == "localhost" || host == local_hostname(),
              "Failed to bind socket: only loopback tracking is supported");
      family = AF_INET;
      auto& v4 = *reinterpret_cast<sockaddr_in*>(&storage);
      size = sizeof(v4);
      v4.sin_family = AF_INET;
      v4.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
      v4.sin_port = htons(port);
    }
  }
  int port() const {
    if (family == AF_INET6) return ntohs(reinterpret_cast<sockaddr_in6 const*>(&storage)->sin6_port);
    return ntohs(reinterpret_cast<sockaddr_in const*>(&storage)->sin_port);
  }
};

struct Socket {
  int fd;
  int timeout;
  std::atomic<bool> const* stop;
  Socket(int handle, int seconds, std::atomic<bool> const* cancelled = nullptr)
      : fd(handle), timeout(seconds), stop(cancelled) {
    require(fd >= 0, "Failed to open socket");
    int yes = 1;
    if (fcntl(fd, F_SETFD, FD_CLOEXEC) || fcntl(fd, F_SETFL, O_NONBLOCK) ||
#ifdef SO_NOSIGPIPE
        setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &yes, sizeof(yes)) ||
#endif
        setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &yes, sizeof(yes))) {
      close(fd);
      throw std::runtime_error("Failed to configure tracker socket");
    }
  }
  Socket(Socket const&) = delete;
  ~Socket() { close(fd); }
  void wait(short events, Clock::time_point start, char const* message) const {
    for (;;) {
      require(!stop || !stop->load(), message);
      require(!timeout || Clock::now() - start < Seconds(timeout), message);
      pollfd p{fd, events, 0};
      int n = poll(&p, 1, 100);
      if (n > 0) return;
      require(!n || errno == EINTR, message);
    }
  }
  void connect_to(Address& address) {
    constexpr auto message = "Failed to bootstrap the communication.";
    if (!connect(fd, address.addr(), address.size)) return;
    require(errno == EINPROGRESS, message);
    wait(POLLOUT, Clock::now(), message);
    int error = 0;
    socklen_t len = sizeof(error);
    require(!getsockopt(fd, SOL_SOCKET, SO_ERROR, &error, &len) && !error, message);
  }
  void transfer(void* data, size_t size, bool write) const {
    auto start = Clock::now();
    auto p = static_cast<uint8_t*>(data);
#ifdef MSG_NOSIGNAL
    constexpr int flags = MSG_NOSIGNAL;
#else
    constexpr int flags = 0;
#endif
    while (size) {
      require(!stop || !stop->load(), "Tracker communication interrupted");
      ssize_t n = write ? send(fd, p, size, flags) : recv(fd, p, size, 0);
      if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR)) {
        wait(write ? POLLOUT : POLLIN, start, "Tracker communication interrupted or timed out");
        continue;
      }
      require(n > 0, "Collective peer disconnected");
      p += n;
      size -= n;
    }
  }
  void send_bytes(void const* data, size_t size) const {
    transfer(const_cast<void*>(data), size, true);
  }
  void receive(void* data, size_t size) const { transfer(data, size, false); }
  template <class T>
  void put_value(T v) const {
    send_bytes(&v, sizeof(v));
  }
  template <class T>
  T read_value() const {
    T v;
    receive(&v, sizeof(v));
    return v;
  }
};

// Both endpoints are local to the same host and use the same native byte order.
struct Header {
  int32_t kind, op;
  uint64_t size;
  bool operator==(Header const& h) const { return kind == h.kind && op == h.op && size == h.size; }
};
size_t width(int kind, int op) {
  static constexpr size_t widths[] = {2, 4, 8, 0, 1, 2, 4, 8, 1, 2, 4, 8};
  require(kind >= 0 && kind < 12 && widths[kind], "Unsupported collective data type");
  require(op >= 0 && op <= 5 && (kind >= 4 || op < 3), "Unsupported reduction operator");
  return widths[kind];
}

using Client = std::unique_ptr<Socket>;
struct Tracker : Object {
  int count, port, timeout;
  string host, key;
  std::atomic<bool> stop{false};
  Client listener;
  std::mutex guard;
  std::shared_future<void> worker;
  explicit Tracker(J cfg)
      : count(option(cfg, "n_workers")),
        port(option(cfg, "port")),
        timeout(option(cfg, "timeout")),
        host(get(cfg, "host") ? str(get(cfg, "host")) : local_hostname()) {
    require(count > 0 && count <= 4096, "Invalid worker count");
    require(option(cfg, "sortby") <= 1, "Unsupported worker ordering");
    Address address(host, port);
    listener = std::make_unique<Socket>(socket(address.family, SOCK_STREAM, 0), timeout, &stop);
    require(!bind(listener->fd, address.addr(), address.size) && !listen(listener->fd, count) &&
                !getsockname(listener->fd, address.addr(), &address.size),
            "Failed to bind socket");
    port = address.port();
    // Two independent session secrets let each side verify its peer without
    // revealing the other half of the token to an unexpected connection.
    std::random_device random;
    std::ostringstream token;
    token << std::hex << std::setfill('0');
    for (int i = 0; i < 8; ++i) token << std::setw(8) << uint32_t(random());
    key = token.str();
  }
  ~Tracker() {
    stop = true;
    if (worker.valid()) worker.wait();
  }
  void start() {
    std::lock_guard<std::mutex> lock(guard);
    require(!worker.valid() && !stop, "Tracker already started or closed");
    worker = std::async(std::launch::async, [this] { run(); }).share();
  }
  void wait_for(int seconds, bool cancel) {
    std::shared_future<void> future;
    {
      std::lock_guard<std::mutex> lock(guard);
      if (cancel) stop = true;
      future = worker;
    }
    if (cancel && !future.valid()) return;
    require(future.valid(), "Tracker is not running");
    if (seconds)
      require(future.wait_for(Seconds(seconds)) == std::future_status::ready,
              "Timeout waiting for the tracker");
    future.get();
  }
  void run() {
    vector<std::pair<string, Client>> peers;
    auto start = Clock::now();
    while (int(peers.size()) < count) {
      listener->wait(POLLIN, start, "Failed to accept tracker connections");
      int fd = accept(listener->fd, nullptr, nullptr);
      if (fd < 0 && (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)) continue;
      auto peer = std::make_unique<Socket>(fd, timeout ? timeout : 30, &stop);
      string proof(32, 0);
      peer->receive(proof.data(), proof.size());
      require(proof == key.substr(0, 32), "Invalid worker session");
      peer->send_bytes(key.data() + 32, 32);
      auto size = peer->read_value<uint32_t>();
      require(size <= 4096, "Task ID too long");
      string task(size, 0);
      peer->receive(task.data(), size);
      peers.emplace_back(std::move(task), std::move(peer));
    }
    // All local workers share a host. The upstream host ordering breaks ties by task ID.
    std::stable_sort(peers.begin(), peers.end(),
                     [](auto const& a, auto const& b) { return a.first < b.first; });
    vector<Client> workers;
    for (int i = 0; i < count; ++i) {
      auto& p = peers[i].second;
      p->put_value<int32_t>(i);
      p->put_value<int32_t>(count);
      p->timeout = 0;
      workers.push_back(std::move(p));
    }
    vector<uint8_t> result, next;
    for (;;) {
      auto h = workers[0]->read_value<Header>();
      for (int i = 1; i < count; ++i)
        require(h == workers[i]->read_value<Header>(), "Inconsistent collective calls");
      if (h.kind == finish) {
        for (auto& p : workers) p->put_value<uint8_t>(1);
        return;
      }
      if (h.kind == broadcast)
        require(h.op >= 0 && h.op < count, "Invalid broadcast root");
      else
        require(h.size % width(h.kind, h.op) == 0, "Invalid collective payload");
      uint64_t left = h.size;
      while (left) {
        size_t n = std::min<uint64_t>(left, chunk_size);
        result.resize(n);
        if (h.kind == broadcast) {
          workers[h.op]->receive(result.data(), n);
        } else {
          workers[0]->receive(result.data(), n);
          next.resize(n);
          for (int i = 1; i < count; ++i) {
            workers[i]->receive(next.data(), n);
            require(xgn_reduce(SLICE(result), SLICE(next), h.kind, h.op), "Blood reduction failed");
          }
        }
        for (int i = 0; i < count; ++i)
          if (h.kind != broadcast || h.op != i) workers[i]->send_bytes(result.data(), n);
        left -= n;
      }
      if (!h.size) {
        for (auto& p : workers) p->put_value<uint8_t>(1);
      } else if (h.kind == broadcast)
        workers[h.op]->put_value<uint8_t>(1);
    }
  }
};

struct Communicator {
  Client worker;
  int rank = 0, world = 1;
  void init(J cfg) {
    require(!worker, "Communicator already initialized");
    require(!option(cfg, "dmlc_worker_port"),
            "Fixed worker ports are unsupported for local collectives");
    require(json_object_get_int(get(cfg, "dmlc_timeout")) >= 0, "comm_group requires timeout >= 0");
    auto seconds = option(cfg, "dmlc_timeout");
    int port = option(cfg, "dmlc_tracker_port");
    // A standalone worker can have a task ID without a tracker.
    if (!port && !get(cfg, "dmlc_tracker_uri") && !get(cfg, "local_session") &&
        !get(cfg, "DMLC_TRACKER_URI") && !get(cfg, "DMLC_TRACKER_PORT"))
      return;
    require(port && get(cfg, "dmlc_tracker_uri") && get(cfg, "local_session"),
            "Failed to bootstrap the communication. Expected a local tracker.");
    auto key = str(get(cfg, "local_session"));
    require(key.size() == 64, "Invalid worker session");
    Address addr(str(get(cfg, "dmlc_tracker_uri")), port);
    auto peer = std::make_unique<Socket>(socket(addr.family, SOCK_STREAM, 0), seconds ? seconds : 60);
    peer->connect_to(addr);
    peer->send_bytes(key.data(), 32);
    string proof(32, 0);
    peer->receive(proof.data(), proof.size());
    require(proof == key.substr(32), "Invalid tracker session");
    auto id = get(cfg, "dmlc_task_id");
    if (!id) id = get(cfg, "DMLC_TASK_ID");
    string task = id ? str(id) : "";
    require(task.size() <= 4096, "Task ID too long");
    peer->put_value<uint32_t>(task.size());
    peer->send_bytes(SLICE(task));
    int r = peer->read_value<int32_t>(), size = peer->read_value<int32_t>();
    require(r >= 0 && r < size, "Invalid rank assignment");
    peer->timeout = seconds;
    worker = std::move(peer);
    rank = r;
    world = size;
  }
  void finalize() {
    auto peer = std::move(worker);
    rank = 0;
    world = 1;
    if (!peer) return;
    if (!peer->timeout) peer->timeout = 60;
    peer->put_value(Header{finish, 0, 0});
    require(peer->read_value<uint8_t>() == 1, "Tracker failed to acknowledge shutdown");
  }
  void exchange(void* data, size_t bytes, int kind, int op) {
    require(data || !bytes, "Invalid collective buffer");
    if (kind == broadcast) require(op >= 0 && op < world, "Invalid broadcast root");
    if (!worker) return;
    worker->put_value(Header{kind, op, bytes});
    auto p = static_cast<uint8_t*>(data);
    bool root = kind == broadcast && rank == op;
    for (size_t left = bytes; left;) {
      size_t n = std::min(left, chunk_size);
      if (kind != broadcast || root) worker->send_bytes(p, n);
      if (!root) worker->receive(p, n);
      p += n;
      left -= n;
    }
    if (!bytes || root) require(worker->read_value<uint8_t>() == 1, "Collective call failed");
  }
};

thread_local Communicator comm;
void check_protocol(J cfg) {
  auto protocol = get(cfg, "dmlc_communicator");
  require(!protocol || str(protocol) == "rabit", "Only local CPU collectives are supported");
}
}  // namespace local_comm
}  // namespace

int XGTrackerCreate(char const* config, TrackerHandle* out) {
  return guard([&]() -> int {
    auto cfg = parse(config);
    local_comm::check_protocol(cfg.get());
    store(out, std::make_shared<local_comm::Tracker>(cfg.get()));
    return 0;
  });
}
int XGTrackerRun(TrackerHandle h, char const* config) {
  return guard([&]() -> int {
    if (config) parse(config);
    lookup<local_comm::Tracker>(h)->start();
    return 0;
  });
}
int XGTrackerWorkerArgs(TrackerHandle h, char const** args) {
  return guard([&]() -> int {
    require(args);
    auto t = lookup<local_comm::Tracker>(h);
    auto obj = parse("{}");
    json_object_object_add(obj.get(), "dmlc_tracker_uri", json_object_new_string(t->host.c_str()));
    json_object_object_add(obj.get(), "dmlc_tracker_port", json_object_new_int(t->port));
    json_object_object_add(obj.get(), "local_session", json_object_new_string(t->key.c_str()));
    text = str(obj.get());
    *args = text.c_str();
    return 0;
  });
}
int XGTrackerWaitFor(TrackerHandle h, char const* config) {
  return guard([&]() -> int {
    lookup<local_comm::Tracker>(h)->wait_for(local_comm::option(parse(config).get(), "timeout"), false);
    return 0;
  });
}
int XGTrackerFree(TrackerHandle h) {
  return guard([&]() -> int {
    auto t = lookup<local_comm::Tracker>(h);
    release<local_comm::Tracker>(h);
    t->wait_for(0, true);
    return 0;
  });
}

int XGCommunicatorInit(char const* config) {
  return guard([&]() -> int {
    auto cfg = parse(config);
    local_comm::check_protocol(cfg.get());
    local_comm::comm.init(cfg.get());
    distributed::session = generation();
    distributed::step = 0;
#ifdef XGBLOOD_NCCL
    if (auto path = get(cfg.get(), "dmlc_nccl_path")) xgb_nccl::group.path = str(path);
#endif
    return 0;
  });
}
int XGCommunicatorFinalize() {
  return guard([&]() -> int {
#ifdef XGBLOOD_NCCL
    xgb_nccl::group.close();
#endif
    local_comm::comm.finalize();
    return 0;
  });
}
int XGCommunicatorGetRank() { return local_comm::comm.rank; }
int XGCommunicatorGetWorldSize() { return local_comm::comm.world; }
int XGCommunicatorIsDistributed() { return bool(local_comm::comm.worker); }
int XGCommunicatorGetProcessorName(char const** name) {
  return guard([&]() -> int {
    char host[1024] = {};
    require(name && !gethostname(host, sizeof(host) - 1), "Unable to get local hostname");
    text = host;
    *name = text.c_str();
    return 0;
  });
}
int XGCommunicatorBroadcast(void* data, size_t n, int root) {
  return guard([&]() -> int {
    local_comm::comm.exchange(data, n, local_comm::broadcast, root);
    return 0;
  });
}
int XGCommunicatorAllreduce(void* data, size_t count, int kind, int op) {
  return guard([&]() -> int {
    local_comm::comm.exchange(data, mul(count, local_comm::width(kind, op)), kind, op);
    return 0;
  });
}
