// Keep the tracker as a control channel. For GPU shards NCCL distributes the
// row data, labels, gradients and group arrays in rank order to the trainers.
namespace xgb_nccl {
struct Collective {
  string path;
  CUcontext ctx{};
  ncclComm_t comm{};
  void* library{};
  decltype(&ncclCommDestroy) destroy{};
  decltype(&ncclBroadcast) broadcast{};
  decltype(&ncclGetErrorString) describe{};

  template <typename T>
  T symbol(char const* name) {
    auto sym = dlsym(library, name);
    require(sym, "Incompatible NCCL library");
    return reinterpret_cast<T>(sym);
  }
  void check(ncclResult_t status) {
    if (status != ncclSuccess)
      throw std::runtime_error(string("NCCL error: ") + describe(status));
  }
  void open(int ordinal) {
    if (comm) return;
    const char* filename = path.empty() ? "libnccl.so.2" : path.c_str();
    library = dlopen(filename, RTLD_NOW | RTLD_LOCAL);
    require(library, "Unable to load NCCL. Please pip install nvidia-nccl-cu12");
    describe = symbol<decltype(describe)>("ncclGetErrorString");
    destroy = symbol<decltype(destroy)>("ncclCommDestroy");
    broadcast = symbol<decltype(broadcast)>("ncclBroadcast");
    auto get_id = symbol<decltype(&ncclGetUniqueId)>("ncclGetUniqueId");
    auto init = symbol<decltype(&ncclCommInitRank)>("ncclCommInitRank");
    auto version = symbol<decltype(&ncclGetVersion)>("ncclGetVersion");
    int number = 0;
    check(version(&number));
    if (logger) logger(("Loaded shared NCCL " + std::to_string(number)).c_str());

    xgb_cuda::check(cuInit(0));
    ctx = xgb_cuda::device(ordinal).ctx;
    xgb_cuda::Context current(ctx);
    int rank = XGCommunicatorGetRank();
    ncclUniqueId id{};
    if (!rank) check(get_id(&id));
    if (XGCommunicatorBroadcast(&id, sizeof(id), 0)) throw std::runtime_error(error);
    check(init(&comm, XGCommunicatorGetWorldSize(), id, rank));
  }
  void send(void* data, size_t bytes, int root) {
    xgb_cuda::Context current(ctx);
    struct Storage {
      CUdeviceptr ptr{};
      ~Storage() { if (ptr) cuMemFree(ptr); }
    } buffer;
    size_t chunk = std::min<size_t>(bytes, 8 << 20);
    xgb_cuda::check(cuMemAlloc(&buffer.ptr, chunk));
    auto device = reinterpret_cast<void*>(buffer.ptr);
    auto host = static_cast<unsigned char*>(data);
    int rank = XGCommunicatorGetRank();
    while (bytes) {
      auto size = std::min(bytes, chunk);
      if (rank == root) xgb_cuda::check(cuMemcpyHtoD(buffer.ptr, host, size));
      check(broadcast(device, device, size, ncclUint8, root, comm, nullptr));
      if (rank != root) xgb_cuda::check(cuMemcpyDtoH(host, buffer.ptr, size));
      bytes -= size;
      host += size;
    }
    xgb_cuda::check(cuStreamSynchronize(nullptr));
  }
  void close() {
    if (comm) {
      xgb_cuda::Context current(ctx);
      check(destroy(comm));
      comm = nullptr;
    }
    if (library) dlclose(library);
    library = nullptr;
    path.clear();
  }
};
thread_local Collective group;
}  // namespace xgb_nccl
