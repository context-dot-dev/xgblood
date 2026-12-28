namespace xgb_cuda {
constexpr char kernels[] =
#include "kernels.inc"
    ;

void check(CUresult rc) {
  if (rc == CUDA_SUCCESS) return;
  const char* message = nullptr;
  cuGetErrorString(rc, &message);
  throw std::runtime_error(string("CUDA driver: ") + (message ? message : std::to_string(rc)));
}

string select(string const& value, int& requested) {
  auto split = value.find(':');
  auto name = value.substr(0, split);
  require(name == "cuda" || name == "gpu", "Invalid device");
  string suffix = split == string::npos ? "0" : value.substr(split + 1);
  require(!suffix.empty() && suffix.find_first_not_of("0123456789") == string::npos, "Invalid device");
  int id = std::stoi(suffix);
  requested = id;
  auto rc = cuInit(0);
  int count = 0;
  if (rc != CUDA_ERROR_NO_DEVICE) {
    check(rc);
    check(cuDeviceGetCount(&count));
  }
  if (!count) {
    warning("WARNING: No visible GPU is found, setting device to CPU.");
    requested = -1;
    return "cpu";
  }
  if (id >= count) {
    warning("WARNING: Invalid GPU ordinal. Selecting a visible CUDA device.");
    id %= count;
  }
  return "cuda:" + std::to_string(id);
}

struct Context {
  explicit Context(CUcontext ctx) { check(cuCtxPushCurrent(ctx)); }
  ~Context() {
    CUcontext old;
    cuCtxPopCurrent(&old);
  }
};

thread_local bool async_pool = false;
struct Buffer {
  bool pooled = false;
  CUdeviceptr ptr = 0;
  size_t capacity = 0;
  void resize(size_t bytes) {
    if (bytes <= capacity && pooled == async_pool) return;
    if (ptr) check(pooled ? cuMemFreeAsync(ptr, nullptr) : cuMemFree(ptr));
    ptr = capacity = 0;
    pooled = async_pool;
    check(pooled ? cuMemAllocAsync(&ptr, bytes, nullptr) : cuMemAlloc(&ptr, bytes));
    capacity = bytes;
  }
  CUdeviceptr upload(const void* src, size_t bytes) {
    if (!bytes) return 0;
    resize(bytes);
    check(cuMemcpyHtoD(ptr, src, bytes));
    return ptr;
  }
};

std::atomic<uint64_t> launches[4] = {};
struct Device {
  CUdevice ordinal;
  CUcontext ctx;
  CUmodule module = nullptr;
  CUfunction predict, histogram, explain, reduce, leaf;
  Buffer x, trees, roots, base, initial, masks, leaves, out, returned;
  Buffer features, pairs, order, hist, partial;
  explicit Device(int index) {
    check(cuDeviceGet(&ordinal, index));
    check(cuDevicePrimaryCtxRetain(&ctx, ordinal));
  }
  void init() {
    if (module) return;
    CUmodule loaded;
    check(cuModuleLoadData(&loaded, kernels));
    check(cuModuleGetFunction(&predict, loaded, "predict_row"));
    check(cuModuleGetFunction(&histogram, loaded, "histogram_column"));
    check(cuModuleGetFunction(&explain, loaded, "explain_row"));
    check(cuModuleGetFunction(&reduce, loaded, "histogram_reduce"));
    check(cuModuleGetFunction(&leaf, loaded, "leaf_cache"));
    module = loaded;
  }
  ~Device() {
    if (cuCtxPushCurrent(ctx) != CUDA_SUCCESS) return;
    if (module) cuModuleUnload(module);
    for (auto b : {&x, &trees, &roots, &base, &initial, &masks, &leaves, &out, &returned,
                   &features, &pairs, &order, &hist, &partial})
      if (b->ptr) cuMemFree(b->ptr);
    CUcontext old;
    cuCtxPopCurrent(&old);
    cuDevicePrimaryCtxRelease(ordinal);
  }
  template<class... Args>
  void launch(CUfunction fn, size_t count, Args... args) {
    require(count > 0 && count <= UINT32_MAX);
    static_assert(((sizeof(Args) == 8) && ...));
    void* params[] = {&args...};
    check(cuLaunchKernel(fn, (count + 127) / 128, 1, 1, 128, 1, 1, 0, nullptr, params, nullptr));
    unsigned kind = fn == reduce ? 3 : fn == explain ? 2 : fn == histogram;
    ++launches[kind];
    // Executors and JNI workers can exit before the driver polls their counters.
    static thread_local std::map<int, unsigned> traced;
    static const std::string path = [] {
      auto p = std::getenv("XGBLOOD_CUDA_TRACE");
      return p ? p : "";
    }();
    if (!path.empty() && !(traced[ordinal] & (1u << kind))) {
      if (auto file = std::fopen(path.c_str(), "a")) {
        std::fprintf(file, "%ld %d %u\n", static_cast<long>(getpid()), ordinal, kind);
        std::fclose(file);
        traced[ordinal] |= 1u << kind;
      }
    }
  }
};

Device& device(int id) {
  thread_local std::map<int, std::unique_ptr<Device>> devices;
  auto& item = devices[id];
  if (!item) item = std::make_unique<Device>(id);
  return *item;
}

// All CUDA-facing entry points force device copies, even for older descriptors
// that omit the stream field. Metadata can arrive through the shared CPU API.
struct Input;
thread_local Input* input = nullptr;
struct Input {
  Input* old = input;
  int ordinal = -1, requested = -1;
  size_t columns = 0, step = 0, stride = 0, length = 0;
  CUdeviceptr source = 0, prediction = 0;
  bool bytes = false;
  Input() { input = this; }
  ~Input() { input = old; }
};

struct Staged {
  vector<uint8_t> storage;
  uintptr_t read(J desc, uintptr_t ptr, size_t size, size_t cols = 0, size_t step = 0,
                 size_t stride = 0, string const& type = {}) {
    J stream = nullptr;
    bool cuda = json_object_object_get_ex(desc, "stream", &stream);
    if (!size) return ptr;
    if (!input && !cuda) {
      // Some descriptors, including cuDF Series, omit the optional stream.
      // Ordinary NumPy pointers have no device allocation in the driver.
      CUmemorytype type;
      if (cuPointerGetAttribute(&type, CU_POINTER_ATTRIBUTE_MEMORY_TYPE, ptr) != CUDA_SUCCESS ||
          (type != CU_MEMORYTYPE_DEVICE && type != CU_MEMORYTYPE_UNIFIED))
        return ptr;
    }
    check(cuInit(0));
    int id;
    check(cuPointerGetAttribute(&id, CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL, ptr));
    if (input) {
      require(input->ordinal < 0 || input->ordinal == id, "Input is on multiple devices");
      input->ordinal = id;
    }
    Context active(device(id).ctx);
    if (stream) {
      auto handle = number(stream);
      require(handle != 0, "Invalid CUDA stream");
      check(cuStreamSynchronize(reinterpret_cast<CUstream>(handle)));
    }
    if (cols && input && cols == input->columns && id == input->requested &&
        (type == "u1" || (type == "f4" && (ptr | step | stride) % 4 == 0))) {
      input->source = ptr;
      input->bytes = type == "u1";
      auto width = input->bytes ? 1 : 4;
      input->length = size / width;
      input->step = step / width;
      input->stride = stride / width;
      return 0;
    }
    storage.resize(size);
    check(cuMemcpyDtoH(storage.data(), ptr, size));
    return reinterpret_cast<uintptr_t>(storage.data());
  }
};

int predict(Device& dev, const float* x, size_t n, uint64_t cols, Node const* tree, size_t nodes,
            uint32_t const* ids, size_t trees, float const* base, size_t width,
            float const* initial, size_t init_len, uint32_t objective, uint32_t mode,
            float* output, size_t count, uint32_t const* masks, size_t mask_len,
            float const* leaves = nullptr, size_t leaf_count = 0) {
  require(cols && n % cols == 0 && width && mode <= 2);
  require(leaf_count ? leaf_count == mul(nodes, width) : trees % width == 0);
  size_t rows = n / cols;
  require(!init_len || init_len == mul(rows, width), "Invalid base margin shape");
  require(count == mul(rows, mode == 2 ? trees : width));
  if (!count) return 1;
  dev.init();
  dev.out.resize(mul(count, sizeof(float)));
  bool direct = input && input->source;
  bool bytes = direct && input->bytes;
  auto data = direct ? input->source : dev.x.upload(x, mul(n, sizeof(float)));
  auto length = direct ? input->length : n;
  dev.launch(dev.predict, rows, bytes ? CUdeviceptr(0) : data, bytes ? 0 : length,
             bytes ? data : CUdeviceptr(0), bytes ? length : 0, rows,
             direct ? input->step : cols, direct ? input->stride : uint64_t(1),
             dev.trees.upload(tree, mul(nodes, sizeof(Node))), nodes,
             dev.roots.upload(ids, mul(trees, sizeof(uint32_t))), trees,
             dev.base.upload(base, mul(width, sizeof(float))), width,
             dev.initial.upload(initial, mul(init_len, sizeof(float))), init_len,
             dev.masks.upload(masks, mul(mask_len, sizeof(uint32_t))), mask_len,
             dev.leaves.upload(leaves, mul(leaf_count, sizeof(float))), leaf_count,
             uint64_t(mode == 2), dev.out.ptr, count);
  if (direct && (mode == 1 || objective == 0)) {
    check(cuStreamSynchronize(nullptr));
    input->prediction = dev.out.ptr;
    return 1;
  }
  check(cuMemcpyDtoH(output, dev.out.ptr, count * sizeof(float)));
  if (mode == 0) require(xgn_transform(output, count, width, objective));
  return 1;
}

int vector_predict(Device& d, const float* x, size_t n, uint64_t cols, Node const* tree, size_t nodes,
                   uint32_t const* ids, size_t trees, float const* leaves, size_t leaf_count,
                   float const* base, size_t width, float const* initial, size_t init_len,
                   uint32_t objective, uint32_t mode, float* output, size_t count,
                   uint32_t const* masks, size_t mask_len) {
  return predict(d, x, n, cols, tree, nodes, ids, trees, base, width, initial, init_len,
                 objective, mode == 6 ? 2 : mode, output, count, masks, mask_len, leaves, leaf_count);
}

int explain(Device& d, const float* x, size_t n, uint64_t cols, Node const* tree, size_t nodes,
            uint32_t const* ids, size_t trees, float const* leaves, size_t leaf_count,
            float const* base, size_t width, float const* initial, size_t init_len,
            float* output, size_t count, uint32_t const* masks, size_t mask_len, uint32_t mode) {
  auto host = [&]() {
    return xgn_explain(x, n, cols, tree, nodes, ids, trees, leaves, leaf_count, base, width,
                       initial, init_len, output, count, masks, mask_len, mode);
  };
  if (mode == 3 || leaf_count || nodes > (1 << 20) || !nodes) return host();
  require(cols && width && n % cols == 0 && trees % width == 0);
  size_t rows = n / cols;
  size_t side = mode == 4 ? cols + 1 : 1;
  size_t stride = mul(width, mul(cols + 1, side));
  require(count == mul(rows, stride) && (!init_len || init_len == mul(rows, width)));
  vector<xgblood_CudaRule> rules(nodes * 12);
  vector<xgblood_CudaLeaf> paths(nodes);
  vector<double> bias(width);
  auto length = xgb_cuda_paths(tree, nodes, ids, trees, cols, SLICE(rules), SLICE(paths), SLICE(bias));
  if (!length) return host();
  paths.resize(length - 1);
  rules.resize(paths.empty() ? 0 : paths.back().end);
  static constexpr double quadrature[] = {
      0.033765242898423975, 0.16939530676686776, 0.38069040695840156, 0.6193095930415985,
      0.8306046932331322,   0.966234757101576,   0.08566224618958519, 0.18038078652406936,
      0.23395696728634552,  0.23395696728634552, 0.18038078652406936, 0.08566224618958519};
  d.init();
  auto r = d.trees.upload(rules.data(), rules.size() * sizeof(rules.front()));
  auto p = d.roots.upload(paths.data(), paths.size() * sizeof(paths.front()));
  auto b = d.base.upload(base, width * sizeof(float));
  auto a = d.masks.upload(bias.data(), width * sizeof(double));
  auto q = d.features.upload(quadrature, sizeof(quadrature));
  size_t tile = std::min(rows, std::max<size_t>(1, (1 << 23) / stride));
  vector<double> sums(mul(tile, stride));
  d.out.resize(mul(sums.size(), sizeof(double)));
  for (size_t first = 0; first < rows; first += tile) {
    size_t batch = std::min(tile, rows - first), size = batch * stride;
    size_t size_x = batch * cols, size_init = init_len ? batch * width : 0;
    auto data = d.x.upload(x + first * cols, size_x * sizeof(float));
    auto init = d.initial.upload(init_len ? initial + first * width : nullptr, size_init * sizeof(float));
    check(cuMemsetD8(d.out.ptr, 0, size * sizeof(double)));
    d.launch(d.explain, batch, data, size_x, cols, r, rules.size(), p, paths.size(),
             a, width, b, width, init, size_init, q, uint64_t(12), side, d.out.ptr, size);
    check(cuMemcpyDtoH(sums.data(), d.out.ptr, size * sizeof(double)));
    std::copy_n(sums.data(), size, output + first * stride);
  }
  return 1;
}

struct Training;
thread_local Training* current = nullptr;
struct Training {
  Device& dev;
  Training* old = current;
  std::exception_ptr failure;
  explicit Training(Device& d) : dev(d) { current = this; }
  ~Training() { current = old; }
};

template <auto Fn, class... Args>
auto run(string const& name, Args... args) -> decltype(Fn(args...)) {
  auto& dev = device(std::stoi(name.substr(5)));
  Context active(dev.ctx);
  if constexpr (std::is_same_v<decltype(Fn), decltype(&xgb_predict)>) {
    if constexpr (Fn == xgb_predict) return predict(dev, args...);
  }
  if constexpr (std::is_same_v<decltype(Fn), decltype(&xgb_vector_predict)>) {
    if constexpr (Fn == xgb_vector_predict) return vector_predict(dev, args...);
  }
  if constexpr (std::is_same_v<decltype(Fn), decltype(&xgn_explain)>) {
    if constexpr (Fn == xgn_explain) return explain(dev, args...);
  }
  Training training(dev);
  auto value = Fn(args...);
  if (training.failure) std::rethrow_exception(training.failure);
  return value;
}
}  // namespace xgb_cuda

XGB_DLL int xgb_cuda_histogram(uint32_t const* bins, size_t n, uint64_t stride,
                                  uint8_t const* packed, size_t bytes, uint64_t cols,
                                  void const* pairs, size_t rows, uint32_t const* order,
                                  size_t count, void* hist, size_t size) noexcept {
  auto active = xgb_cuda::current;
  if (!active || active->failure || !count || !cols) return 0;
  try {
    static_assert(sizeof(double) == 8);
    auto& d = active->dev;
    d.init();
    size_t output = mul(size, 2 * sizeof(double));
    size_t tiles = std::min<size_t>({128, count / 128, (64 << 20) / output});
    if (tiles < 4 || cols >= 1024) tiles = 1;
    d.hist.resize(output);
    auto& target = tiles == 1 ? d.hist : d.partial;
    target.resize(output * tiles);
    xgb_cuda::check(cuMemsetD8(target.ptr, 0, output * tiles));
    // The root visits every row. Its descendants only change the row selection.
    if (rows == count) {
      if (bytes) d.features.upload(packed, bytes);
      else d.features.upload(bins, mul(n, sizeof(uint32_t)));
      d.pairs.upload(pairs, mul(rows, 2 * sizeof(double)));
    }
    auto features = d.features.ptr;
    d.launch(d.histogram, cols * tiles, bytes ? CUdeviceptr(0) : features, n, stride,
             bytes ? features : CUdeviceptr(0), bytes, cols,
             d.pairs.ptr, rows,
             d.order.upload(order, mul(count, sizeof(uint32_t))), count, size, tiles, target.ptr,
             size * tiles);
    if (tiles > 1)
      d.launch(d.reduce, size, d.partial.ptr, size * tiles, d.hist.ptr, size);
    xgb_cuda::check(cuMemcpyDtoH(hist, d.hist.ptr, output));
    return 1;
  } catch (...) {
    active->failure = std::current_exception();
    return 0;
  }
}

XGB_DLL int xgblood_cuda_predict(int ordinal, float const* data, size_t count, uint64_t columns,
                                Node const* nodes, size_t node_count,
                                uint32_t const* roots, size_t tree_count, float const* leaves,
                                size_t leaf_count, float const* base, size_t width,
                                float const* initial, size_t init_len, float* out, size_t size,
                                uint32_t const* masks, size_t mask_len, uint32_t mode) {
  return guard([&]() -> int {
    auto& dev = xgb_cuda::device(ordinal);
    xgb_cuda::Context active(dev.ctx);
    if (mode == 1 || mode == 6) {
      require(xgb_cuda::vector_predict(dev, data, count, columns, nodes, node_count, roots,
                                      tree_count, leaves, leaf_count, base, width, initial, init_len,
                                      0, mode, out, size, masks, mask_len));
    } else {
      require(xgb_cuda::explain(dev, data, count, columns, nodes, node_count, roots, tree_count,
                               leaves, leaf_count, base, width, initial, init_len, out, size,
                               masks, mask_len, mode));
    }
    return 0;
  });
}

XGB_DLL int xgblood_cuda_leaf(int ordinal, int32_t const* ids, size_t rows, float const* leaves,
                             size_t count, size_t width, size_t stride, size_t step, float* out,
                             size_t size) {
  return guard([&]() -> int {
    if (!rows) return 0;
    auto& dev = xgb_cuda::device(ordinal);
    xgb_cuda::Context active(dev.ctx);
    dev.init();
    dev.launch(dev.leaf, rows, dev.roots.upload(ids, mul(rows, sizeof(int32_t))), rows,
               dev.leaves.upload(leaves, mul(count, sizeof(float))), count,
               width, stride, step, reinterpret_cast<CUdeviceptr>(out), size);
    xgb_cuda::check(cuStreamSynchronize(nullptr));
    return 0;
  });
}

XGB_DLL int xgblood_cuda_update(int ordinal, uint64_t (*fn)(void*), void* args, uint64_t* count) {
  return guard([&]() -> int {
    auto& dev = xgb_cuda::device(ordinal);
    xgb_cuda::Context active(dev.ctx);
    xgb_cuda::Training training(dev);
    *count = fn(args);
    if (training.failure) std::rethrow_exception(training.failure);
    return 0;
  });
}
