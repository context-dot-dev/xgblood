// Own foreign objects and marshal the XGBoost 3.5 C ABI into Blood slices.
#include <xgboost/c_api.h>
#include "xgb.h"
#include <json-c/json.h>
#ifdef XGBLOOD_CUDA
#include <cuda.h>
#ifdef XGBLOOD_NCCL
#include <dlfcn.h>
#include <nccl.h>
#endif
#include <unistd.h>
#endif
#include <sys/mman.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <future>
#include <thread>
#include <iomanip>
#include <map>
#include <random>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef XGBLOOD_SYCL
#include "../sycl/dispatch.hpp"
#endif

namespace {
using U = bst_ulong;
using std::string;
using std::vector;
using F = vector<float>;
using Node = xgblood_Node;
using J = json_object*;
thread_local string error, text;
thread_local void (*logger)(char const*) = nullptr;
void warning(const char* message) {
  if (logger)
    logger(message);
  else
    std::fprintf(stderr, "%s\n", message);
}
thread_local F result;
thread_local vector<U> shape;
thread_local vector<string> strings;
thread_local vector<char const*> pointers;
thread_local string globals =
    R"({"verbosity":1,"use_rmm":false,"use_cuda_async_pool":false,"nthread":0})";

void require(bool condition, const char* message = "Invalid argument") {
  if (!condition) throw std::invalid_argument(message);
}
void require(bool condition, string const& message) {
  if (!condition) throw std::invalid_argument(message);
}
template <class F>
int guard(F&& body) noexcept {
  try {
    return body();
  } catch (std::exception const& e) {
    error = e.what();
  } catch (...) {
    error = "Native call failed";
  }
  return -1;
}
#define SLICE(v) (v).data(), (v).size()
#define EMPTY nullptr, 0

size_t mul(size_t a, size_t b) {
  require(!b || a <= SIZE_MAX / b, "Array too large");
  return a * b;
}
std::shared_ptr<json_object> parse(char const* s) {
  require(s, "Invalid pointer argument: json_str");
  auto obj = std::shared_ptr<json_object>(json_tokener_parse(s), json_object_put);
  require(obj && json_object_is_type(obj.get(), json_type_object), "Expected JSON object");
  return obj;
}
J get(J o, const char* k) { return json_object_object_get(o, k); }
size_t length(J arr) {
  require(json_object_is_type(arr, json_type_array), "Expected array");
  return json_object_array_length(arr);
}
J at(J arr, size_t i) {
  require(i < length(arr));
  return json_object_array_get_idx(arr, i);
}
string str(J v) {
  require(v, "Missing JSON value");
  return json_object_get_string(v);
}
U number(J v) {
  require(v && json_object_is_type(v, json_type_int) && json_object_get_int64(v) >= 0);
  return json_object_get_uint64(v);
}
float config(J obj) {
  require(json_object_get_int(get(obj, "data_split_mode")) != 1,
          "Column-wise data split has been removed");
  return get(obj, "missing") ? json_object_get_double(get(obj, "missing")) : NAN;
}

struct Object {
  virtual ~Object() = default;
};
std::mutex registry;
std::map<void*, std::shared_ptr<Object>> objects;
uintptr_t serial = 0;
template <class T>
std::shared_ptr<T> lookup(void* h) {
  std::lock_guard<std::mutex> lock(registry);
  auto it = objects.find(h);
  require(it != objects.end(), "Invalid or expired handle");
  auto ptr = std::dynamic_pointer_cast<T>(it->second);
  require(bool(ptr), "Wrong handle type");
  return ptr;
}
void store(void** out, std::shared_ptr<Object> ptr) {
  require(out);
  std::lock_guard<std::mutex> lock(registry);
  require(serial < UINTPTR_MAX);
  auto key = reinterpret_cast<void*>(++serial);
  objects.emplace(key, std::move(ptr));
  *out = key;
}
template <class T>
void release(void* h) {
  auto obj = lookup<T>(h);
  std::lock_guard<std::mutex> lock(registry);
  require(objects.erase(h) == 1);
}

struct Dictionary {
  string type;
  vector<int32_t> offsets;
  vector<uint8_t> values;
  bool operator==(Dictionary const& other) const {
    return type == other.type && offsets == other.offsets && values == other.values;
  }
};
// Each matrix keeps at most one reusable value prediction. A new model
// generation invalidates the entry even after a reload into the same handle.
U generation() {
  static std::atomic<U> counter{1};
  return counter.fetch_add(1, std::memory_order_relaxed);
}
struct Prediction {
  U model;
  vector<U> dims;
  F values;
};
struct Matrix : Object {
  U revision = generation();
  std::shared_ptr<Prediction> prediction;
  std::shared_ptr<Matrix> gathered;
  U gathered_session = 0, gathered_step = 0;
  void invalidate() {
    revision = generation();
    prediction.reset();
    gathered.reset();
  }

  U rows = 0, cols = 0;
  bool proxy = false;
  F values, labels, weights, initial, feature_weights, lower, upper;
  vector<uint64_t> cut_ptr;
  F cuts;
  U cut_bins = 0;
  bool quantile = false;
#ifdef XGBLOOD_CUDA
  int gpu = -1;
#endif
  vector<uint32_t> group_ptr;
  std::map<U, Dictionary> dictionaries;
  std::map<string, vector<string>> features;
  float const* mapped = nullptr;
  ~Matrix() {
    if (mapped) munmap(const_cast<float*>(mapped), rows * cols * sizeof(float));
  }
  const float* data() const { return mapped ? mapped : values.data(); }
  F& info(const string& name) {
    if (name == "feature_weights") return feature_weights;
    if (name == "label_lower_bound") return lower;
    if (name == "label_upper_bound") return upper;
    if (name == "label") return labels;
    if (name == "weight") return weights;
    if (name == "base_margin") return initial;
    throw std::invalid_argument("Unknown field " + name);
  }
  void groups(char const* field, vector<U> const& v, bool column = false) {
    require(rows <= UINT32_MAX);
    vector<uint32_t> ptr = {0};
    if (string(field) == "qid") {
      require(v.size() <= UINT32_MAX && (column || v.size() == rows));
      for (U i = 1; i < v.size(); i++) {
        require(v[i] >= v[i - 1], "qid must be sorted in non-decreasing order");
        if (v[i] != v[i - 1]) ptr.push_back(i);
      }
      if (!v.empty()) ptr.push_back(v.size());
    } else {
      for (auto size : v) {
        require(size <= UINT32_MAX - ptr.back(), "Invalid group size");
        ptr.push_back(ptr.back() + size);
      }
    }
    invalidate();
    group_ptr.swap(ptr);
  }
  void set(char const* name, F v) {
    require(name);
    auto& dest = info(name);
    if (&dest == &feature_weights) {
      require(proxy || v.empty() || v.size() == cols);
      for (float x : v) require(std::isfinite(x) && x >= 0, "Feature weight must be greater than 0");
    } else
      require(v.empty() ||
                  (&dest == &weights && (proxy || v.size() < rows ||
                                         (!group_ptr.empty() && v.size() + 1 == group_ptr.size()))) ||
                  (!rows && &dest == &initial) || v.size() == rows ||
                  (&dest != &weights && rows && v.size() % rows == 0),
              &dest == &weights ? "Invalid sample weight length" : "Invalid metadata length");
    for (float x : v) {
      if (&dest == &labels)
        require(std::isfinite(x), "Label contains NaN, infinity or a value too large.");
      if (&dest == &weights)
        require(std::isfinite(x) && x >= 0, "Invalid sample weight, weights must be positive values");
      if (&dest == &initial) require(std::isfinite(x), "Invalid base margin");
    }
    // Repeated synchronization through the C++ DMatrix must preserve training caches.
    if (dest.size() == v.size() &&
        (v.empty() || std::memcmp(dest.data(), v.data(), v.size() * sizeof(float)) == 0)) return;
    invalidate();
    dest = std::move(v);
  }
};

#ifdef XGBLOOD_CUDA
#include "../cuda/runtime.inc"
#ifdef XGBLOOD_NCCL
#include "../cuda/nccl.inc"
#endif
#endif

// Synchronize completed shards before Spark checks the validation schema.
// Proxies and iterator batches can have different counts on each worker.
void store_matrix(void** out, std::shared_ptr<Matrix> m) {
  if (XGCommunicatorGetWorldSize() > 1) {
    // One MAX reduction gives the width range and the worker schema flags.
    uint64_t schema[] = {m->cols, m->cols ? UINT64_MAX - m->cols : 0,
                         !m->rows, !m->dictionaries.empty(), 0};
#ifdef XGBLOOD_NCCL
    schema[4] = m->gpu >= 0;
#endif
    if (XGCommunicatorAllreduce(schema, 5, 11, 0)) throw std::runtime_error(error);
    require(!schema[0] || schema[0] == UINT64_MAX - schema[1],
            "Inconsistent number of distributed features");
    require(!schema[2] || !schema[3],
            "A worker cannot have empty input when a dataframe with categorical features is used.");
    if (!m->rows && !m->cols) m->cols = schema[0];
#ifdef XGBLOOD_NCCL
    if (schema[4]) xgb_nccl::group.open(std::max(0, m->gpu));
#endif
  }
  store(out, std::move(m));
}

struct Array {
#ifdef XGBLOOD_CUDA
  xgb_cuda::Staged staging;
#endif
  U rows, cols, step, stride;
  uintptr_t address;
  string type;
  explicit Array(char const* desc) {
    auto holder = parse(desc);
    J obj = holder.get();
    auto dims = get(obj, "shape");
    require(length(dims) == 1 || length(dims) == 2);
    rows = number(at(dims, 0));
    cols = length(dims) == 2 ? number(at(dims, 1)) : 1;
    address = number(at(get(obj, "data"), 0));
    require(address || !mul(rows, cols));
    type = str(get(obj, "typestr"));
    require((type.size() == 3 || type.size() == 4) &&
            (type[0] == '<' || type[0] == '|' || type[0] == '='));
    type.erase(0, 1);
    require((type == "f16" && sizeof(long double) == 16) || type == "f4" || type == "f8" ||
                type == "f2" || type == "u8" || type == "u4" || type == "i4" || type == "i8" ||
                type == "u1" || type == "i1" || type == "u2" || type == "i2" || type == "b1",
            "Unsupported dtype");
    U width = type == "f16" ? 16 : type[1] - '0';
    auto steps = get(obj, "strides");
    step = steps ? number(at(steps, 0)) : mul(cols, width);
    stride = steps && length(dims) > 1 ? number(at(steps, 1)) : width;
    require(address <= UINTPTR_MAX - width &&
            (!rows || mul(rows - 1, step) <= UINTPTR_MAX - address - width));
    if (rows && cols)
      require(mul(cols - 1, stride) <= UINTPTR_MAX - address - width - (rows - 1) * step);
#ifdef XGBLOOD_CUDA
    if (rows && cols)
      address = staging.read(obj, address, (rows - 1) * step + (cols - 1) * stride + width,
                             cols, step, stride, type);
#endif
  }
  template <class T, class V>
  vector<T> read() const {
    vector<T> dst(mul(rows, cols));
    if constexpr (std::is_same_v<T, V>) {
      if (!dst.empty() && stride == sizeof(V) && step == cols * sizeof(V)) {
        std::memcpy(dst.data(), reinterpret_cast<const void*>(address), dst.size() * sizeof(V));
        return dst;
      }
    }
    for (U i = 0; i < rows; ++i)
      for (U j = 0; j < cols; ++j) {
        V v;
        std::memcpy(&v, reinterpret_cast<const void*>(address + i * step + j * stride), sizeof(v));
        if constexpr (std::is_same_v<T, U>) require(v >= 0);
        dst[i * cols + j] = v;
      }
    return dst;
  }
  template <class T = float>
  vector<T> copy() const {
    if constexpr (std::is_same_v<T, float>) {
      if (type == "f2") return read<T, _Float16>();
      if (type == "f4") return read<T, float>();
      if (type == "f8") return read<T, double>();
      if (type == "f16") return read<T, long double>();
    }
    if (type == "u8") return read<T, uint64_t>();
    if (type == "u4") return read<T, uint32_t>();
    if (type == "i4") return read<T, int32_t>();
    if (type == "i8") return read<T, int64_t>();
    if (type == "i2") return read<T, int16_t>();
    if (type == "u2") return read<T, uint16_t>();
    if (type == "u1" || type == "b1") return read<T, uint8_t>();
    if (type == "i1") return read<T, int8_t>();
    throw std::invalid_argument("Expected integer array");
  }
};
void clean(F& v, float missing) {
  for (auto& x : v) {
    if (x == missing) x = NAN;
    require(!std::isinf(x), "Input data contains `inf` or a value too large");
  }
}
void dense(Matrix& m, char const* s, float missing) {
  Array a(s);
  auto values = a.address ? a.copy() : F{};
  clean(values, missing);
  require(!m.mapped);
  m.values = std::move(values);
#ifdef XGBLOOD_CUDA
  m.gpu = xgb_cuda::input ? xgb_cuda::input->ordinal : -1;
#endif
  m.rows = a.rows;
  m.cols = a.cols;
  m.labels.clear();
  m.weights.clear();
  m.initial.clear();
}
void sparse(Matrix& m, char const* p, char const* i, char const* v, U size, bool csc, float missing) {
  auto offsets = Array(p).copy<U>(), indices = Array(i).copy<U>();
  auto values = Array(v).copy();
  clean(values, missing);
  require(!offsets.empty());
  if (!size && !indices.empty()) {
    auto last = *std::max_element(indices.begin(), indices.end());
    require(last < UINT64_MAX);
    size = last + 1;
  }
  m.rows = offsets.size() - 1;
  m.cols = size;
  if (csc) std::swap(m.rows, m.cols);
  m.values.assign(mul(m.rows, m.cols), NAN);
  require(
      xgn_sparse(SLICE(offsets), SLICE(indices), SLICE(values), size, csc, missing, SLICE(m.values)),
      "Invalid sparse matrix");
}
using Features = std::map<string, vector<string>>;
using Attrs = std::map<string, string>;
string metadata(Features const& features, Attrs const* attrs = nullptr) {
  auto obj = parse("{}");
  for (string key : {"feature_name", "feature_type"}) {
    auto list = json_object_new_array();
    json_object_object_add(obj.get(), (key + "s").c_str(), list);
    auto it = features.find(key);
    if (it != features.end())
      for (auto const& item : it->second)
        json_object_array_add(list, json_object_new_string(item.c_str()));
  }
  if (attrs) {
    auto map = json_object_new_object();
    json_object_object_add(obj.get(), "attributes", map);
    for (auto const& item : *attrs)
      json_object_object_add(map, item.first.c_str(), json_object_new_string(item.second.c_str()));
  }
  return str(obj.get());
}
void decode_metadata(string const& data, Features& features, Attrs* attrs = nullptr) {
  auto obj = parse(data.c_str());
  for (string key : {"feature_name", "feature_type"}) {
    auto list = get(obj.get(), (key + "s").c_str());
    for (U i = 0; i < length(list); i++) features[key].push_back(str(at(list, i)));
  }
  if (attrs) {
    auto map = get(obj.get(), "attributes");
    require(map && json_object_is_type(map, json_type_object));
    json_object_object_foreach(map, k, v) { (*attrs)[k] = str(v); }
  }
}
#include "dictionaries.inc"
string readfile(string const& path) {
  std::ifstream in(path, std::ios::binary);
  require(bool(in), "Cannot open " + path);
  return string(std::istreambuf_iterator<char>(in), {});
}
}  // namespace
void XGBoostVersion(int* a, int* b, int* c) {
  if (a) *a = 3;
  if (b) *b = 5;
  if (c) *c = 0;
}
char const* XGBGetLastError() { return error.c_str(); }
int XGBuildInfo(char const** out) {
  return guard([&]() -> int {
    require(out);
#ifdef XGBLOOD_SYCL
    *out =
        R"({"USE_OPENMP":true,"USE_CUDA":false,"USE_SYCL":true,"USE_NCCL":false,"USE_DLOPEN_NCCL":false,"BLOOD":true})";
#elif defined(XGBLOOD_NCCL)
    *out =
        R"({"USE_OPENMP":false,"USE_CUDA":true,"USE_NCCL":true,"USE_DLOPEN_NCCL":true,"BLOOD":true})";
#elif defined(XGBLOOD_CUDA)
    *out =
        R"({"USE_OPENMP":false,"USE_CUDA":true,"USE_NCCL":false,"USE_DLOPEN_NCCL":false,"BLOOD":true})";
#else
    *out =
        R"({"USE_OPENMP":false,"USE_CUDA":false,"USE_NCCL":false,"USE_DLOPEN_NCCL":false,"BLOOD":true})";
#endif
    return 0;
  });
}
int XGBSetGlobalConfig(const char* cfg) {
  return guard([&]() -> int {
    auto obj = parse(cfg);
    auto state = parse(globals.c_str());
    json_object_object_foreach(obj.get(), k, v) {
      require(get(state.get(), k), string("Unknown global configuration parameter ") + k);
      if (!strcmp(k, "use_cuda_async_pool")) {
        require(json_object_is_type(v, json_type_boolean), "use_cuda_async_pool must be bool");
#ifndef XGBLOOD_CUDA
        require(!json_object_get_boolean(v), "CUDA memory pools are unavailable");
#endif
      }
      if (!strcmp(k, "verbosity")) require(number(v) <= 3, "verbosity must be in [0,3]");
      if (!strcmp(k, "use_rmm"))
        require(json_object_is_type(v, json_type_boolean), "use_rmm must be bool");
      json_object_object_add(state.get(), k, json_object_get(v));
    }
    globals = str(state.get());
#ifdef XGBLOOD_CUDA
    xgb_cuda::async_pool = json_object_get_boolean(get(state.get(), "use_cuda_async_pool"));
#endif
    return 0;
  });
}
int XGBGetGlobalConfig(const char** out) {
  return guard([&]() -> int {
    require(out);
    *out = globals.c_str();
    return 0;
  });
}

int XGDMatrixCreateFromMat(const float* d, U rows, U cols, float missing, void** out) {
  return guard([&]() -> int {
    auto m = std::make_shared<Matrix>();
    m->rows = rows;
    m->cols = cols;
    U n = mul(rows, cols);
    require(d || !n);
    if (n) m->values.assign(d, d + n);
    clean(m->values, missing);
    store_matrix(out, m);
    return 0;
  });
}
int XGDMatrixCreateFromMat_omp(const float* d, U rows, U cols, float missing, void** out, int) {
  return XGDMatrixCreateFromMat(d, rows, cols, missing, out);
}
int XGDMatrixCreateFromDense(char const* d, char const* cfg, void** out) {
  return guard([&]() -> int {
    auto m = std::make_shared<Matrix>();
    dense(*m, d, config(parse(cfg).get()));
    store_matrix(out, m);
    return 0;
  });
}
int XGDMatrixCreateFromCSR(char const* p, char const* i, char const* v, U size, char const* cfg,
                           void** out) {
  return guard([&]() -> int {
    auto m = std::make_shared<Matrix>();
    sparse(*m, p, i, v, size, false, config(parse(cfg).get()));
    store_matrix(out, m);
    return 0;
  });
}
int XGDMatrixCreateFromCSC(char const* p, char const* i, char const* v, U size, char const* cfg,
                           void** out) {
  return guard([&]() -> int {
    auto m = std::make_shared<Matrix>();
    sparse(*m, p, i, v, size, true, config(parse(cfg).get()));
    store_matrix(out, m);
    return 0;
  });
}
int XGDMatrixCreateFromURI(char const* cfg, void** out) {
  return guard([&]() -> int {
    auto opts = parse(cfg);
    config(opts.get());
    auto path = str(get(opts.get(), "uri"));
    auto pos = path.find('?');
    if (pos == string::npos) {
      auto data = readfile(path);
      auto m = std::make_shared<Matrix>();
      U dims[10] = {};
      string info;
      auto read = [&]() {
        return xgn_data_read(reinterpret_cast<const uint8_t*>(data.data()), data.size(), dims, 10,
                             SLICE(m->values), SLICE(m->labels), SLICE(m->weights), SLICE(m->initial),
                             reinterpret_cast<uint8_t*>(info.data()), info.size(), SLICE(m->group_ptr),
                             SLICE(m->lower), SLICE(m->upper), SLICE(m->feature_weights));
      };
      require(read(), "Invalid binary DMatrix or missing URI parameter format");
      m->rows = dims[0];
      m->cols = dims[1];
      m->values.resize(mul(m->rows, m->cols));
      m->labels.resize(dims[2]);
      m->weights.resize(dims[3]);
      m->initial.resize(dims[4]);
      info.resize(dims[5]);
      m->group_ptr.resize(dims[6]);
      m->lower.resize(dims[7]);
      m->upper.resize(dims[8]);
      m->feature_weights.resize(dims[9]);
      require(read(), "Invalid binary DMatrix");
      decode_matrix_metadata(info, *m);
      if (!json_object_get_boolean(get(opts.get(), "silent")) &&
          json_object_get_int(get(parse(globals.c_str()).get(), "verbosity")) >= 2) {
        auto entries =
            std::count_if(m->values.begin(), m->values.end(), [](float v) { return !std::isnan(v); });
        string message = std::to_string(entries) + " entries loaded from " + path;
        if (logger)
          logger(message.c_str());
        else
          std::puts(message.c_str());
      }
      store_matrix(out, m);
      return 0;
    }
    auto data = readfile(path.substr(0, pos));
    auto query = path.substr(pos + 1);
    auto m = std::make_shared<Matrix>();
    U dims[6] = {};
    vector<U> qids;
    auto read_text = [&]() {
      return xgn_libsvm(reinterpret_cast<const uint8_t*>(data.data()), data.size(),
                        reinterpret_cast<const uint8_t*>(query.data()), query.size(), dims, 6,
                        SLICE(m->values), SLICE(m->labels), SLICE(m->weights), SLICE(qids));
    };
    require(read_text(),
            "Invalid text matrix or URI parameters. Specify ?format=csv or ?format=libsvm");
    m->rows = dims[0];
    m->cols = dims[1];
    m->values.assign(mul(m->rows, m->cols), NAN);
    m->labels.resize(dims[2]);
    m->weights.resize(dims[3]);
    qids.resize(dims[4]);
    require(read_text(), "Invalid text matrix values");
    if (!qids.empty()) m->groups("qid", qids);
    static std::once_flag text_warning;
    std::call_once(text_warning,
                   []() { warning("WARNING: Text file input has been deprecated since 3.1"); });
    store_matrix(out, m);
    return 0;
  });
}
__attribute__((visibility("default"))) void XGBAPISetLastError(char const* msg) {
  error = msg ? msg : "";
}
int XGDMatrixFree(void* h) {
  return guard([&]() -> int {
    release<Matrix>(h);
    return 0;
  });
}
int XGDMatrixNumRow(void* h, U* out) {
  return guard([&]() -> int {
    require(out);
    *out = lookup<Matrix>(h)->rows;
    return 0;
  });
}
int XGDMatrixNumCol(void* h, U* out) {
  return guard([&]() -> int {
    require(out);
    *out = lookup<Matrix>(h)->cols;
    return 0;
  });
}
int XGDMatrixNumNonMissing(void* h, U* out) {
  return guard([&]() -> int {
    require(out);
    auto m = lookup<Matrix>(h);
    *out = 0;
    for (U i = 0; i < m->rows * m->cols; i++) *out += !std::isnan(m->data()[i]);
    return 0;
  });
}
int XGDMatrixSetDenseInfo(void* h, const char* field, const void* data, U n, int type) {
  return guard([&]() -> int {
    require(data || !n);
    F dst(n);
    for (U i = 0; i < n; i++) switch (type) {
        case 1:
          dst[i] = static_cast<const float*>(data)[i];
          break;
        case 2:
          dst[i] = static_cast<const double*>(data)[i];
          break;
        case 3:
          dst[i] = static_cast<const uint32_t*>(data)[i];
          break;
        case 4:
          dst[i] = static_cast<const uint64_t*>(data)[i];
          break;
        default:
          throw std::invalid_argument("Unknown metadata type");
      }
    lookup<Matrix>(h)->set(field, std::move(dst));
    return 0;
  });
}
int XGDMatrixSetFloatInfo(void* h, const char* field, const float* data, U n) {
  return XGDMatrixSetDenseInfo(h, field, data, n, 1);
}
int XGDMatrixSetInfoFromInterface(void* h, const char* field, const char* data) {
  return guard([&]() -> int {
    require(field && data);
    auto m = lookup<Matrix>(h);
    bool column = false;
#ifdef XGBLOOD_CUDA
    // cuDF represents even scalar metadata as a list of columns. Its query
    // metadata is attached before row-count validation at training time.
    std::shared_ptr<json_object> columns;
    if (data[std::strspn(data, "\n\r\t ")] == '[') {
      columns = {json_tokener_parse(data), json_object_put};
      require(columns && length(columns.get()) == 1, "Expected a single metadata column");
      data = json_object_to_json_string(at(columns.get(), 0));
      column = true;
    }
#endif
    Array a(data);
    if (string(field) == "group" || string(field) == "qid") {
      if (a.type[0] == 'f') {
        auto values = a.copy();
        vector<U> ids;
        for (auto x : values) {
          require(x >= 0 && double(x) <= UINT32_MAX && std::floor(x) == x);
          ids.push_back(U(x));
        }
        m->groups(field, ids, column);
      } else
        m->groups(field, a.copy<U>(), column);
    } else
      m->set(field, a.copy());
    return 0;
  });
}
int XGDMatrixGetFloatInfo(void* h, const char* field, U* n, const float** out) {
  return guard([&]() -> int {
    require(field && n && out);
    result = lookup<Matrix>(h)->info(field);
    *n = result.size();
    *out = result.data();
    return 0;
  });
}
int XGDMatrixSetStrFeatureInfo(void* h, const char* field, char const** data, U n) {
  return guard([&]() -> int {
    auto m = lookup<Matrix>(h);
    require(field && (!n || (data && n == m->cols)));
    require(string(field) == "feature_name" || string(field) == "feature_type");
    vector<string> vals;
    for (U i = 0; i < n; i++) {
      require(data[i]);
      vals.emplace_back(data[i]);
    }
    if (string(field) == "feature_type")
      for (auto const& v : vals) {
        require(v == "q" || v == "c" || v == "i" || v == "int" || v == "float",
                "All feature_types must be one of {int, float, i, q, c}.");
      }
    m->invalidate();
    m->features[field] = std::move(vals);
    return 0;
  });
}
int XGDMatrixGetStrFeatureInfo(void* h, char const* field, U* n, char const*** out) {
  return guard([&]() -> int {
    require(field && n && out);
    auto m = lookup<Matrix>(h);
    auto it = m->features.find(field);
    strings = it == m->features.end() ? vector<string>{} : it->second;
    pointers.clear();
    for (auto const& s : strings) pointers.push_back(s.c_str());
    *n = pointers.size();
    *out = pointers.data();
    return 0;
  });
}
struct Proxy : Matrix {
  Proxy() { proxy = true; }
  void clear_batch() {
#ifdef XGBLOOD_CUDA
    gpu = -1;
#endif
    features.clear();
    dictionaries.clear();
    feature_weights.clear();
    lower.clear();
    upper.clear();
    group_ptr.clear();
    values.clear();
    rows = cols = 0;
    labels.clear();
    weights.clear();
    initial.clear();
  }
};

static void append_batch_metadata(Matrix& m, Matrix& batch, U start) {
  auto groups = m.group_ptr.empty() ? 0 : m.group_ptr.size() - 1;
  if (start && batch.rows) {
    require(m.group_ptr.empty() == batch.group_ptr.empty(), "Inconsistent group metadata");
  }
  if (!batch.group_ptr.empty()) {
    require(start + batch.rows <= UINT32_MAX && batch.group_ptr.back() == batch.rows,
            "Invalid group structure");
    if (m.group_ptr.empty()) m.group_ptr.push_back(0);
    for (U i = 1; i < batch.group_ptr.size(); ++i) m.group_ptr.push_back(start + batch.group_ptr[i]);
  }
  for (auto field : {"label", "weight", "base_margin", "label_lower_bound", "label_upper_bound"}) {
    auto& dst = m.info(field);
    auto& src = batch.info(field);
    auto grouped = &dst == &m.weights && !batch.group_ptr.empty();
    U prev = grouped ? groups : start;
    U length = grouped ? batch.group_ptr.size() - 1 : batch.rows;
    if (prev && length) {
      require(dst.size() / prev == src.size() / length, "Inconsistent metadata between batches");
    }
    dst.insert(dst.end(), src.begin(), src.end());
  }
}

int XGProxyDMatrixCreate(void** out) {
  return guard([&]() -> int {
    store(out, std::make_shared<Proxy>());
    return 0;
  });
}
int XGProxyDMatrixSetDataDense(void* h, const char* desc) {
  return guard([&]() -> int {
    dense(*lookup<Proxy>(h), desc, NAN);
    return 0;
  });
}
int XGDMatrixCreateFromCallback(void* iter, void* proxy, DataIterResetCallback* reset,
                                XGDMatrixCallbackNext* next, char const* cfg, void** out) {
  return guard([&]() -> int {
    require(out && next && reset);
    auto missing = config(parse(cfg).get());
    auto batch = lookup<Proxy>(proxy);
    auto m = std::make_shared<Matrix>();
    std::unique_ptr<FILE, decltype(&fclose)> file(tmpfile(), fclose);
    require(bool(file), "Cannot open batch cache");
    reset(iter);
    bool seen = false;
    for (;;) {
      batch->clear_batch();
      int rc = next(iter);
      require(rc >= 0, "Iterator failed");
      if (!rc) break;
      if (!seen) {
        m->cols = batch->cols;
        m->dictionaries = batch->dictionaries;
        m->features = batch->features;
        m->feature_weights = batch->feature_weights;
        seen = true;
      }
      require(m->cols == batch->cols && batch->rows <= UINT64_MAX - m->rows &&
                  batch->values.size() == mul(batch->rows, m->cols),
              "Invalid batch shape");
      require(m->features == batch->features && m->feature_weights == batch->feature_weights,
              "Inconsistent feature types, names or weights between batches");
      require(m->dictionaries == batch->dictionaries, "Inconsistent batch categories");
      clean(batch->values, missing);
      if (!batch->values.empty())
        require(fwrite(batch->data(), sizeof(float), batch->values.size(), file.get()) ==
                    batch->values.size(),
                "Batch cache write failed");
      append_batch_metadata(*m, *batch, m->rows);
      m->rows += batch->rows;
    }
    reset(iter);
    require(seen, "Must have at least 1 batch");
    if (!m->rows || !m->cols) {
      store_matrix(out, m);
      return 0;
    }
    require(fflush(file.get()) == 0, "Batch cache flush failed");
    auto ptr = mmap(nullptr, mul(mul(m->rows, m->cols), sizeof(float)), PROT_READ, MAP_PRIVATE,
                    fileno(file.get()), 0);
    require(ptr != MAP_FAILED, "Cannot map batch cache");
    m->mapped = static_cast<float const*>(ptr);
    store_matrix(out, m);
    return 0;
  });
}

namespace {
uint32_t prediction_link(uint32_t loss) {
  static const uint32_t links[] = {0, 1, 2, 3, 4, 3, 0, 3, 0, 5, 0, 7, 6, 0};
  require(loss < 14);
  return links[loss];
}
const vector<string> objectives = {"reg:squarederror",      "binary:logistic",   "multi:softprob",
                                   "count:poisson",         "binary:hinge",      "reg:gamma",
                                   "reg:pseudohubererror",  "reg:tweedie",       "reg:squaredlogerror",
                                   "reg:squaredlog1perror", "reg:absoluteerror", "reg:quantileerror",
                                   "reg:expectileerror",    "reg:normal"};
#include "linear.inc"
#include "categories.inc"
struct Booster;
float config_score(Booster const&, float);
struct Booster : Object {
  string device = "cpu";
#ifdef XGBLOOD_CUDA
  int requested_gpu = -1;
  bool strict_gpu = false;
  void check_gpu() const {
    if (requested_gpu >= 0 && strict_gpu)
      require(device == "cuda:" + std::to_string(requested_gpu),
              "GPU ordinal " + std::to_string(requested_gpu) + " is invalid");
  }
#endif
  template <auto Fn, class... Args>
  auto run(Args... args) const -> decltype(Fn(args...)) {
#ifdef XGBLOOD_CUDA
    if (device.rfind("cuda:", 0) == 0) return xgb_cuda::run<Fn>(device, args...);
#endif
#ifdef XGBLOOD_SYCL
    if (device == "sycl:cpu:0") return xgb_sycl::run<Fn>(args...);
#endif
    return Fn(args...);
  }

  string grow_updater;
  void set_intercept(F values) {
    require(!values.empty() &&
                std::all_of(values.begin(), values.end(), [](float v) { return std::isfinite(v); }),
            "Invalid base_score");
    if (values.size() == 1 && base.size() > 1) values.resize(base.size(), values.front());
    if (rounds()) {
      require(values.size() == base.size(), "Incompatible base_score width");
      convert(values);
      invalidate();
    }
    base.swap(values);
    automatic = false;
  }
  vector<uint32_t> category_masks;
  vector<int32_t> directions;
  vector<uint64_t> interactions;
  int nthread = 0;
  bool auto_tree = true;
  string interaction_spec;
  int rank = -1;
  bool unbiased = false;
  double bias_norm = 1;
  float projection = 1;
  bool logitraw = false;
  U cache_nodes = 65536, restored_components = 0;
  vector<double> bias;
  U components(U width) const {
    require(vector_leaf || projection == 1,
            "multi_projection_ratio requires multi_strategy=multi_output_tree");
    U n = restored_components ? restored_components : U(width * double(projection));
    require(n && n <= width, "Invalid multi_projection_ratio, must retain at least one target");
    require(n == width || directions.empty(),
            "Monotonic constraints are unsupported for projected gradients");
    return n;
  }
  void append_weights(F const& weights, U n, U width) {
    auto c = components(width);
    auto offset = node_weights.size();
    node_weights.resize(offset + mul(n, width));
    for (U i = 0; i < n; i++)
      std::copy_n(weights.data() + i * c, c, node_weights.data() + offset + i * width);
  }
  F levels;
  int survival = 0;
  float distribution = 0, dist_scale = 1;
  uint32_t link() const { return logitraw ? 0 : survival ? 3 : prediction_link(p.objective); }
  string objective_name() const {
    if (rank >= 0) return rank == 0 ? "rank:pairwise" : rank == 1 ? "rank:ndcg" : "rank:map";
    if (survival) return survival == 2 ? "survival:aft" : "survival:cox";
    return logitraw       ? "binary:logitraw"
           : reg_logistic ? "reg:logistic"
           : softmax      ? "multi:softmax"
                          : objectives.at(p.objective);
  }
  uint32_t pairs = 0;
  bool exponent = true, mean = false, normalize = true, normalize_score = true;
  std::mt19937 rank_rng;
  F tree_weights;
  bool dart = false, one_drop = false, weighted = false, forest = false;
  float rate = 0, skip = 0;
  bool updating = false, refresh_leaf = true;
  vector<Node> prior_nodes;
  vector<uint32_t> prior_roots, operations;
  LinearState linear;
  U cols = 0;
  uint32_t max_bin = 256;
  xgblood_Params p{0, 6, 256, 0.3f, 1, 0, 0, 1, 0, 1, 1, 1.5f, 0, 1, 0, 0, 0, 1, 1, 1, 1, 4, 64, 0, 0};
  vector<Node> nodes;
  vector<uint32_t> roots;
  F base{0.5f};
  vector<uint32_t> rng = vector<uint32_t>(625);
  bool no_metric = false, automatic = true, softmax = false, vector_leaf = false, reg_logistic = false;
  F node_weights, leaf_values;
  std::map<string, string> attrs;
  std::map<U, Dictionary> dictionaries;
  std::map<string, vector<string>> features;
  vector<string> metrics;
  static uint32_t metric_id(string const& raw) {
    auto name = raw.substr(0, raw.find('@'));
    if (!name.empty() && name.back() == '-') name.pop_back();
    static const vector<string> names = {"rmse",
                                         "mae",
                                         "rmsle",
                                         "mape",
                                         "error",
                                         "logloss",
                                         "merror",
                                         "mlogloss",
                                         "gamma-deviance",
                                         "gamma-nloglik",
                                         "poisson-nloglik",
                                         "tweedie-nloglik",
                                         "mphe",
                                         "quantile",
                                         "expectile",
                                         "normal-nloglik",
                                         "auc",
                                         "aucpr",
                                         "ndcg",
                                         "map",
                                         "pre",
                                         "ams",
                                         "cox-nloglik",
                                         "aft-nloglik",
                                         "interval-regression-accuracy"};
    auto it = std::find(names.begin(), names.end(), name);
    require(it != names.end(), "Unknown metric " + name);
    return it - names.begin();
  }
  Booster() { rng.back() = 625; }
  struct Index {
    U matrix, limit;
    vector<uint32_t> bins;
    vector<uint64_t> offsets;
    F cuts;
    vector<uint8_t> bytes;
    Index(Booster const& model, Matrix const& m, U max_bins)
        : matrix(m.revision),
          limit(max_bins),
          bins(mul(m.rows, m.cols)),
          offsets(m.cols + 1),
          cuts(mul(std::min(m.rows, max_bins), m.cols)),
          bytes(bins.size()) {
      auto encoded = model.run<xgn_index>(m.data(), bins.size(), m.cols, limit, SLICE(m.weights), SLICE(bins),
                               SLICE(offsets), SLICE(cuts), SLICE(bytes));
      require(encoded > 1, "Histogram index construction failed");
      cuts.resize(encoded / 2);
      if (!(encoded & 1)) vector<uint8_t>().swap(bytes);
    }
  };
  std::shared_ptr<const Index> index;
  U revision = generation(), margin_data = 0, margin_rounds = 0;
  F margins;
  void invalidate() {
    revision = generation();
    index.reset();
    margin_data = 0;
    margin_rounds = 0;
    margins.clear();
  }
  vector<uint32_t> vector_counts;
  vector<U> boundaries;
  U groups() const { return vector_leaf ? p.parallel : mul(base.size(), p.parallel); }
  U rounds() const {
    return linear.enabled          ? linear.rounds
           : vector_counts.empty() ? roots.size() / mul(base.size(), p.parallel)
                                   : vector_counts.size();
  }
  U boundary(U round) const {
    return vector_counts.empty() ? mul(round, mul(base.size(), p.parallel)) : boundaries.at(round);
  }
  void layout() {
    boundaries = {0};
    for (auto count : vector_counts) {
      require(!count || count == p.parallel, "Inconsistent vector forest size");
      boundaries.push_back(boundaries.back() + (count ? count : mul(base.size(), p.parallel)));
    }
    require(boundaries.back() == roots.size(), "Invalid iteration boundaries");
  }
  void expand_scalar(U round) {
    U width = base.size(), start = boundary(round);
    for (U i = start; i < boundary(round + 1); i++) {
      U end = i + 1 < roots.size() ? roots[i + 1] : nodes.size();
      for (U j = roots[i]; j < end; j++)
        if (nodes[j].left == -1) leaf_values[j * width + (i - start) % width] = nodes[j].value;
    }
  }
  void add_round(bool shared) {
    if (vector_counts.empty() && !shared) return;
    if (vector_counts.empty()) {
      vector_counts.assign((roots.size() - p.parallel) / mul(base.size(), p.parallel), 0);
      node_weights.resize(mul(nodes.size(), base.size()));
      leaf_values.resize(node_weights.size());
    }
    vector_counts.push_back(shared ? p.parallel : 0);
    layout();
    if (!shared) {
      leaf_values.resize(mul(nodes.size(), base.size()));
      node_weights.resize(leaf_values.size());
      expand_scalar(rounds() - 1);
    }
  }
  void set(string const& name, string const& v, vector<string>* unused = nullptr) {
    invalidate();
    if (name == "booster" && v == "dart") {
      require(!linear.enabled);
      dart = true;
      return;
    }
    if (name == "one_drop") {
      one_drop = v == "True" || v == "1" || v == "true";
      dart = true;
      return;
    }
    if (name == "sample_type") {
      require(v == "uniform" || v == "weighted");
      weighted = v == "weighted";
      dart = true;
      return;
    }
    if (name == "normalize_type") {
      require(v == "tree" || v == "forest");
      forest = v == "forest";
      dart = true;
      return;
    }
    if (linear.set(name, v, !roots.empty())) return;
    if (name == "multi_strategy") {
      require(v == "multi_output_tree" || v == "one_output_per_tree");
      vector_leaf = v == "multi_output_tree";
      rng.resize(vector_leaf ? 626 : 625);
      return;
    }
    if (name == "updater") {
      vector<uint32_t> steps;
      std::istringstream input(v);
      string op;
      string grow;
      while (std::getline(input, op, ',')) {
        if (op == "grow_colmaker" || op == "grow_histmaker" || op == "grow_quantile_histmaker"
#ifdef XGBLOOD_CUDA
            || op == "grow_gpu_hist" || op == "grow_gpu_approx"
#endif
        ) {
          require(steps.empty() && grow.empty(), "Growth must be the first updater");
          grow = op;
        } else {
          require(op == "prune" || op == "refresh", "Unsupported updater " + op);
          steps.push_back(op == "refresh");
        }
      }
      require(!grow.empty() || !steps.empty(), "Empty updater");
      grow_updater = std::move(grow);
      operations = std::move(steps);
      warning("WARNING: Explicit `updater` overrides tree_method.");
      return;
    }
    if (name == "process_type") {
      require(v == "default" || v == "update");
      updating = v == "update";
      if (!updating) {
        prior_nodes.clear();
        prior_roots.clear();
      }
      return;
    }
    if (name == "refresh_leaf") {
      refresh_leaf = v == "True" || v == "1" || v == "true";
      return;
    }
    if (name == "validate_parameters") return;
    if (name == "boost_from_average") {
      require(v == "1" || v == "0" || v == "true" || v == "false" || v == "True" || v == "False",
              "Invalid boost_from_average");
      automatic = v == "1" || v == "true" || v == "True";
      return;
    }
    if (name == "disable_default_eval_metric") {
      no_metric = v == "1" || v == "True" || v == "true";
      return;
    }
    if (name == "eval_metric") {
      if (v == "error@0.5") {
        set(name, "error");
        return;
      }
      metric_id(v);
      if (std::find(metrics.begin(), metrics.end(), v) == metrics.end()) metrics.push_back(v);
      return;
    }
    if (name == "debug_synchronize") return;
    if (name == "monotone_constraints") {
      string raw = v;
      if (raw.size() >= 2 && raw.front() == '(' && raw.back() == ')') {
        raw.front() = '[';
        raw.back() = ']';
      }
      auto args = parse(("{\"v\":" + raw + "}").c_str());
      auto list = get(args.get(), "v");
      require(length(list) <= cols,
              "The size of monotone constraint should be less or equal to the number of features");
      vector<int32_t> next(cols);
      for (U j = 0; j < length(list); j++) {
        auto dir = json_object_get_int(at(list, j));
        require(dir >= -1 && dir <= 1);
        next[j] = dir;
      }
      directions = std::move(next);
      return;
    }
    if (name == "interaction_constraints") {
      if (v.empty()) {
        interactions.clear();
        interaction_spec.clear();
        return;
      }
      auto args = parse(("{\"v\":" + v + "}").c_str());
      auto list = get(args.get(), "v");
      require(length(list) <= 64);
      vector<uint64_t> next(cols);
      for (U i = 0; i < length(list); i++) {
        auto group = at(list, i);
        for (U j = 0; j < length(group); j++) {
          auto entry = at(group, j);
          require(
              json_object_is_type(entry, json_type_int) || json_object_is_type(entry, json_type_double),
              "Expected numeric feature index");
          double id = json_object_get_double(entry);
          require(id >= 0 && id == std::floor(id) && id <= UINT32_MAX, "Invalid feature index");
          if (id < cols) next[U(id)] |= 1ULL << i;
        }
      }
      interactions = std::move(next);
      interaction_spec = v;
      return;
    }
    bool flag = v == "True" || v == "true" || v == "1";
    if (name == "lambdarank_pair_method") {
      require(v == "mean" || v == "topk");
      mean = v == "mean";
      return;
    }
    if (name == "lambdarank_unbiased") {
      unbiased = flag;
      return;
    }
    if (name == "lambdarank_normalization") {
      normalize = flag;
      return;
    }
    if (name == "lambdarank_score_normalization") {
      normalize_score = flag;
      return;
    }
    if (name == "ndcg_exp_gain") {
      exponent = flag;
      return;
    }
    if (name == "aft_loss_distribution") {
      require(v == "normal" || v == "logistic" || v == "extreme",
              "Expected normal, logistic or extreme");
      distribution = v == "normal" ? 0 : v == "logistic" ? 1 : 2;
      return;
    }
    if (name == "quantile_alpha" || name == "expectile_alpha" ||
        (name == "base_score" && v.size() && v.front() == '[')) {
      auto args = parse(("{\"v\":" + v + "}").c_str());
      auto list = get(args.get(), "v");
      F values;
      if (json_object_is_type(list, json_type_array)) {
        for (U i = 0; i < length(list); i++) values.push_back(json_object_get_double(at(list, i)));
      } else
        values.push_back(json_object_get_double(list));
      require(!values.empty());
      if (name == "base_score") {
        set_intercept(std::move(values));
        return;
      }
      for (float alpha : values)
        require(alpha >= 0 && alpha <= 1, name + " must be in the range [0.0, 1.0]");
      require(std::is_sorted(values.begin(), values.end()),
              name + " must be sorted in ascending order.");
      require(!rounds() || values == levels);
      levels = values;
      if (!rounds()) base.resize(levels.size(), base.front());
      return;
    }
    if (name == "objective") {
      if (v == "reg:linear") {
        warning("WARNING: reg:linear is now deprecated in favor of reg:squarederror.");
        return set(name, "reg:squarederror");
      }
      survival = 0;
      logitraw = v == "binary:logitraw";
      if (v == "survival:cox" || v == "survival:aft") {
        rank = -1;
        survival = v == "survival:aft" ? 2 : 1;
        p.objective = 0;
        if (!rounds() && automatic) base = {survival == 2 ? 0.5f : 1.0f};
        return;
      }
      if (v == "rank:ndcg" || v == "rank:map" || v == "rank:pairwise") {
        rank = v == "rank:pairwise" ? 0 : v == "rank:ndcg" ? 1 : 2;
        p.objective = 0;
        if (!rounds() && automatic) base = {0};
        return;
      }
      rank = -1;
      auto it = std::find(objectives.begin(), objectives.end(), v);
      uint32_t obj = logitraw || v == "reg:logistic" ? 1
                     : v == "multi:softmax"          ? 2
                                                     : it - objectives.begin();
      require(obj < objectives.size() && (!rounds() || obj == p.objective),
              "Unsupported or incompatible objective " + v);
      if (obj == 13 && !rounds()) base.resize(2, base.front());
      p.objective = obj;
      reg_logistic = v == "reg:logistic";
      softmax = v == "multi:softmax";
      return;
    }
    if (name == "tree_method") {
      auto_tree = v == "auto";
      if (v == "hist" || v == "auto") {
        p.max_bins = max_bin;
        return;
      }
      if (v == "exact") {
        p.max_bins = 0;
        return;
      }
      if (v == "approx") {
        p.max_bins = max_bin | (1u << 31);
        return;
      }
      throw std::invalid_argument("Invalid Input: tree_method " + v);
    }
    if (name == "booster" && v == "gbtree") return;
#ifdef XGBLOOD_CUDA
    if (name == "fail_on_invalid_gpu_id") {
      strict_gpu = v == "True" || v == "1" || v == "true";
      return;
    }
    require(name != "gpu_id", "`gpu_id` has been removed. Use device instead.");
#endif
    if (name == "device") {
#ifdef XGBLOOD_CUDA
      requested_gpu = -1;
      if (v.rfind("cuda", 0) == 0 || v.rfind("gpu", 0) == 0) {
        device = xgb_cuda::select(v, requested_gpu);
        return;
      }
#endif
#ifdef XGBLOOD_SYCL
      if (v.rfind("sycl", 0) == 0) {
        device = xgb_sycl::select(v);
        return;
      }
#endif
      if (v == "cpu") {
        device = "cpu";
        return;
      }
      require(v == "cuda" || v.rfind("cuda:", 0) == 0, "Unknown device " + v);
      device = "cpu";
      warning("WARNING: CUDA is unavailable. Using CPU.");
      return;
    }
    if (name == "verbosity") return;
    if (name == "nthread" || name == "n_jobs") {
      nthread = std::stoi(v);
      return;
    }
    if (name == "grow_policy") {
      require(v == "depthwise" || v == "lossguide");
      p.lossguide = v == "lossguide";
      return;
    }
    if (name == "sampling_method") {
      require(v == "uniform" || v == "gradient_based");
      p.sampling_method = v == "gradient_based";
      return;
    }
    if (name == "seed_per_iteration") {
      p.seed_round = v == "1" || v == "true" || v == "True";
      return;
    }

    if (name == "booster") throw std::invalid_argument("Unsupported booster " + v);

    static const vector<string> numeric = {"aft_loss_distribution_scale",
                                           "alpha",
                                           "base_score",
                                           "colsample_bylevel",
                                           "colsample_bynode",
                                           "colsample_bytree",
                                           "eta",
                                           "gamma",
                                           "huber_slope",
                                           "lambda",
                                           "lambdarank_bias_norm",
                                           "lambdarank_num_pair_per_sample",
                                           "learning_rate",
                                           "max_bin",
                                           "max_cached_hist_node",
                                           "max_cat_threshold",
                                           "max_cat_to_onehot",
                                           "max_delta_step",
                                           "max_depth",
                                           "max_leaves",
                                           "min_child_weight",
                                           "min_split_loss",
                                           "multi_projection_ratio",
                                           "num_class",
                                           "num_parallel_tree",
                                           "num_target",
                                           "random_state",
                                           "rate_drop",
                                           "reg_alpha",
                                           "reg_lambda",
                                           "scale_pos_weight",
                                           "seed",
                                           "skip_drop",
                                           "subsample",
                                           "tweedie_variance_power"};
    if (std::find(numeric.begin(), numeric.end(), name) == numeric.end()) {
      if (unused)
        unused->push_back(name);
      else
        warning(("WARNING: Parameter " + name + " is not used.").c_str());
      return;
    }
    size_t end;
    double x;
    try {
      x = std::stod(v, &end);
    } catch (std::exception const&) {
      throw std::invalid_argument("Invalid or unsupported parameter " + name + "=" + v);
    }
    require(end == v.size() && std::isfinite(float(x)), "Invalid value for " + name);
    auto integer = [&](double lo, double hi) {
      require(x >= lo && x <= hi && std::floor(x) == x, "Invalid " + name);
      return uint32_t(x);
    };
    if (name == "rate_drop" || name == "skip_drop") {
      require(x >= 0 && x <= 1);
      dart = true;
      (name == "rate_drop" ? rate : skip) = x;
    } else if (name == "multi_projection_ratio") {
      require(x > 0 && x <= 1, "Invalid multi_projection_ratio");
      projection = x;
      restored_components = 0;
    } else if (name == "max_cached_hist_node")
      cache_nodes = integer(1, UINT32_MAX);
    else if (name == "lambdarank_bias_norm") {
      require(x >= 0);
      bias_norm = x;
    } else if (name == "aft_loss_distribution_scale") {
      require(x > 0);
      dist_scale = x;
    } else if (name == "lambdarank_num_pair_per_sample")
      pairs = integer(1, INT32_MAX);
    else if (name == "num_parallel_tree") {
      require(!rounds() || x == p.parallel);
      p.parallel = integer(1, INT32_MAX);
    } else if (name == "num_target") {
      require(roots.empty() || x == base.size());
      base.resize(integer(1, INT32_MAX), base.front());
    } else if (name == "max_cat_to_onehot")
      p.max_cat_to_onehot = integer(1, INT32_MAX);
    else if (name == "max_cat_threshold")
      p.max_cat_threshold = integer(1, INT32_MAX);
    else if (name == "max_depth")
      p.depth = x == 0 ? INT32_MAX : integer(1, INT32_MAX);
    else if (name == "max_bin") {
      max_bin = integer(2, 65536);
      if (p.max_bins) p.max_bins = max_bin | (p.max_bins & (1u << 31));
    } else if (name == "max_leaves")
      p.max_leaves = integer(0, INT32_MAX);
    else if (name == "seed" || name == "random_state")
      p.seed = integer(0, UINT32_MAX);
    else if (name == "num_class") {
      require(roots.empty() || x == base.size() || x == 0);
      if (x) {
        base.resize(integer(2, INT32_MAX), base[0]);
        if (p.objective == 0) {
          softmax = true;
          p.objective = 2;
        }
      }
    } else if (name == "base_score") {
      set_intercept({float(x)});
    } else {
      require(x >= 0, "Invalid parameter " + name);
      if (name == "eta" || name == "learning_rate")
        p.eta = x;
      else if (name == "lambda" || name == "reg_lambda")
        p.lambda = x;
      else if (name == "alpha" || name == "reg_alpha")
        p.alpha = x;
      else if (name == "gamma" || name == "min_split_loss")
        p.gamma = x;
      else if (name == "min_child_weight")
        p.child = x;
      else if (name == "max_delta_step")
        p.delta = x;
      else if (name == "scale_pos_weight")
        p.scale = x;
      else if (name == "huber_slope") {
        require(x > 0);
        p.slope = x;
      } else if (name == "tweedie_variance_power") {
        require(x >= 1 && x < 2);
        p.rho = x;
      } else {
        require(x > 0 && x <= 1, "Invalid or unsupported parameter " + name + "=" + v);
        if (name == "subsample")
          p.subsample = x;
        else if (name == "colsample_bytree")
          p.by_tree = x;
        else if (name == "colsample_bylevel")
          p.by_level = x;
        else if (name == "colsample_bynode")
          p.by_node = x;
        else
          throw std::invalid_argument("Unsupported parameter " + name);
      }
    }
  }
  void convert(F& scores) const { convert_base(scores, link()); }
  F predict(Matrix const& m, int type = 1, U begin = 0, U end = 0, bool strict = false,
            vector<uint32_t> const& drop = {}) const {
    require(cols && cols >= m.cols, "Feature count mismatch");
    if (m.cols < cols) {
      Matrix padded;
      padded.cols = cols;
      padded.rows = m.rows;
      padded.initial = m.initial;
      padded.dictionaries = m.dictionaries;
      padded.values.resize(mul(cols, m.rows));
      require(xgn_pad(m.data(), m.rows * m.cols, m.cols, SLICE(padded.values), cols));
      return predict(padded, type, begin, end, strict, drop);
    }
    if (linear.enabled) return linear.predict(m, p, base, softmax, type, begin, end, strict);
    if (!end) end = rounds();
    require(type != 6 || begin == 0, "Predict leaf supports only ranges starting at zero");
    require(begin <= end && end <= rounds(), "Out of range for tree layers");
    auto const& initial = m.initial;
    F start_scores;
    if (roots.empty()) {
      start_scores = this->base;
      if (p.objective < 11 && p.objective != 2 && m.rows && m.labels.size() > m.rows)
        start_scores.resize(m.labels.size() / m.rows, start_scores.front());
      convert(start_scores);
    }
    auto const& base = roots.empty() ? start_scores : this->base;
    U first = boundary(begin), last = boundary(end), nt = last - first;
    bool shared = !vector_counts.empty();
    U count = mul(m.rows, base.size());
    shape = {m.rows};
    if (type == 6) {
      count = mul(m.rows, nt);
      require(!strict || !shared, "Strict leaf shape is unsupported for vector leaf trees");
      if (strict)
        shape.insert(shape.end(), {end - begin, base.size(), p.parallel});
      else if (nt != 1)
        shape.push_back(nt);
    } else {
      if (strict || base.size() != 1) shape.push_back(base.size());
      if (type >= 2 && type <= 4) {
        shape.push_back(cols + 1);
        count = mul(count, cols + 1);
        if (type == 4) {
          shape.push_back(cols + 1);
          count = mul(count, cols + 1);
        }
      } else
        require(type == 0 || type == 1, "Unsupported prediction mode");
    }
    F out(count);
    if (!m.rows || (!nt && type == 6)) {
      if (softmax && type == 0) {
        shape = {m.rows};
        if (strict) shape.push_back(1);
      }
      return out;
    }
    vector<Node> sliced;
    vector<uint32_t> starts;
    bool partial = begin || end < rounds();
    if (partial) {
      U offset = nt ? roots[first] : nodes.size();
      U limit = end == rounds() ? nodes.size() : roots[last];
      sliced.assign(nodes.begin() + offset, nodes.begin() + limit);
      starts.assign(roots.begin() + first, roots.begin() + last);
      require(xgn_relocate(SLICE(sliced), SLICE(starts), offset, 0), "Invalid tree layout");
    }
    if (!tree_weights.empty() && !shared) {
      if (!partial) sliced = nodes;
      auto& ids = partial ? starts : roots;
      require(xgn_weight(SLICE(sliced), SLICE(ids), tree_weights.data() + first, ids.size(),
                         drop.empty() ? nullptr : drop.data() + first, drop.empty() ? 0 : nt,
                         base.size(), p.parallel),
              "Invalid DART weights");
    }
    auto& tree = partial || (!shared && !tree_weights.empty()) ? sliced : nodes;
    auto& ids = partial ? starts : roots;
    F scratch;
    auto x = roots.empty() ? m.data() : category_data(m, dictionaries, scratch);
    auto counts = shared ? vector_counts.data() + begin : nullptr;
    auto rounds_used = shared ? end - begin : 0;
    auto leaf_count = shared ? mul(tree.size(), base.size()) : 0;
    auto leaves = leaf_count ? leaf_values.data() + mul(roots[first], base.size()) : nullptr;
    F scaled;
    if (leaf_count && !tree_weights.empty()) {
      require(tree_weights.size() == roots.size() && (drop.empty() || drop.size() == roots.size()));
      scaled.assign(leaves, leaves + leaf_count);
      require(xgn_vector_weight(SLICE(scaled), SLICE(ids), counts, rounds_used,
                                tree_weights.data() + first, nt,
                                drop.empty() ? nullptr : drop.data() + first, drop.empty() ? 0 : nt,
                                base.size(), p.parallel),
              "Invalid vector DART weights");
      leaves = scaled.data();
    }
    require(initial.empty() || initial.size() == mul(m.rows, base.size()), "Invalid base margin shape");
    auto predict_rows = [&](U begin_row, U end_row) {
      U rows = end_row - begin_row;
      U width = count / m.rows;
      auto input = x + begin_row * cols;
      auto margin = initial.empty() ? nullptr : initial.data() + begin_row * base.size();
      U margins = margin ? rows * base.size() : 0;
      auto output = out.data() + begin_row * width;
      if (type >= 2 && type <= 4) {
        require(run<xgn_explain>(input, rows * cols, cols, SLICE(tree), SLICE(ids), leaves,
                                 leaf_count, SLICE(base), margin, margins, output, rows * width,
                                 SLICE(category_masks), type), "Blood explanation failed");
      } else if (shared) {
        require(run<xgb_vector_predict>(input, rows * cols, cols, SLICE(tree), SLICE(ids), leaves,
                                        leaf_count, SLICE(base), margin, margins, link(), type,
                                        output, rows * width, SLICE(category_masks)),
                "Blood vector prediction failed");
      } else {
        require(run<xgb_predict>(input, rows * cols, cols, SLICE(tree), SLICE(ids), SLICE(base),
                                 margin, margins, link(), type == 6 ? 2 : type, output,
                                 rows * width, SLICE(category_masks)), "Blood prediction failed");
      }
    };
    U workers = 1;
    if (device == "cpu" && nthread > 1 && nt && m.rows >= 512) {
      auto limit = std::max(1u, std::thread::hardware_concurrency());
      U work = type >= 2 && type <= 4 ? 1024 : 65536;
      workers = std::min<U>({U(nthread), limit, m.rows / 256, 1 + m.rows / (1 + work / nt)});
    }
    if (workers == 1) {
      predict_rows(0, m.rows);
    } else {
      vector<std::future<void>> jobs;
      for (U i = 1; i < workers; ++i)
        jobs.emplace_back(std::async(std::launch::async, predict_rows, i * m.rows / workers,
                                     (i + 1) * m.rows / workers));
      predict_rows(0, m.rows / workers);
      for (auto& job : jobs) job.get();
    }
    if (type == 6 && base.size() > 1 && p.parallel > 1)
      require(xgn_leaf_order(SLICE(out), nt, counts, rounds_used, base.size(), p.parallel),
              "Invalid forest layout");
    if (softmax && type == 0) {
      require(xgn_class(SLICE(out), base.size()));
      out.resize(m.rows);
      shape = {m.rows};
      if (strict) shape.push_back(1);
    }
    return out;
  }
  // Blood preserves deleted slots while pruning. The public wire representation
  // uses dense node indices, so reindex both roots and child references once.
  static void compact_layer(vector<Node>& layer, vector<uint32_t>& starts) {
    auto count = xgn_compact(SLICE(layer), SLICE(starts));
    require(count || layer.empty(), "Invalid pruned tree");
    layer.resize(count);
  }
  void modify(Matrix const& m) {
    require(!vector_leaf && !linear.enabled && grow_updater.empty() && !operations.empty(),
            "Only prune and refresh can modify existing trees.");
    const bool first = prior_roots.empty();
    auto const& source = first ? nodes : prior_nodes;
    auto const& all = first ? roots : prior_roots;
    U start = first ? 0 : roots.size(), end = start + groups();
    require(end <= all.size(),
            "No more tree left for updating. Boosting rounds can not exceed previous training rounds");
    U offset = all[start], limit = end == all.size() ? source.size() : all[end];
    vector<Node> layer(source.begin() + offset, source.begin() + limit);
    vector<uint32_t> starts(all.begin() + start, all.begin() + end);
    require(xgn_relocate(SLICE(layer), SLICE(starts), offset, 0), "Invalid tree layout");
    F margins;
    if (first) {
      margins = m.initial;
      if (margins.empty()) {
        margins.resize(mul(m.rows, base.size()));
        require(xgn_initial(SLICE(base), SLICE(margins)));
      }
    } else
      margins = predict(m);
    F scratch;
    auto x = category_data(m, dictionaries, scratch);
    require(xgb_update(SLICE(layer), SLICE(starts), SLICE(category_masks), x, m.rows * m.cols,
                       SLICE(m.labels), SLICE(m.weights), SLICE(margins), SLICE(levels), EMPTY, EMPTY,
                       SLICE(operations), &p, base.size(), refresh_leaf),
            "Tree update failed");
    compact_layer(layer, starts);
    require(xgn_append(SLICE(layer), SLICE(starts), first ? 0 : nodes.size()));
    if (first) {
      prior_nodes.swap(nodes);
      prior_roots.swap(roots);
    }
    nodes.insert(nodes.end(), layer.begin(), layer.end());
    roots.insert(roots.end(), starts.begin(), starts.end());
  }
  void update(int iter, Matrix const& m) {
#ifdef XGBLOOD_CUDA
    check_gpu();
    if (m.quantile && m.mapped) {
      if (m.gpu < 0) require(requested_gpu < 0, "CPU ExtMemQuantileDMatrix cannot be used for GPU");
      else require(requested_gpu >= 0, "GPU ExtMemQuantileDMatrix cannot be used for CPU");
    }
    if (m.quantile && m.gpu >= 0 && requested_gpu >= 0)
      require(m.gpu == requested_gpu, "Invalid device ordinal for quantile matrix");
#endif
    require(m.feature_weights.empty() || m.feature_weights.size() == m.cols,
            "Size of feature_weights must equal to number of columns.");
    require(m.cols &&
                (!m.rows || survival == 2 || (!m.labels.empty() && m.labels.size() % m.rows == 0)) &&
                (!cols || cols == m.cols),
            "Invalid training matrix or missing labels");
    if (!rounds() && m.rows && !survival && p.objective < 11 && p.objective != 2)
      base.resize(m.labels.size() / m.rows, base.front());
    require(iter >= 0, "Invalid iteration");
    require(p.objective != 2 || base.size() > 1, "A multiclass objective requires num_class > 1");
    if (survival == 2)
      require(m.lower.size() == m.rows && m.upper.size() == m.rows,
              "AFT requires lower and upper bounds");
    else
      require(m.labels.size() == mul(m.rows, p.objective == 2 || p.objective >= 11 ? 1 : base.size()),
              "Invalid label shape");
    if (p.objective == 11 || p.objective == 12)
      require(levels.size() == base.size(), "Expected one alpha per target");
    if (!xgn_labels(SLICE(m.labels), base.size(), p.objective, rank, exponent)) {
      if (rank == 1)
        require(false, "Relevance must be a non-negative integer. Set `ndcg_exp_gain` to false for "
                       "values above 31.");
      if (rank == 2) require(false, "MAP requires binary relevance");
      static const char* errors[] = {"Invalid label", "Invalid logistic label", "Invalid class label",
                                    "Labels must be non-negative", "Invalid hinge label",
                                    "Gamma labels must be positive", "Invalid label",
                                    "Labels must be non-negative", "Log labels must exceed -1",
                                    "Log labels must exceed -1"};
      require(false, p.objective < 10 ? errors[p.objective] : "Invalid label");
    }
    require(m.group_ptr.empty() || m.group_ptr.back() == m.rows, "Invalid query group structure");
    require(m.weights.empty() || m.weights.size() == m.rows || rank >= 0,
            "Invalid sample weight length");
    require(m.weights.empty() ||
                std::any_of(m.weights.begin(), m.weights.end(), [](float w) { return w > 0; }),
            "Sum of sample weights must not be zero");
    if (base.size() == 1 && vector_leaf) {
      vector_leaf = false;
      rng.resize(625);
    }
    components(base.size());
    if (updating) {
      modify(m);
      return;
    }
    if (!grow_updater.empty()) {
      require(!linear.enabled, "Invalid tree updater with gblinear");
      p.max_bins = grow_updater == "grow_colmaker"    ? 0
                   : (grow_updater == "grow_histmaker" || grow_updater == "grow_gpu_approx") ? max_bin | (1u << 31)
                                                      : max_bin;
    }
#ifdef XGBLOOD_CUDA
    require(p.max_bins || device.rfind("cuda:", 0) != 0, "Exact tree method requires CPU");
#endif
    require(p.max_bins || p.by_node == 1, "Exact tree method does not support column sample by node");
    if (!operations.empty())
      require(!grow_updater.empty() && !vector_leaf && rank < 0 && !survival,
              "A grow updater must precede prune or refresh when process_type is default");
    if (linear.enabled) {
      require(!vector_leaf && m.dictionaries.empty() && !survival && rank < 0,
              "Unsupported gblinear configuration");
      linear.update(m, p, base, automatic);
      cols = m.cols;
      return;
    }
    auto next = base;
    if (roots.empty() && (!automatic || survival)) convert(next);
    auto state = rng;
    F weights_after;
    vector<uint32_t> drop;
    if (dart) {
      weights_after = tree_weights;
      weights_after.resize(roots.size() + 1, 1.0f);
      if (!roots.empty()) {
        drop.resize(roots.size());
        require(xgb_dropout(state.data(), 625, SLICE(weights_after), SLICE(drop), rate, skip, p.eta,
                            weighted, forest, one_drop),
                "Unable to sample DART forest");
      }
      weights_after.resize(roots.size() + groups(), weights_after.back());
    }
    // Only additive hist layers on the same data return reusable, updated margins.
    bool reuse =
        !dart && !m.proxy && margin_data == m.revision && margin_rounds == rounds() && !margins.empty();
    auto initial = roots.empty() ? m.initial : reuse ? margins : predict(m, 1, 0, 0, false, drop);
    F updated;
    require(initial.empty() || initial.size() == mul(m.rows, base.size()),
            "Invalid shape of base_margin");
    U leaves = std::max<U>(1, std::min(m.rows, U(1) << std::min<uint32_t>(p.depth, 63)));
    if (p.max_leaves) leaves = std::min(leaves, U(p.max_leaves));
    vector<Node> layer(mul(2 * leaves - 1, groups()));
    vector<uint32_t> starts(groups());
    p.first_round = rounds();
    U n;
    F values, weights;
    auto params = p;
    params.eta /= p.parallel;
    F scratch;
    auto x = roots.empty() ? m.data() : category_data(m, dictionaries, scratch);
    vector<uint32_t> categories, masks;
    prepare_categories(m, p, mul(leaves - 1, groups()), x, categories, masks);
    if (!m.rows) {
      warning("WARNING: Empty dataset at worker: 0");
      if (roots.empty() && automatic && !survival) {
        std::fill(next.begin(), next.end(), link() == 1 ? 1e-6f : 0.0f);
        convert(next);
      }
      n = groups();
      for (U i = 0; i < n; ++i) {
        layer[i].left = layer[i].right = -1;
        starts[i] = i;
      }
      if (vector_leaf) {
        weights.resize(mul(n, components(base.size())));
        values.resize(mul(n, base.size()));
      }
    } else if (survival) {
      require(!vector_leaf && groups() == 1 && !dart);
      if (initial.empty()) initial.assign(m.rows, next.front());
      F grad(m.rows), hess(m.rows), labels = survival == 2 ? m.lower : m.labels,
                                    upper = survival == 2 ? m.upper : F{};
      if (survival == 2)
        require(xgn_intervals(SLICE(labels), SLICE(upper)), "Invalid survival interval");
      require(xgb_survival(SLICE(initial), SLICE(labels), SLICE(upper), SLICE(m.weights), distribution,
                           dist_scale, SLICE(grad), SLICE(hess)),
              "Survival gradients failed");
      n = run<xgb_boost>(x, m.rows * m.cols, SLICE(grad), SLICE(hess), SLICE(m.weights), &params,
                    SLICE(state), SLICE(m.feature_weights), SLICE(directions), SLICE(interactions),
                    SLICE(initial), SLICE(layer), 0, SLICE(categories), SLICE(masks));
    } else if (rank >= 0) {
      require(!vector_leaf && groups() == 1 && m.rows <= UINT32_MAX);
      auto ptr = m.group_ptr;
      if (ptr.empty()) ptr = {0, uint32_t(m.rows)};
      require(m.weights.empty() || m.weights.size() + 1 == ptr.size(),
              "Size of weights must be equal to the number of query groups");
      auto row_weights = expand_groups(ptr, m.weights, m.rows);
      if (initial.empty()) initial.assign(m.rows, base[0]);
      if (roots.empty()) rank_rng.seed(p.seed);
      uint32_t opts[] = {uint32_t(rank),
                         exponent,
                         mean,
                         pairs  ? pairs
                         : mean ? 1u
                                : 32u,
                         normalize,
                         normalize_score,
                         mean ? uint32_t(rank_rng()) : 0};
      F grad(m.rows), hess(m.rows);
      if (unbiased) {
        U width = 0;
        for (U j = 1; j < ptr.size(); j++) width = std::max<U>(width, ptr[j] - ptr[j - 1]);
        if (!mean) width = std::min<U>(width, opts[3]);
        if (bias.size() != 2 * width) bias.assign(2 * width, 1);
      } else
        bias.clear();
      require(xgb_rank(SLICE(initial), SLICE(m.labels), SLICE(m.weights), SLICE(ptr), opts, 7,
                       SLICE(bias), 1.0 / (1 + bias_norm), SLICE(grad), SLICE(hess)),
              "Ranking gradient failed");
      n = run<xgb_boost>(x, m.rows * m.cols, SLICE(grad), SLICE(hess), SLICE(row_weights), &params,
                    SLICE(state), SLICE(m.feature_weights), SLICE(directions), SLICE(interactions),
                    SLICE(initial), SLICE(layer), 0, SLICE(categories), SLICE(masks));
    } else if (vector_leaf) {
      U cap = layer.size() / p.parallel, c = components(base.size()), width = base.size();
      weights.resize(mul(layer.size(), c));
      values.resize(mul(layer.size(), width));
      n = 0;
      for (U t = 0; t < p.parallel; t++) {
        auto used = run<xgb_vector_step>(
            x, m.rows * m.cols, SLICE(m.labels), SLICE(m.weights), SLICE(initial), SLICE(next), &params,
            automatic && roots.empty() && t == 0, layer.data() + n, cap, weights.data() + n * c,
            cap * c, values.data() + n * width, cap * width, SLICE(levels), EMPTY, EMPTY, SLICE(state),
            SLICE(m.feature_weights), t, SLICE(directions), SLICE(interactions), SLICE(categories),
            SLICE(masks));
        require(used && used <= cap && xgn_append(layer.data() + n, used, starts.data() + t, 1, n),
                "Blood vector tree failed");
        n += used;
      }
    } else if (p.max_bins >= 2 && p.max_bins <= 65536 && p.objective <= 2 && categories.empty() &&
               !m.proxy && !m.mapped && !dart && operations.empty()) {
      if (!index || index->matrix != m.revision || index->limit != p.max_bins)
        index = std::make_shared<Index>(*this, m, p.max_bins);
      updated.resize(mul(m.rows, base.size()));
      n = run<xgn_hist>(SLICE(index->bins), SLICE(index->offsets), SLICE(index->cuts), SLICE(index->bytes),
                   SLICE(m.labels), SLICE(m.weights), SLICE(next), automatic && roots.empty(), &params,
                   SLICE(state), SLICE(m.feature_weights), SLICE(directions), SLICE(interactions),
                   SLICE(initial), SLICE(layer), SLICE(starts), SLICE(updated));
    } else
      n = run<xgb_train>(x, m.rows * m.cols, SLICE(m.labels), SLICE(m.weights), SLICE(next),
                    automatic && roots.empty(), &params, SLICE(state), SLICE(m.feature_weights),
                    SLICE(levels), SLICE(directions), SLICE(interactions), SLICE(initial), EMPTY, EMPTY,
                    0, 0, EMPTY, SLICE(layer), SLICE(starts), SLICE(categories), SLICE(masks));
    require(n && n <= layer.size(), "Blood training failed");
    if (!vector_leaf && p.parallel > 1 && base.size() > 1)
      require(xgn_interleave(layer.data(), n, SLICE(starts), base.size(), p.parallel));
    if (!operations.empty()) {
      if (initial.empty()) {
        initial.resize(mul(m.rows, next.size()));
        require(xgn_initial(SLICE(next), SLICE(initial)));
      }
      layer.resize(n);
      require(xgb_update(SLICE(layer), SLICE(starts), SLICE(masks), x, m.rows * m.cols, SLICE(m.labels),
                         SLICE(m.weights), SLICE(initial), SLICE(levels), EMPTY, EMPTY,
                         SLICE(operations), &params, next.size(), refresh_leaf),
              "Failed to update newly grown trees");
      compact_layer(layer, starts);
      n = layer.size();
    }
    require(xgn_append(layer.data(), n, SLICE(starts), nodes.size()), "Node offset overflow");
    if (nodes.capacity() < nodes.size() + n)
      nodes.reserve(std::max<U>(nodes.size() * 2, nodes.size() + n));
    roots.reserve(roots.size() + starts.size());
    append_categories(layer, n, masks, category_masks);
    if (roots.empty()) dictionaries = m.dictionaries;
    if (vector_leaf && vector_counts.empty() && !roots.empty()) {
      node_weights.resize(mul(nodes.size(), base.size()));
      leaf_values.resize(node_weights.size());
    }
    if (vector_leaf) append_weights(weights, n, base.size());
    if (vector_leaf)
      leaf_values.insert(leaf_values.end(), values.begin(), values.begin() + n * base.size());
    nodes.insert(nodes.end(), layer.begin(), layer.begin() + n);
    roots.insert(roots.end(), starts.begin(), starts.end());
    base.swap(next);
    rng.swap(state);
    tree_weights.swap(weights_after);
    cols = m.cols;
    add_round(vector_leaf);
    margins.swap(updated);
    margin_data = m.revision;
    margin_rounds = rounds();
    if (vector_leaf && vector_counts.size() > 1 &&
        std::count_if(vector_counts.begin(), vector_counts.end(), [](U n) { return n != 0; }) == 1)
      for (U r = 0; r + 1 < rounds(); r++) expand_scalar(r);
  }
};
}  // namespace

#include "distributed.inc"
int XGBoosterCreate(void* const dmats[], U n, void** out) {
  return guard([&]() -> int {
    require(!n || dmats);
    auto b = std::make_shared<Booster>();
    for (U i = 0; i < n; i++) b->cols = std::max(b->cols, lookup<Matrix>(dmats[i])->cols);
    store(out, b);
    return 0;
  });
}
int XGBoosterFree(void* h) {
  return guard([&]() -> int {
    release<Booster>(h);
    return 0;
  });
}
int XGBoosterSetParam(void* h, char const* name, char const* value) {
  return guard([&]() -> int {
    require(name && value);
    lookup<Booster>(h)->set(name, value);
    return 0;
  });
}
int XGBoosterSetParams(void* h, char const* cfg) {
  return guard([&]() -> int {
    auto b = lookup<Booster>(h);
    auto obj = parse(cfg);
    auto args = get(obj.get(), "params");
    auto copy = *b;
    vector<string> unused;
    for (U i = 0; i < length(args); i++) {
      auto pair = at(args, i);
      require(length(pair) == 2);
      copy.set(str(at(pair, 0)), str(at(pair, 1)), &unused);
    }
#ifdef XGBLOOD_CUDA
    copy.check_gpu();
#endif
    if (!unused.empty()) {
      std::sort(unused.begin(), unused.end());
      unused.erase(std::unique(unused.begin(), unused.end()), unused.end());
      std::ostringstream message;
      message << "WARNING: Parameters: { ";
      for (U i = 0; i < unused.size(); i++) message << (i ? ", " : "") << std::quoted(unused[i]);
      message << " } are not used.";
      warning(message.str().c_str());
    }
    *b = std::move(copy);
    return 0;
  });
}
int XGBoosterGetNumFeature(void* h, U* out) {
  return guard([&]() -> int {
    require(out);
    *out = lookup<Booster>(h)->cols;
    return 0;
  });
}
int XGBoosterBoostedRounds(void* h, int* out) {
  return guard([&]() -> int {
    require(out);
    *out = lookup<Booster>(h)->rounds();
    return 0;
  });
}
// A private DMatrix owns its native handle through the whole sketch operation.
// Borrow its contiguous or mmap-backed data instead of materializing a second CSR.
XGB_DLL int xgblood_batch_data(void* h, U rows, U cols, float const** data) {
  return guard([&]() -> int {
    auto m = lookup<Matrix>(h);
    require(data && m->rows == rows && m->cols == cols);
    *data = m->data();
    return 0;
  });
}

// The C++ DMatrix API exposes the last training index independently of the
// booster. Hist uses stable cuts. Approx refreshes them with each new Hessian.
XGB_DLL int xgblood_batch_info(void* h, void* d, uint32_t* bins, float const** hessian) {
  return guard([&]() -> int {
    auto b = lookup<Booster>(h);
    auto m = lookup<Matrix>(d);
    *bins = b->linear.enabled || b->updating || !m->rows ? 0 : b->p.max_bins;
    *hessian = nullptr;
    if (!(*bins >> 31) || b->p.objective == 0 || b->p.objective == 9) return 0;
    if (b->rank >= 0 || b->survival || b->dart || !b->rounds()) {
      *bins = 0;
      return 0;
    }
    auto margins = b->rounds() == 1 ? m->initial : b->predict(*m, 1, 0, b->rounds() - 1);
    result.resize(m->rows);
    require(xgn_index_hessian(SLICE(m->labels), SLICE(b->base), SLICE(margins), SLICE(b->levels),
                              &b->p, SLICE(result)), "Invalid approximate index data");
    *hessian = result.data();
    return 0;
  });
}

int XGBoosterUpdateOneIter(void* h, int iter, void* d) {
  return guard([&]() -> int {
    auto m = training_matrix(d);
    auto b = lookup<Booster>(h);
    require(b->p.max_bins || !XGCommunicatorIsDistributed(),
            "Exact tree method does not support distributed training");
    if (b->linear.enabled || b->p.max_bins == 0) {
      auto types = m->features.find("feature_type");
      require(m->dictionaries.empty() &&
                  (types == m->features.end() ||
                   std::find(types->second.begin(), types->second.end(), "c") == types->second.end()),
              "Exact and linear models do not support categorical features");
    }
    if (m->quantile)
      require(b->p.max_bins == b->max_bin, "Only the `hist` tree method supports QuantileDMatrix");
    if (m->quantile) require(m->cut_bins == b->p.max_bins, "Inconsistent `max_bin`");
    b->revision = generation();
    b->update(iter, *m);
    m->cut_bins = b->p.max_bins & 0x7fffffff;
    return 0;
  });
}
namespace {
string default_metric(Booster const&);
}
int XGBoosterEvalOneIter(void* h, int iter, void* ds[], char const* names[], U n, char const** out) {
  return guard([&]() -> int {
    require(out && (!n || (ds && names)));
    auto b = lookup<Booster>(h);
    std::ostringstream os;
    os << '[' << iter << ']' << std::fixed << std::setprecision(17);
    if (b->metrics.empty() && !b->no_metric) b->metrics.push_back(default_metric(*b));
    for (U i = 0; i < n; i++) {
      auto m = training_matrix(ds[i]);
      require(names[i]);
      require(m->group_ptr.empty() || m->group_ptr.back() == m->rows, "Invalid query group structure");
      auto margins = b->predict(*m);
      for (auto const& name : b->metrics) {
        auto pred = margins;
        double score = 0;
        float arg = name == "error"             ? 0.5f
                    : name == "mphe"            ? b->p.slope
                    : name == "tweedie-nloglik" ? b->p.rho
                                                : 1.0f;
        auto kind = b->metric_id(name);
        auto sep = name.find('@');
        F args{arg};
        if (kind >= 18 && kind <= 20)
          args = {sep == string::npos ? 0.0f : std::stof(name.substr(sep + 1)),
                  float(name.back() == '-'), float(b->exponent)};
        else if (sep != string::npos)
          args[0] = std::stof(name.substr(sep + 1));
        auto labels = m->labels;
        if (kind == 23 || kind == 24) {
          require(b->base.size() == 1 && m->lower.size() == m->rows && m->upper.size() == m->rows,
                  "Expected survival intervals");
          labels = m->lower;
          labels.insert(labels.end(), m->upper.begin(), m->upper.end());
          args = {b->distribution, b->dist_scale};
        } else {
          bool scalar = kind == 6 || kind == 7 || (kind >= 13 && kind <= 20);
          require(labels.size() == mul(m->rows, scalar ? 1 : b->base.size()) ||
                      ((kind == 16 || kind == 17) && labels.size() == pred.size()),
                  "Label and prediction size mismatch");
          if (kind == 13 || kind == 14) {
            args = b->levels;
            require(args.size() == b->base.size());
          }
          if (kind == 15) require(b->base.size() == 2);
          if (kind >= 21) require(b->base.size() == 1);
        }
        auto groups = m->group_ptr;
        if (kind < 16 || kind > 20) groups.clear();
        if ((kind >= 18 && kind <= 20) || !groups.empty())
          require(b->base.size() == 1, "Ranking requires one score per row");
        if (kind >= 18 && kind <= 20 && groups.empty()) groups = {0, uint32_t(m->rows)};
        require(m->weights.empty() || ((kind >= 16 && kind <= 20 && !m->group_ptr.empty())
                                           ? m->weights.size() + 1 == m->group_ptr.size()
                                           : m->weights.size() == m->rows),
                "Invalid sample weight length");
        require(xgb_metric(SLICE(pred), SLICE(labels), SLICE(m->weights), SLICE(groups), SLICE(args),
                           b->base.size(), b->survival == 2 ? 0 : b->link(), kind, &score, 1),
                "Blood metric failed");
        os << '\t' << names[i] << '-' << name << ':' << score;
      }
    }
    text = os.str();
    *out = text.c_str();
    return 0;
  });
}

namespace {
void output(void* h, Matrix const& m, J cfg, const U** dims, U* nd, const float** out) {
  require(dims && nd && out);
  require(!get(cfg, "ntree_limit"), "ntree_limit has been removed");
  auto b = lookup<Booster>(h);
  auto option = [&](char const* k) {
    auto value = get(cfg, k);
    if (value) require(json_object_get_int64(value) >= 0, "Out of range for tree layers");
    return value ? number(value) : 0;
  };
  auto type = option("type");
  require(type <= 6);
  vector<uint32_t> dropped;
  if (b->dart && !b->tree_weights.empty() && json_object_get_boolean(get(cfg, "training")) &&
      type <= 1) {
    auto weights = b->tree_weights;
    dropped.resize(weights.size());
    weights.push_back(1);
    require(xgb_dropout(b->rng.data(), 625, SLICE(weights), SLICE(dropped), b->rate, b->skip, b->p.eta,
                        b->weighted, b->forest, b->one_drop),
            "Unable to sample DART forest");
  }
  result = b->predict(m, type, option("iteration_begin"), option("iteration_end"),
                      json_object_get_boolean(get(cfg, "strict_shape")), dropped);
  *dims = shape.data();
  *nd = shape.size();
  *out = result.data();
}
uint32_t wire_id(Booster const& b) {
  return b.logitraw          ? 5
         : b.rank >= 0       ? 26 + b.rank
         : b.survival        ? 23 + b.survival
         : b.reg_logistic    ? 4
         : b.softmax         ? 3
         : b.p.objective > 2 ? b.p.objective + 10
                             : b.p.objective;
}
string booster_metadata(Booster const& b) {
  auto info = parse(metadata(b.features, &b.attrs).c_str());
  encode_category_metadata(info.get(), b);
  json_object_object_add(info.get(), "automatic", json_object_new_boolean(b.automatic));
  if (!b.vector_counts.empty())
    json_object_object_add(info.get(), "components",
                           json_object_new_uint64(b.components(b.base.size())));
  auto array = [&](char const* name, auto first, auto last) {
    auto list = json_object_new_array();
    json_object_object_add(info.get(), name, list);
    for (; first != last; ++first) json_object_array_add(list, json_object_new_double(*first));
  };
  if (!b.vector_counts.empty()) {
    auto counts = json_object_new_array();
    json_object_object_add(info.get(), "vector_counts", counts);
    for (auto n : b.vector_counts) json_object_array_add(counts, json_object_new_uint64(n));
  }
  if (!b.levels.empty()) array("levels", b.levels.begin(), b.levels.end());
  if (b.survival == 2) {
    json_object_object_add(info.get(), "aft_loss_distribution",
                           json_object_new_string(b.distribution == 0   ? "normal"
                                                  : b.distribution == 1 ? "logistic"
                                                                        : "extreme"));
    json_object_object_add(info.get(), "aft_loss_distribution_scale",
                           json_object_new_double(b.dist_scale));
  }
  if (b.rank >= 0) {
    auto params = json_object_new_object();
    json_object_object_add(info.get(), "lambdarank_param", params);
    auto field = [&](char const* k, string const& v) {
      json_object_object_add(params, k, json_object_new_string(v.c_str()));
    };
    field("lambdarank_pair_method", b.mean ? "mean" : "topk");
    field("lambdarank_num_pair_per_sample", std::to_string(b.pairs ? b.pairs : UINT32_MAX));
    field("lambdarank_normalization", std::to_string(b.normalize));
    field("lambdarank_score_normalization", std::to_string(b.normalize_score));
    field("ndcg_exp_gain", std::to_string(b.exponent));
    field("lambdarank_unbiased", std::to_string(b.unbiased));
    std::ostringstream norm;
    norm << std::setprecision(17) << b.bias_norm;
    field("lambdarank_bias_norm", norm.str());
    if (b.unbiased) {
      auto mid = b.bias.begin() + b.bias.size() / 2;
      array("ti+", b.bias.begin(), mid);
      array("tj-", mid, b.bias.end());
    }
  }
  json_object_object_add(info.get(), "parallel", json_object_new_uint64(b.p.parallel));
  json_object_object_add(info.get(), "scale_pos_weight", json_object_new_double(b.p.scale));
  json_object_object_add(info.get(), "huber_slope", json_object_new_double(b.p.slope));
  json_object_object_add(info.get(), "tweedie_variance_power", json_object_new_double(b.p.rho));
  if (b.dart) {
    auto list = json_object_new_array();
    json_object_object_add(info.get(), "weight_drop", list);
    for (auto value : b.tree_weights) json_object_array_add(list, json_object_new_double(value));
  }
  return str(info.get());
}
void set_wire_metadata(Booster& b, uint32_t id, string const& info) {
  b.logitraw = id == 5;
  b.reg_logistic = id == 4;
  b.softmax = id == 3;
  b.p.objective = b.logitraw || b.reg_logistic ? 1
                  : b.softmax                  ? 2
                  : id >= 24                   ? 0
                  : id >= 13                   ? id - 10
                                               : id;
  require(b.p.objective <= 13 && id <= 28);
  if (id >= 26)
    b.rank = id - 26;
  else if (id >= 24)
    b.survival = id - 23;
  decode_metadata(info, b.features, &b.attrs);
  auto obj = parse(info.c_str());
  decode_category_metadata(obj.get(), b);
  if (!b.linear.enabled)
    if (auto automatic = get(obj.get(), "automatic")) b.automatic = json_object_get_boolean(automatic);
  if (!b.leaf_values.empty()) {
    if (auto counts = get(obj.get(), "vector_counts"))
      for (U i = 0; i < length(counts); i++) b.vector_counts.push_back(number(at(counts, i)));
    if (b.vector_counts.empty()) b.vector_counts.assign(b.roots.size() / b.p.parallel, b.p.parallel);
    b.layout();
    for (U r = 0; r < b.rounds(); r++)
      if (!b.vector_counts[r]) b.expand_scalar(r);
    b.vector_leaf = b.vector_counts.back() != 0;
    b.rng.resize(b.vector_leaf ? 626 : 625);
  }
  if (auto c = get(obj.get(), "components")) {
    b.restored_components = number(c);
    b.projection = float(b.components(b.base.size())) / b.base.size();
  }
  if (auto list = get(obj.get(), "levels"))
    for (U i = 0; i < length(list); i++) b.levels.push_back(json_object_get_double(at(list, i)));
  for (auto key : {"aft_loss_distribution", "aft_loss_distribution_scale"})
    if (auto v = get(obj.get(), key)) b.set(key, str(v));
  if (auto params = get(obj.get(), "lambdarank_param")) {
    json_object_object_foreach(params, key, value) {
      if (str(value) != "4294967295") b.set(key, str(value));
    }
    for (auto name : {"ti+", "tj-"})
      if (auto list = get(obj.get(), name))
        for (U i = 0; i < length(list); i++) b.bias.push_back(json_object_get_double(at(list, i)));
  }
  if (auto weights = get(obj.get(), "weight_drop")) {
    b.dart = true;
    require(length(weights) == b.roots.size());
    for (U i = 0; i < length(weights); i++)
      b.tree_weights.push_back(json_object_get_double(at(weights, i)));
  }
  if (auto value = get(obj.get(), "huber_slope")) b.p.slope = json_object_get_double(value);
  if (auto value = get(obj.get(), "scale_pos_weight")) b.p.scale = json_object_get_double(value);
  if (auto value = get(obj.get(), "tweedie_variance_power")) b.p.rho = json_object_get_double(value);
}
#include "linear_io.inc"
string save(Booster const& b, bool binary) {
  if (b.linear.enabled) return save_linear(b, binary);
  auto writer = binary ? xgn_binary_write : xgn_write;
  auto meta = booster_metadata(b);
  auto encode = [&](uint8_t* buf, U n) {
    return writer(SLICE(b.nodes), SLICE(b.roots), SLICE(b.base), b.cols, wire_id(b), buf, n,
                  reinterpret_cast<const uint8_t*>(meta.data()), meta.size(), SLICE(b.node_weights),
                  SLICE(b.leaf_values));
  };
  auto n = encode(nullptr, 0);
  require(n, "Cannot encode model");
  string s(n, 0);
  require(encode(reinterpret_cast<uint8_t*>(s.data()), n) == n);
  return s;
}
void load(Booster& b, void const* buf, U n) {
  require(buf && n);
  U meta[8] = {};
  Booster next;
  auto bytes = static_cast<uint8_t const*>(buf);
  if (!xgn_read(bytes, n, meta, 8, EMPTY, EMPTY, EMPTY, EMPTY, EMPTY, EMPTY)) {
    load_linear(b, buf, n);
    return;
  }
  next.cols = meta[0];
  next.p.parallel = meta[6];
  next.base.resize(meta[2]);
  next.nodes.resize(meta[3]);
  next.roots.resize(meta[4]);
  next.automatic = false;
  next.node_weights.resize(meta[7]);
  next.leaf_values.resize(meta[7]);
  next.vector_leaf = meta[7] > 0;
  if (next.vector_leaf) next.rng.resize(626);
  string info(meta[5], 0);
  require(xgn_read(bytes, n, meta, 8, SLICE(next.nodes), SLICE(next.roots), SLICE(next.base),
                   reinterpret_cast<uint8_t*>(info.data()), info.size(), SLICE(next.node_weights),
                   SLICE(next.leaf_values)),
          "Model decoding failed");
  set_wire_metadata(next, meta[1], info);
  b = std::move(next);
}
}  // namespace
int XGBoosterPredictFromDMatrix(void* h, void* d, char const* cfg, const U** dims, U* nd,
                                const float** out) {
  return guard([&]() -> int {
    require(dims && nd && out);
    auto options = parse(cfg);
    auto m = lookup<Matrix>(d);
    auto b = lookup<Booster>(h);
    auto opt = options.get();
    auto zero = [&](char const* key) {
      auto value = get(opt, key);
      return !value || (json_object_is_type(value, json_type_int) && json_object_get_int64(value) == 0);
    };
    bool cache = !m->proxy && !b->roots.empty() && !get(opt, "ntree_limit") && zero("type") &&
                 zero("iteration_begin") && zero("iteration_end") &&
                 !json_object_get_boolean(get(opt, "training")) &&
                 !json_object_get_boolean(get(opt, "strict_shape"));
    if (cache) {
      auto hit = std::atomic_load(&m->prediction);
      if (hit && hit->model == b->revision) {
        shape = hit->dims;
        result = hit->values;
        *dims = shape.data();
        *nd = shape.size();
        *out = result.data();
        return 0;
      }
    }
    output(h, *m, opt, dims, nd, out);
    if (cache)
      std::atomic_store(&m->prediction,
                        std::make_shared<Prediction>(Prediction{b->revision, shape, result}));
    return 0;
  });
}
int XGBoosterPredictFromDense(void* h, char const* d, char const* cfg, void* proxy, const U** dims,
                              U* nd, const float** out) {
  return guard([&]() -> int {
    auto opts = parse(cfg);
    auto m = proxy ? lookup<Proxy>(proxy) : std::make_shared<Proxy>();
    auto initial = std::move(m->initial);
    dense(*m, d, config(opts.get()));
    m->initial = std::move(initial);
    output(h, *m, opts.get(), dims, nd, out);
    return 0;
  });
}
int XGBoosterPredictFromCSR(void* h, char const* p, char const* i, char const* v, U cols,
                            char const* cfg, void* proxy, const U** dims, U* nd, const float** out) {
  return guard([&]() -> int {
    auto opts = parse(cfg);
    auto m = proxy ? lookup<Proxy>(proxy) : std::make_shared<Proxy>();
    sparse(*m, p, i, v, cols, false, config(opts.get()));
    output(h, *m, opts.get(), dims, nd, out);
    return 0;
  });
}
int XGBoosterSaveModel(void* h, char const* path) {
  return guard([&]() -> int {
    require(path);
    string file = path;
    bool binary = file.size() < 5 || file.substr(file.size() - 5) != ".json";
    if (binary && (file.size() < 4 || file.substr(file.size() - 4) != ".ubj"))
      warning("WARNING: Saving model in the UBJSON format");
    auto data = save(*lookup<Booster>(h), binary);
    std::ofstream dst(path, std::ios::binary);
    dst.write(data.data(), data.size());
    dst.close();
    require(bool(dst), "Failed writing model");
    return 0;
  });
}
int XGBoosterLoadModel(void* h, char const* path) {
  return guard([&]() -> int {
    require(path);
    auto data = readfile(path);
    string file = path;
    auto pos = data.find_first_not_of(" \r\t\n", 1);
    bool json = pos != string::npos && data[pos] == '"';
    if (file.size() >= 5 && file.substr(file.size() - 5) == ".json")
      require(json, "Expected JSON {");
    else if (file.size() >= 4 && file.substr(file.size() - 4) == ".ubj")
      require(!json, "Expected UBJSON {");
    else
      warning(json ? "WARNING: Using JSON" : "WARNING: Using UBJSON");
    load(*lookup<Booster>(h), SLICE(data));
    return 0;
  });
}
int XGBoosterSaveModelToBuffer(void* h, char const* cfg, U* n, char const** out) {
  return guard([&]() -> int {
    auto format = str(get(parse(cfg).get(), "format"));
    require(n && out && (format == "json" || format == "ubj"), "Unknown model format");
    // Keep the previous model alive across a load-and-save round trip.
    thread_local string buffers[2];
    thread_local unsigned next = 0;
    auto& bytes = buffers[next];
    bytes = save(*lookup<Booster>(h), format == "ubj");
    next ^= 1;
    *n = bytes.size();
    *out = bytes.data();
    return 0;
  });
}
int XGBoosterLoadModelFromBuffer(void* h, void const* buf, U n) {
  return guard([&]() -> int {
    load(*lookup<Booster>(h), buf, n);
    return 0;
  });
}

namespace {

void string_output(U* n, char const*** out) {
  require(n && out);
  pointers.clear();
  for (auto const& s : strings) pointers.push_back(s.c_str());
  *n = pointers.size();
  *out = pointers.data();
}
}  // namespace
int XGBRegisterLogCallback(void (*callback)(char const*)) {
  return guard([&]() -> int {
    logger = callback;
    return 0;
  });
}
int XGDMatrixGetInfoRef(void* h, const char* field, char const** out) {
  return guard([&]() -> int {
    require(field && out);
    auto m = lookup<Matrix>(h);
    if (string(field) == "group_ptr") {
      text = "{\"data\":[" + std::to_string(reinterpret_cast<uintptr_t>(m->group_ptr.data())) +
             ",true],\"shape\":[" + std::to_string(m->group_ptr.size()) +
             "],\"typestr\":\"<u4\",\"version\":3}";
      *out = text.c_str();
      return 0;
    }
    auto& v = m->info(field);
    auto dims = std::to_string(v.size());
    if ((&v == &m->initial || &v == &m->labels) && m->rows && v.size() > m->rows) {
      require(v.size() % m->rows == 0, "Invalid metadata shape");
      dims = std::to_string(m->rows) + "," + std::to_string(v.size() / m->rows);
    }
    text = "{\"data\":[" + std::to_string(reinterpret_cast<uintptr_t>(v.data())) +
           ",true],\"shape\":[" + dims + "],\"typestr\":\"<f4\",\"version\":3}";
    *out = text.c_str();
    return 0;
  });
}
int XGDMatrixSliceDMatrixEx(void* h, const int* idx, U n, void** out, int allow_groups) {
  return guard([&]() -> int {
    require(idx || !n);
    auto m = lookup<Matrix>(h);
    auto dst = std::make_shared<Matrix>();
    require(allow_groups || m->group_ptr.empty(), "slice does not support group structure");
    dst->feature_weights = m->feature_weights;
    require(!m->quantile, "Slicing DMatrix is not supported for QuantileDMatrix");
    dst->cols = m->cols;
    dst->rows = n;
    dst->features = m->features;
    dst->dictionaries = m->dictionaries;
    auto gather = [&](const float* x, U len, U width, F& target) {
      target.resize(mul(n, width));
      require(xgn_slice(x, len, width, idx, n, SLICE(target)), "Row index out of bounds");
    };
    if (m->cols)
      gather(m->data(), m->rows * m->cols, m->cols, dst->values);
    else
      for (U i = 0; i < n; ++i) require(idx[i] >= 0 && U(idx[i]) < m->rows, "Row index out of bounds");
    for (auto field : {"label", "weight", "base_margin", "label_lower_bound", "label_upper_bound"}) {
      auto& v = m->info(field);
      if (&v == &m->weights && v.size() + 1 == m->group_ptr.size()) continue;
      if (!v.empty()) {
        require(m->rows > 0 && v.size() % m->rows == 0);
        gather(SLICE(v), v.size() / m->rows, dst->info(field));
      }
    }
    store(out, dst);
    return 0;
  });
}
int XGDMatrixSliceDMatrix(void* h, const int* idx, U n, void** out) {
  return XGDMatrixSliceDMatrixEx(h, idx, n, out, 0);
}
int XGDMatrixGetDataAsCSR(void* h, char const* cfg, U* ptr, unsigned* indices, float* values) {
  return guard([&]() -> int {
    auto m = lookup<Matrix>(h);
    U n;
    require(XGDMatrixNumNonMissing(h, &n) == 0 && ptr && (!n || (indices && values)));
    parse(cfg);
    require(xgn_csr(m->data(), m->rows * m->cols, m->cols, ptr, m->rows + 1, indices, n, values, n));
    if (m->quantile)
      require(xgn_quantized_csr(SLICE(m->cut_ptr), SLICE(m->cuts), indices, n, values, n));
    return 0;
  });
}
int XGBoosterReset(void* h) {
  return guard([&]() -> int {
    auto b = lookup<Booster>(h);
    b->invalidate();
    b->margins.shrink_to_fit();
    b->nodes.shrink_to_fit();
    b->roots.shrink_to_fit();
    return 0;
  });
}
int XGBoosterSetAttr(void* h, const char* k, const char* v) {
  return guard([&]() -> int {
    require(k);
    auto b = lookup<Booster>(h);
    if (v)
      b->attrs[k] = v;
    else
      b->attrs.erase(k);
    return 0;
  });
}
int XGBoosterGetAttr(void* h, const char* k, const char** out, int* success) {
  return guard([&]() -> int {
    require(k && out && success);
    auto b = lookup<Booster>(h);
    auto it = b->attrs.find(k);
    *success = it != b->attrs.end();
    if (*success) {
      text = it->second;
      *out = text.c_str();
    } else
      *out = nullptr;
    return 0;
  });
}
int XGBoosterGetAttrNames(void* h, U* n, const char*** out) {
  return guard([&]() -> int {
    auto b = lookup<Booster>(h);
    strings.clear();
    for (auto& item : b->attrs) strings.push_back(item.first);
    string_output(n, out);
    return 0;
  });
}
int XGBoosterSetStrFeatureInfo(void* h, const char* field, char const** data, U n) {
  return guard([&]() -> int {
    require(field && (!n || data));
    require(string(field) == "feature_name" || string(field) == "feature_type");
    vector<string> vals;
    for (U i = 0; i < n; i++) {
      require(data[i]);
      vals.emplace_back(data[i]);
    }
    lookup<Booster>(h)->features[field] = std::move(vals);
    return 0;
  });
}
int XGBoosterGetStrFeatureInfo(void* h, const char* field, U* n, char const*** out) {
  return guard([&]() -> int {
    require(field);
    auto b = lookup<Booster>(h);
    auto it = b->features.find(field);
    strings = it == b->features.end() ? vector<string>{} : it->second;
    string_output(n, out);
    return 0;
  });
}
namespace {
// Public tree indices are class-major within each boosting round.
U internal_tree(Booster const& b, U index) {
  require(index < b.roots.size(), "Invalid tree index.");
  if (b.p.parallel == 1 || b.base.size() == 1) return index;
  U first = 0;
  if (b.vector_counts.empty())
    first = index - index % mul(b.p.parallel, b.base.size());
  else {
    auto it = std::upper_bound(b.boundaries.begin(), b.boundaries.end(), index);
    require(it != b.boundaries.begin() && it != b.boundaries.end());
    first = *(it - 1);
    if (*it - first == b.p.parallel) return index;
  }
  auto local = index - first;
  return first + (local % b.p.parallel) * b.base.size() + local / b.p.parallel;
}

Features feature_map(Booster const& b, string const& path, J custom = nullptr) {
  if (!path.empty()) {
    auto file = readfile(path);
    if (!file.empty()) {
      auto raw = reinterpret_cast<const uint8_t*>(file.data());
      auto size = xgn_feature_map(raw, file.size(), b.cols, EMPTY);
      require(size, "Invalid feature map");
      string encoded(size, 0);
      require(xgn_feature_map(raw, file.size(), b.cols, reinterpret_cast<uint8_t*>(encoded.data()),
                              size) == size);
      Features result;
      decode_metadata(encoded, result);
      return result;
    }
  }
  auto result = b.features;
  if (custom && length(custom)) {
    auto& names = result["feature_name"];
    names.clear();
    for (U i = 0; i < length(custom); ++i) names.push_back(str(at(custom, i)));
  }
  for (auto const& pair : result)
    require(pair.second.empty() || pair.second.size() == b.cols, "Feature count mismatch");
  return result;
}
}  // namespace
int XGBoosterFeatureScore(void* h, char const* cfg, U* n, char const*** names, U* nd, const U** dims,
                          const float** out) {
  return guard([&]() -> int {
    require(n && names && nd && dims && out);
    auto b = lookup<Booster>(h);
    auto opts = parse(cfg);
    auto map = get(opts.get(), "feature_map");
    auto features = feature_map(*b, map ? str(map) : "", get(opts.get(), "feature_names"));
    auto mode = str(get(opts.get(), "importance_type"));
    const vector<string> types = {"weight", "gain", "cover", "total_gain", "total_cover"};
    auto kind = std::find(types.begin(), types.end(), mode) - types.begin();
    vector<U> counts(b->cols);
    F scores;
    U width = 1;
    if (b->linear.enabled) {
      require(kind == 0, "gblinear only has `weight` defined for feature importance.");
      if (auto trees = get(opts.get(), "tree_idx"))
        require(!length(trees), "gblinear does not support tree selection");
      width = b->base.size();
      require(b->linear.initialized && b->linear.coef.size() == mul(b->cols + 1, width),
              "Model is not initialized");
    } else {
      scores.resize(b->cols);
      vector<uint32_t> selected;
      if (auto trees = get(opts.get(), "tree_idx")) {
        for (U i = 0; i < length(trees); ++i)
          selected.push_back(internal_tree(*b, number(at(trees, i))));
      }
      require(xgn_importance(SLICE(b->nodes), SLICE(b->roots), SLICE(selected), kind, SLICE(counts),
                             SLICE(scores)),
              "Invalid importance type");
    }
    auto it = features.find("feature_name");
    bool named = it != features.end() && !it->second.empty();
    require(!named || it->second.size() == b->cols, "Feature name count mismatch");
    strings.clear();
    result.clear();
    for (U i = 0; i < b->cols; i++)
      if (b->linear.enabled || counts[i]) {
        strings.push_back(named ? it->second[i] : "f" + std::to_string(i));
        if (!b->linear.enabled) result.push_back(scores[i]);
      }
    if (b->linear.enabled) result.assign(b->linear.coef.begin(), b->linear.coef.end() - width);
    string_output(n, names);
    shape = {*n};
    if (width > 1) shape.push_back(width);
    *nd = shape.size();
    *dims = shape.data();
    *out = result.data();
    return 0;
  });
}

// The default, uninitialized communicator is the single local process.
int XGCommunicatorPrint(char const* message) {
  return guard([&]() -> int {
    require(message);
    if (logger)
      logger(message);
    else
      std::puts(message);
    return 0;
  });
}
int XGDMatrixSaveBinary(void* h, char const* path, int) {
  return guard([&]() -> int {
    require(path);
    auto m = lookup<Matrix>(h);
    auto info = matrix_metadata(*m);
    auto encode = [&](uint8_t* buf, U n) {
      return xgn_data_write(m->data(), m->rows * m->cols, m->cols, SLICE(m->labels), SLICE(m->weights),
                            SLICE(m->initial), buf, n, reinterpret_cast<const uint8_t*>(info.data()),
                            info.size(), SLICE(m->group_ptr), SLICE(m->lower), SLICE(m->upper),
                            SLICE(m->feature_weights));
    };
    U size = encode(nullptr, 0);
    require(size, "Cannot encode DMatrix");
    vector<uint8_t> buf(size);
    require(encode(SLICE(buf)) == size);
    std::ofstream dst(path, std::ios::binary);
    dst.write(reinterpret_cast<const char*>(buf.data()), size);
    dst.close();
    require(bool(dst), "Failed writing DMatrix");
    return 0;
  });
}

namespace {
void dump(Booster const& b, string const& names, int stats, char const* fmt, U* n, char const*** out) {
  require(fmt && n && out, "Invalid model dump request");
  string name = fmt, options;
  if (name.rfind("dot:", 0) == 0) {
    options = name.substr(4);
    name = "dot";
  }
  uint32_t format = name == "text" ? 0 : name == "json" ? 1 : name == "dot" ? 2 : 3;
  require(format < 3 && (!b.linear.enabled || format < 2), "Unsupported dump format");
  auto labels = reinterpret_cast<const uint8_t*>(names.data());
  auto opts = reinterpret_cast<const uint8_t*>(options.data());
  strings.clear();
  U round = 0;
  U count = b.linear.enabled ? 1 : b.roots.size();
  for (U i = 0; i < count; ++i) {
    while (!b.linear.enabled && round + 1 < b.rounds() && b.boundary(round + 1) <= i) ++round;
    auto encode = [&](uint8_t* ptr, U size) {
      if (b.linear.enabled)
        return xgn_dump_linear(SLICE(b.linear.coef), b.base.size(), format, ptr, size);
      auto root = b.roots[internal_tree(b, i)];
      if (!b.vector_counts.empty() && b.vector_counts.at(round))
        return xgn_dump_vector(SLICE(b.nodes), root, labels, names.size(), stats, format,
                               SLICE(b.leaf_values), b.base.size(), ptr, size, SLICE(b.category_masks),
                               opts, options.size());
      return xgn_dump(SLICE(b.nodes), root, labels, names.size(), stats, format, ptr, size,
                      SLICE(b.category_masks), opts, options.size());
    };
    auto size = encode(nullptr, 0);
    require(size, "Cannot dump model");
    string tree(size, 0);
    require(encode(reinterpret_cast<uint8_t*>(tree.data()), size) == size);
    strings.push_back(std::move(tree));
  }
  string_output(n, out);
}
}  // namespace
int XGBoosterDumpModelEx(void* h, char const* fmap, int stats, char const* fmt, U* n,
                         char const*** out) {
  return guard([&]() -> int {
    require(fmap);
    auto b = lookup<Booster>(h);
    dump(*b, metadata(feature_map(*b, fmap)), stats, fmt, n, out);
    return 0;
  });
}
int XGBoosterDumpModelExWithFeatures(void* h, int count, char const** names, char const** types,
                                     int stats, char const* fmt, U* n, char const*** out) {
  return guard([&]() -> int {
    auto b = lookup<Booster>(h);
    require(count == 0 || (names && types && count > 0 && U(count) == b->cols),
            "Feature count mismatch");
    Features features;
    if (count == 0) features = feature_map(*b, "");
    for (int i = 0; i < count; ++i) {
      require(names[i] && types[i]);
      string type = types[i];
      require(type == "q" || type == "i" || type == "c" || type == "int" || type == "float",
              "Unknown feature type");
      features["feature_name"].emplace_back(names[i]);
      features["feature_type"].push_back(type);
    }
    dump(*b, metadata(features), stats, fmt, n, out);
    return 0;
  });
}
int XGBoosterDumpModelWithFeatures(void* h, int count, char const** names, char const** types,
                                   int stats, U* n, char const*** out) {
  return XGBoosterDumpModelExWithFeatures(h, count, names, types, stats, "text", n, out);
}
int XGBoosterDumpModel(void* h, char const* fmap, int stats, U* n, char const*** out) {
  return XGBoosterDumpModelEx(h, fmap, stats, "text", n, out);
}
int XGDMatrixSetUIntInfo(void* h, const char* field, const unsigned* values, U n) {
  return guard([&]() -> int {
    require(field && (!n || values));
    auto m = lookup<Matrix>(h);
    if (string(field) == "group" || string(field) == "qid") {
      vector<U> groups;
      if (n) groups.assign(values, values + n);
      if (!n && m->proxy)
        m->group_ptr.clear();
      else
        m->groups(field, groups);
      return 0;
    } else
      return XGDMatrixSetDenseInfo(h, field, values, n, 3);
  });
}
int XGDMatrixGetUIntInfo(void* h, const char* field, U* n, const unsigned** out) {
  return guard([&]() -> int {
    require(field && n && out && string(field) == "group_ptr");
    auto m = lookup<Matrix>(h);
    *out = m->group_ptr.data();
    *n = m->group_ptr.size();
    return 0;
  });
}
int XGBoosterSlice(void* h, int begin, int end, int step, void** out) {
  return guard([&]() -> int {
    auto src = lookup<Booster>(h);
    require(!src->linear.enabled, "Slicing is not supported for gblinear");
    require(begin >= 0 && end >= 0 && step >= 1, "Invalid slice. Bounds must be >= 0 and step >= 1");
    if (!end) end = src->rounds();
    if (U(end) > src->rounds() || U(begin) > src->rounds()) return -2;
    require(begin < end, "Empty slice");
    auto dst = std::make_shared<Booster>(*src);
    dst->invalidate();
    dst->vector_counts.clear();
    dst->boundaries.clear();
    dst->nodes.clear();
    dst->roots.clear();
    dst->tree_weights.clear();
    dst->leaf_values.clear();
    dst->node_weights.clear();
    dst->attrs.erase("best_score");
    dst->attrs.erase("best_iteration");
    for (U round = begin; round < U(end); round += step) {
      if (!src->vector_counts.empty()) dst->vector_counts.push_back(src->vector_counts[round]);
      if (!src->tree_weights.empty())
        dst->tree_weights.insert(dst->tree_weights.end(),
                                 src->tree_weights.begin() + src->boundary(round),
                                 src->tree_weights.begin() + src->boundary(round + 1));
      U start = src->boundary(round), stop = src->boundary(round + 1);
      U first = src->roots[start], limit = stop < src->roots.size() ? src->roots[stop] : src->nodes.size();
      U offset = dst->nodes.size(), root = dst->roots.size();
      dst->roots.insert(dst->roots.end(), src->roots.begin() + start, src->roots.begin() + stop);
      dst->nodes.insert(dst->nodes.end(), src->nodes.begin() + first, src->nodes.begin() + limit);
      require(xgn_relocate(dst->nodes.data() + offset, limit - first, dst->roots.data() + root,
                           stop - start, first, offset), "Invalid tree layout");
      if (!src->vector_counts.empty()) {
        auto width = src->base.size();
        dst->node_weights.insert(dst->node_weights.end(), src->node_weights.begin() + first * width,
                                 src->node_weights.begin() + limit * width);
        dst->leaf_values.insert(dst->leaf_values.end(), src->leaf_values.begin() + first * width,
                                src->leaf_values.begin() + limit * width);
      }
    }
    if (!dst->vector_counts.empty()) {
      dst->layout();
      if (std::all_of(dst->vector_counts.begin(), dst->vector_counts.end(),
                      [](U n) { return n == 0; })) {
        dst->vector_counts.clear();
        dst->boundaries.clear();
        dst->leaf_values.clear();
        dst->node_weights.clear();
      }
    }
    store(out, dst);
    return 0;
  });
}
#include "columnar.inc"

#include "custom.inc"
#include "config.inc"
#include "quantile.inc"

#include "collective.inc"
#include "legacy.inc"

#ifdef XGBLOOD_CUDA
#include "../cuda/api.inc"
#else
// CPU builds expose the CUDA entry points so dynamic clients can report a
// device error without interpreting a device pointer as host memory.
namespace {
int cuda_unavailable() {
  error = "XGBoost is not compiled with CUDA support.";
  return -1;
}
}  // namespace
int XGDMatrixCreateFromCudaColumnar(const char*, const char*, void**) { return cuda_unavailable(); }
int XGDMatrixCreateFromCudaArrayInterface(const char*, const char*, void**) {
  return cuda_unavailable();
}
int XGProxyDMatrixSetDataCudaArrayInterface(void*, const char*) { return cuda_unavailable(); }
int XGProxyDMatrixSetDataCudaColumnar(void*, const char*) { return cuda_unavailable(); }
int XGBoosterPredictFromCudaArray(void*, const char*, const char*, void*, U const**, U*,
                                  float const**) {
  return cuda_unavailable();
}
int XGBoosterPredictFromCudaColumnar(void*, const char*, const char*, void*, U const**, U*,
                                     float const**) {
  return cuda_unavailable();
}
#endif
