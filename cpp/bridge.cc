#include "bridge.h"
#ifdef XGBOOST_USE_CUDA
#include "src/data/proxy_dmatrix.h"
#endif

#include <xgboost/global_config.h>
#include <xgboost/json.h>

#include <filesystem>
#include <fstream>

#include "src/c_api/c_api_error.h"
#include "src/common/api_entry.h"

extern "C" decltype(XGBSetGlobalConfig) __real_XGBSetGlobalConfig;

namespace xgboost::blood {
template <typename Fn>
int Guard(Fn fn) {
  try {
    return fn();
  } catch (std::exception const& e) {
    XGBAPISetLastError(e.what());
    return -1;
  }
}

extern "C" int __wrap_XGDMatrixFree(DMatrixHandle handle) {
  if (!handle) return __real_XGDMatrixFree(handle);
  delete static_cast<Mat*>(handle);
  return 0;
}

extern "C" int __wrap_XGBoosterFree(BoosterHandle handle) {
  if (!handle) return __real_XGBoosterFree(handle);
  delete static_cast<Learner*>(handle);
  return 0;
}

extern "C" int __wrap_XGBSetGlobalConfig(char const* json) {
  return Guard([&] {
    auto rc = __real_XGBSetGlobalConfig(json);
    if (rc != 0) return rc;
    char const* config;
    Check(XGBGetGlobalConfig(&config));
    auto state = Json::Load(StringView{config});
    auto* tls = GlobalConfigThreadLocalStore::Get();
    tls->verbosity = get<Integer>(state["verbosity"]);
    tls->nthread = get<Integer>(state["nthread"]);
    tls->use_rmm = get<Boolean>(state["use_rmm"]);
    tls->use_cuda_async_pool = get<Boolean>(state["use_cuda_async_pool"]);
    return 0;
  });
}

// XGBoost's C++ JSON wire format uses lexicographic object keys and its own
// floating-point writer. Use that codec on Blood's model for C++ consumers.
extern "C" int __wrap_XGBoosterSaveModelToBuffer(BoosterHandle handle, char const* config,
                                                 bst_ulong* len, char const** out) {
  return Guard([&] {
    auto rc = __real_XGBoosterSaveModelToBuffer(Booster(handle), config, len, out);
    if (rc != 0) return rc;
    auto cfg = Json::Load(StringView{config});
    if (get<String>(cfg["format"]) == "json") {
      auto& buffer = static_cast<Learner*>(handle)->GetThreadLocal().ret_char_vec;
      auto doc = Json::Load({*out, *len});
      buffer.clear();
      Json::Dump(doc, &buffer);
      *out = buffer.data();
      *len = buffer.size();
    }
    return 0;
  });
}

extern "C" int __wrap_XGBoosterSaveModel(BoosterHandle handle, char const* filename) {
  return Guard([&] {
    if (!filename || std::filesystem::path(filename).extension() != ".json") {
      return __real_XGBoosterSaveModel(Booster(handle), filename);
    }
    bst_ulong n;
    char const* data;
    Check(__wrap_XGBoosterSaveModelToBuffer(handle, R"({"format":"json"})", &n, &data));
    std::ofstream stream;
    stream.exceptions(std::ios::badbit | std::ios::failbit);
    stream.open(filename, std::ios::binary);
    stream.write(data, n);
    stream.close();
    return 0;
  });
}

#include "forward.inc"
}  // namespace xgboost::blood
