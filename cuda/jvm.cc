#include <jni.h>
#include <xgboost/c_api.h>
#include <xgboost/json.h>

#include <string>
#include <vector>

#include "jvm_utils.h"

extern "C" int xgblood_proxy_copy(void*, void*);

namespace xgboost::jni {
namespace {
struct Batches {
  JNIEnv* env;
  jobject iter;
  DMatrixHandle proxy{};
  std::vector<DMatrixHandle> cache;
  std::vector<unsigned> deferred;
  std::size_t index = 0;
  bool exhausted = false;

  ~Batches() {
    for (auto batch : cache) XGDMatrixFree(batch);
    if (proxy) XGDMatrixFree(proxy);
  }

  int Stage(jstring text) {
    if (!text || env->ExceptionCheck()) return -1;
    auto chars = env->GetStringUTFChars(text, nullptr);
    if (!chars) return -1;
    std::string json{chars};
    env->ReleaseStringUTFChars(text, chars);
    auto batch = Json::Load({json.data(), json.size()});
    auto columns = Json::Dump(batch["features"]);
    if (XGProxyDMatrixSetDataCudaColumnar(proxy, columns.c_str())) return -1;
    auto const& fields = get<Object const>(batch);
    for (std::string key : {"label", "weight", "baseMargin", "qid"}) {
      auto field = fields.find(key);
      if (field == fields.end()) continue;
      auto const& columns = get<Array const>(field->second);
      if (columns.size() != 1) return -1;
      auto desc = Json::Dump(field->second);
      const char* name = key == "baseMargin" ? "base_margin" : key.c_str();
      if (XGDMatrixSetInfoFromInterface(proxy, name, desc.c_str())) return -1;
      if (key == "qid") {
        // cuDF metadata can be prepared independently of row batches. A
        // partition that does not describe these rows cannot weight their
        // quantile cuts. Preserve it for the learner's shape validation.
        bst_ulong rows{}, count{}, weights{};
        unsigned const* ptr{};
        float const* data{};
        if (XGDMatrixNumRow(proxy, &rows) ||
            XGDMatrixGetUIntInfo(proxy, "group_ptr", &count, &ptr) || !count ||
            XGDMatrixGetFloatInfo(proxy, "weight", &weights, &data)) return -1;
        if (!deferred.empty() || ptr[count - 1] != rows ||
            (weights == rows && weights && weights + 1 != count)) {
          for (bst_ulong i = 1; i < count; ++i) deferred.push_back(ptr[i] - ptr[i - 1]);
          if (XGDMatrixSetUIntInfo(proxy, "group", nullptr, 0)) return -1;
        }
      }
    }
    DMatrixHandle saved{};
    if (XGProxyDMatrixCreate(&saved)) return -1;
    cache.push_back(saved);
    if (xgblood_proxy_copy(saved, proxy)) return -1;
    ++index;
    return 1;
  }

  int Pull() {
    if (index < cache.size()) return xgblood_proxy_copy(proxy, cache[index++]) ? -1 : 1;
    if (exhausted) return 0;
    auto cls = env->GetObjectClass(iter);
    auto has = env->GetMethodID(cls, "hasNext", "()Z");
    auto next = env->GetMethodID(cls, "next", "()Ljava/lang/Object;");
    if (!has || !next) return -1;
    if (!env->CallBooleanMethod(iter, has)) {
      exhausted = true;
      return env->ExceptionCheck() ? -1 : 0;
    }
    auto value = env->CallObjectMethod(iter, next);
    if (!value || env->ExceptionCheck()) return -1;
    auto type = env->GetObjectClass(value);
    auto encode = env->GetMethodID(type, "toJson", "()Ljava/lang/String;");
    auto close = env->GetMethodID(type, "close", "()V");
    if (!encode || !close) return -1;
    int rc = -1;
    {
      struct Batch {
        JNIEnv* env;
        jobject value;
        jmethodID close;
        ~Batch() {
          auto pending = env->ExceptionOccurred();
          if (pending) env->ExceptionClear();
          env->CallVoidMethod(value, close);
          if (pending) {
            if (env->ExceptionCheck()) env->ExceptionClear();
            env->Throw(pending);
          }
        }
      } batch{env, value, close};
      rc = Stage(static_cast<jstring>(env->CallObjectMethod(value, encode)));
    }
    return env->ExceptionCheck() ? -1 : rc;
  }
};
}  // namespace

int QdmFromCallback(JNIEnv* env, jobject iter, jlongArray ref, char const* config,
                    bool external, jlongArray out) {
  Batches batches{env, iter};
  JVM_CHECK_CALL(XGProxyDMatrixCreate(&batches.proxy));
  jlong handle{};
  if (ref) env->GetLongArrayRegion(ref, 0, 1, &handle);
  auto reset = [](void* ptr) { static_cast<Batches*>(ptr)->index = 0; };
  auto next = [](void* ptr) {
    auto& data = *static_cast<Batches*>(ptr);
    if (data.env->PushLocalFrame(16) < 0) return -1;
    struct Frame {
      JNIEnv* env;
      ~Frame() { env->PopLocalFrame(nullptr); }
    } frame{data.env};
    return data.Pull();
  };
  auto create = external ? XGExtMemQuantileDMatrixCreateFromCallback
                         : XGQuantileDMatrixCreateFromCallback;
  DMatrixHandle result{};
  JVM_CHECK_CALL(create(&batches, batches.proxy, reinterpret_cast<DMatrixHandle>(handle),
                        reset, next, config, &result));
  if (!batches.deferred.empty() &&
      XGDMatrixSetUIntInfo(result, "group", batches.deferred.data(), batches.deferred.size())) {
    XGDMatrixFree(result);
    return -1;
  }
  setHandle(env, out, result);
  return 0;
}
}  // namespace xgboost::jni
