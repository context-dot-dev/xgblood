// R represents a non-local jump with a private exception in xgboost_R.cc.
// Capture it on the R side and rethrow only once the C ABI has returned.
#include <xgboost/c_api.h>
#include <R_ext/Print.h>
#include <R_ext/Rdynload.h>
#include <R_ext/Visibility.h>

#include <cstring>
#include <exception>

namespace {
struct Iterator {
  DataIterHandle data;
  DataIterResetCallback* reset;
  XGDMatrixCallbackNext* next;
  std::exception_ptr failure;

  static void Reset(DataIterHandle data) noexcept {
    auto& it = *static_cast<Iterator*>(data);
    if (it.failure) return;
    try {
      it.reset(it.data);
    } catch (...) {
      it.failure = std::current_exception();
    }
  }

  static int Next(DataIterHandle data) noexcept {
    auto& it = *static_cast<Iterator*>(data);
    if (it.failure) return -1;
    try {
      return it.next(it.data);
    } catch (...) {
      it.failure = std::current_exception();
      return -1;
    }
  }

  int finish(int code, DMatrixHandle* out) {
    if (failure) {
      if (!code) XGDMatrixFree(*out);
      std::rethrow_exception(failure);
    }
    return code;
  }
};

void Log(char const* line) {
  if (std::strncmp(line, "WARNING:", 8) == 0)
    REprintf("%s\n", line);
  else
    Rprintf("%s\n", line);
}
}  // namespace

extern "C" {
void XGBInitR(DllInfo* info);
void attribute_visible R_init_xgboost(DllInfo* info) {
  XGBRegisterLogCallback(Log);
  XGBInitR(info);
}

void attribute_visible R_unload_xgboost(DllInfo*) {
  XGBRegisterLogCallback(nullptr);
}

int __real_XGDMatrixCreateFromCallback(DataIterHandle, DMatrixHandle, DataIterResetCallback*,
                                       XGDMatrixCallbackNext*, char const*, DMatrixHandle*);
int __wrap_XGDMatrixCreateFromCallback(DataIterHandle data, DMatrixHandle proxy,
                                       DataIterResetCallback* reset, XGDMatrixCallbackNext* next,
                                       char const* cfg, DMatrixHandle* out) {
  Iterator it{data, reset, next, nullptr};
  return it.finish(__real_XGDMatrixCreateFromCallback(&it, proxy, it.Reset, it.Next, cfg, out), out);
}

int __real_XGQuantileDMatrixCreateFromCallback(DataIterHandle, DMatrixHandle, DataIterHandle,
                                               DataIterResetCallback*, XGDMatrixCallbackNext*,
                                               char const*, DMatrixHandle*);
int __wrap_XGQuantileDMatrixCreateFromCallback(DataIterHandle data, DMatrixHandle proxy,
                                               DataIterHandle ref, DataIterResetCallback* reset,
                                               XGDMatrixCallbackNext* next, char const* cfg,
                                               DMatrixHandle* out) {
  Iterator it{data, reset, next, nullptr};
  return it.finish(
      __real_XGQuantileDMatrixCreateFromCallback(&it, proxy, ref, it.Reset, it.Next, cfg, out), out);
}
}
