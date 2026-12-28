XGB_DLL uint64_t XGBloodCUDAKernelCount(int kind) {
  return kind >= 0 && kind < 4 ? xgb_cuda::launches[kind].load() : 0;
}

int XGDMatrixCreateFromCudaColumnar(const char* data, const char* cfg, void** out) {
  xgb_cuda::Input input;
  return XGDMatrixCreateFromColumnar(data, cfg, out);
}
int XGDMatrixCreateFromCudaArrayInterface(const char* data, const char* cfg, void** out) {
  xgb_cuda::Input input;
  return XGDMatrixCreateFromDense(data, cfg, out);
}
int XGProxyDMatrixSetDataCudaArrayInterface(void* h, const char* data) {
  xgb_cuda::Input input;
  return XGProxyDMatrixSetDataDense(h, data);
}
int XGProxyDMatrixSetDataCudaColumnar(void* h, const char* data) {
  xgb_cuda::Input input;
  return XGProxyDMatrixSetDataColumnar(h, data);
}

namespace {
template <auto Fn>
int cuda_output(void* h, const char* data, const char* cfg, void* proxy, U const** dims, U* nd,
                float const** out) {
  return guard([&]() -> int {
    xgb_cuda::Input input;
    if constexpr (Fn == XGBoosterPredictFromDense) {
      auto b = lookup<Booster>(h);
      auto opts = parse(cfg);
      if (b->device.rfind("cuda:", 0) == 0 && !b->linear.enabled &&
          !b->softmax && std::isnan(config(opts.get())) &&
          json_object_get_int(get(opts.get(), "type")) <= 1) {
        input.columns = b->cols;
        input.requested = std::stoi(b->device.substr(5));
      }
    }
    int status = Fn(h, data, cfg, proxy, dims, nd, out);
    if (status != 0 || result.empty()) return status;
    if (input.prediction) {
      *out = reinterpret_cast<float const*>(input.prediction);
      return 0;
    }
    require(input.ordinal >= 0, "Missing input CUDA device");
    auto& d = xgb_cuda::device(input.ordinal);
    xgb_cuda::Context active(d.ctx);
    auto ptr = d.returned.upload(result.data(), mul(result.size(), sizeof(float)));
    *out = reinterpret_cast<float const*>(ptr);
    return 0;
  });
}
}  // namespace

int XGBoosterPredictFromCudaArray(void* h, const char* data, const char* cfg, void* proxy,
                                  U const** dims, U* nd, float const** out) {
  return cuda_output<XGBoosterPredictFromDense>(h, data, cfg, proxy, dims, nd, out);
}
int XGBoosterPredictFromCudaColumnar(void* h, const char* data, const char* cfg, void* proxy,
                                     U const** dims, U* nd, float const** out) {
  return cuda_output<XGBoosterPredictFromColumnar>(h, data, cfg, proxy, dims, nd, out);
}

XGB_DLL int xgblood_cuda_margins(void* booster, void* matrix, float const** data, bst_ulong* size) {
  return guard([&]() -> int {
    auto b = lookup<Booster>(booster);
    auto m = lookup<Matrix>(matrix);
    auto cached = b->margin_data == m->revision && b->margin_rounds == b->rounds() && !b->dart;
    *size = cached ? b->margins.size() : 0;
    *data = *size ? b->margins.data() : nullptr;
    return 0;
  });
}
