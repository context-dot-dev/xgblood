// CPU quantile matrices retain the original rows for the Blood trainer.
// Only exported CSR values are replaced by representatives of their bins.
namespace {
void check_quantile_weights(Matrix const& m, U reference = 0) {
  auto status = xgn_quantile_weights(m.rows, m.weights.size(), SLICE(m.group_ptr), reference);
  require(status != -1, "Invalid group structure");
  require(status != -2, "Weight count must be equal to the number of query groups");
  require(status == 1, "Invalid sample weight length");
}

void matrix_cuts(Matrix const& source, U max_bin, vector<U>& offsets, F& cuts) {
  require(source.cols && source.cols <= UINT32_MAX && max_bin >= 2);
  if (source.quantile) {
    require(source.cut_bins == max_bin, "Inconsistent `max_bin` with reference DMatrix");
    offsets = source.cut_ptr;
    cuts = source.cuts;
    return;
  }
  check_quantile_weights(source);
  vector<uint32_t> categories;
  category_sizes(source, source.data(), categories);
  U capacity = xgn_quantile_capacity(source.rows, source.cols, max_bin, SLICE(categories));
  require(capacity, "Invalid quantile cut capacity");
  offsets.resize(source.cols + 1);
  cuts.resize(capacity);
  U n = xgn_quantile_cuts(source.data(), mul(source.rows, source.cols), max_bin,
                          SLICE(source.weights), SLICE(source.group_ptr), SLICE(categories),
                          SLICE(offsets), SLICE(cuts));
  require(n && n <= capacity, "Cannot generate quantile cuts");
  cuts.resize(n);
}

string cut_interface(const void* data, U size, const char* dtype) {
  return R"({"data":[)" + std::to_string(reinterpret_cast<uintptr_t>(data)) + R"(,true],"shape":[)" +
         std::to_string(size) + R"(],"typestr":")" + dtype + R"(","version":3})";
}
}  // namespace

int XGProxyDMatrixSetDataCSR(void* h, char const* ptr, char const* indices, char const* values,
                             U cols) {
  return guard([&]() -> int {
    auto p = lookup<Proxy>(h);
    sparse(*p, ptr, indices, values, cols, false, NAN);
    p->labels.clear();
    p->weights.clear();
    p->initial.clear();
    return 0;
  });
}

namespace {
void create_quantile_matrix(void* iter, void* proxy, void* ref, DataIterResetCallback* reset,
                            XGDMatrixCallbackNext* next, char const* cfg, void** out, bool external) {
  require(out && reset && next);
  auto options = parse(cfg);
  auto missing = config(options.get());
  auto batch = lookup<Proxy>(proxy);
  auto m = std::make_shared<Matrix>();
  auto max_bin = get(options.get(), "max_bin");
  m->cut_bins = max_bin ? number(max_bin) : 256;
  auto reference = ref ? lookup<Matrix>(ref) : nullptr;
  xgblood_QuantileReplay state{};
  auto plan = xgn_quantile_plan(&state, m->cut_bins, external, XGCommunicatorGetWorldSize() > 1,
                                ref != nullptr, reference ? reference->rows : 0,
                                reference ? reference->cols : 0, reference ? reference->cut_bins : 0);
  require(plan != -1, "Inconsistent `max_bin` with reference DMatrix");
  require(plan == 1, "max_bin must be between 2 and 65536");
  if (!state.use_ref) reference.reset();
  std::unique_ptr<FILE, decltype(&fclose)> cache(external ? tmpfile() : nullptr, fclose);
  require(!external || cache, "Cannot create quantile cache");
  vector<U> sizes;
  while (state.pass < state.passes) {
    reset(iter);
    for (;;) {
      batch->clear_batch();
      int rc = next(iter);
      require(rc >= 0, "Iterator failed");
      if (!rc) break;
      U start = state.cursor;
      int device = -1;
#ifdef XGBLOOD_CUDA
      device = batch->gpu;
#endif
      auto status = xgn_quantile_batch(&state, SLICE(sizes), batch->rows, batch->cols,
                                       device, missing, SLICE(batch->values));
      require(status != -1, "Inconsistent number of features.");
      require(status != -2, "Inconsistent device across input batches");
      require(status != -4, "Inconsistent iterator shape");
      require(status != -5, "Input data contains `inf` or a value too large");
      require(status == 1, "Invalid batch shape");
      if (state.pass == 0 && state.index == 1) {
        m->cols = state.cols;
        m->features = batch->features;
        m->dictionaries = batch->dictionaries;
        m->feature_weights = batch->feature_weights;
      }
      require(m->dictionaries == batch->dictionaries,
              "Inconsistent number of categories between batches");
      require(m->features == batch->features && m->feature_weights == batch->feature_weights,
              "Inconsistent feature metadata between batches");
      if (state.pass == 0) {
        sizes.push_back(batch->rows);
      } else {
        F scratch;
        auto data = reference && reference->dictionaries != batch->dictionaries
                        ? category_data(*batch, reference->dictionaries, scratch)
                        : batch->data();
        auto count = batch->values.size();
        if (state.pass == 1) {
          if (external && count) {
            require(fwrite(data, sizeof(float), count, cache.get()) == count,
                    "Quantile cache write failed");
          } else if (count) {
            m->values.insert(m->values.end(), data, data + count);
          }
          append_batch_metadata(*m, *batch, start);
        } else if (count) {
          require(xgn_quantile_match(m->data() + start * m->cols, count, data, count),
                  "Inconsistent data between iterator passes");
        }
      }
    }
    require(xgn_quantile_advance(&state, sizes.size()),
            "Must have at least 1 batch and a consistent iterator");
    if (state.pass == 1) {
      m->rows = state.rows;
#ifdef XGBLOOD_CUDA
      m->gpu = state.device;
#endif
      if (!external) m->values.reserve(mul(m->rows, m->cols));
    }
    if (state.pass == 2) {
      if (external && m->rows) {
        require(fflush(cache.get()) == 0, "Quantile cache flush failed");
        auto bytes = mul(mul(m->rows, m->cols), sizeof(float));
        auto ptr = mmap(nullptr, bytes, PROT_READ, MAP_PRIVATE, fileno(cache.get()), 0);
        require(ptr != MAP_FAILED, "Cannot map quantile cache");
        m->mapped = static_cast<float const*>(ptr);
        cache.reset();
      }
      if (reference || !m->cols)
        check_quantile_weights(*m, reference ? reference->group_ptr.size() : 0);
      if (reference || m->cols) {
        matrix_cuts(reference ? *reference : *m, m->cut_bins, m->cut_ptr, m->cuts);
      }
    }
  }
  reset(iter);
  if (reference) {
    if (!m->cols) {
      m->cols = reference->cols;
      m->features = reference->features;
    }
    m->dictionaries = reference->dictionaries;
  }
  m->quantile = true;
  store_matrix(out, m);
}
}  // namespace

int XGQuantileDMatrixCreateFromCallback(void* iter, void* proxy, void* ref,
                                        DataIterResetCallback* reset, XGDMatrixCallbackNext* next,
                                        char const* cfg, void** out) {
  return guard([&]() -> int {
    create_quantile_matrix(iter, proxy, ref, reset, next, cfg, out, false);
    return 0;
  });
}

int XGExtMemQuantileDMatrixCreateFromCallback(void* iter, void* proxy, void* ref,
                                              DataIterResetCallback* reset, XGDMatrixCallbackNext* next,
                                              char const* cfg, void** out) {
  return guard([&]() -> int {
    create_quantile_matrix(iter, proxy, ref, reset, next, cfg, out, true);
    return 0;
  });
}

int XGDMatrixGetQuantileCut(void* h, char const* cfg, char const** ptr, char const** values) {
  return guard([&]() -> int {
    require(ptr && values);
    if (!cfg || std::strcmp(cfg, "null") != 0) parse(cfg);
    auto m = lookup<Matrix>(h);
    require(m->cut_bins,
            "The quantile cut hasn't been generated yet. Quantile cut is generated during training.");
    thread_local vector<U> offsets;
    thread_local F cuts;
    thread_local string ptr_desc, data_desc;
    matrix_cuts(*m, m->cut_bins, offsets, cuts);
    ptr_desc = cut_interface(offsets.data(), offsets.size(), "<u8");
    data_desc = cut_interface(cuts.data(), cuts.size(), "<f4");
    *ptr = ptr_desc.c_str();
    *values = data_desc.c_str();
    return 0;
  });
}

#ifdef XGBLOOD_CUDA
// A Java iterator yields each cuDF batch once. Store only the staged host
// data for subsequent quantile passes, allowing the JVM to free the device batch.
XGB_DLL int xgblood_proxy_copy(void* dest, void* source) {
  return guard([&]() -> int {
    auto src = lookup<Proxy>(source);
    require(!src->mapped && src->proxy);
    *lookup<Proxy>(dest) = *src;
    return 0;
  });
}
#endif
