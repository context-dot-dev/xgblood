// CPU quantile matrices retain the original rows for the Blood trainer.
// Only exported CSR values are replaced by representatives of their bins.
namespace {
void matrix_cuts(Matrix const& source, U max_bin, vector<U>& offsets, F& cuts) {
  require(source.cols && source.cols <= UINT32_MAX && max_bin >= 2);
  if (source.quantile) {
    require(source.cut_bins == max_bin, "Inconsistent `max_bin` with reference DMatrix");
    offsets = source.cut_ptr;
    cuts = source.cuts;
    return;
  }
  require(source.group_ptr.empty() || source.group_ptr.back() == source.rows,
          "Invalid group structure");
  F by_row;
  if (!source.group_ptr.empty() && !source.weights.empty()) {
    require(source.weights.size() + 1 == source.group_ptr.size(),
            "Weight count must be equal to the number of query groups");
    by_row = expand_groups(source.group_ptr, source.weights, source.rows);
  }
  auto const& weights = source.group_ptr.empty() ? source.weights : by_row;
  vector<uint32_t> categories;
  category_sizes(source, source.data(), categories);
  U numeric = std::min(max_bin, std::max<U>(1, source.rows)) + 1;
  U capacity = categories.empty() ? mul(source.cols, numeric) : 0;
  for (U size : categories) {
    U count = size ? size : numeric;
    require(capacity <= UINT64_MAX - count);
    capacity += count;
  }
  offsets.resize(source.cols + 1);
  cuts.resize(capacity);
  U n = xgn_public_cuts(source.data(), mul(source.rows, source.cols), max_bin, SLICE(weights),
                        SLICE(categories), SLICE(offsets), SLICE(cuts));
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
  require(m->cut_bins >= 2 && m->cut_bins <= 65536, "max_bin must be between 2 and 65536");
  auto reference = ref ? lookup<Matrix>(ref) : nullptr;
  // Dask can assign the training and validation partitions to different ranks.
  // An empty worker has no local cuts to contribute to the shared matrix.
  bool distributed = XGCommunicatorGetWorldSize() > 1;
  if (distributed && reference && !reference->rows) reference.reset();
  if (reference && reference->cut_bins)
    require(m->cut_bins == reference->cut_bins, "Inconsistent `max_bin` with reference DMatrix");
  std::unique_ptr<FILE, decltype(&fclose)> cache(external ? tmpfile() : nullptr, fclose);
  require(!external || cache, "Cannot create quantile cache");
  vector<U> sizes;
  // External memory uses a disk-backed row cache and a single index replay.
  // In-memory quantile matrices replay both the row and column index passes.
  for (unsigned pass = 0; pass < (external ? 3u : 4u); ++pass) {
    reset(iter);
    U index = 0, start = 0;
    for (;;) {
      batch->clear_batch();
      int rc = next(iter);
      require(rc >= 0, "Iterator failed");
      if (!rc) break;
      if (pass == 0 && index == 0) {
        m->cols = batch->cols;
        m->features = batch->features;
        m->dictionaries = batch->dictionaries;
        m->feature_weights = batch->feature_weights;
      }
#ifdef XGBLOOD_CUDA
      // Empty array descriptors have no CUDA pointer from which to infer an ordinal.
      if (batch->rows) {
        if (pass == 0 && !m->rows) m->gpu = batch->gpu;
        require(m->gpu == batch->gpu, "Inconsistent device across input batches");
      }
#endif
      require((m->cols || (distributed && !batch->rows)) && batch->cols == m->cols,
              "Inconsistent number of features.");
      require(m->dictionaries == batch->dictionaries,
              "Inconsistent number of categories between batches");
      require(m->features == batch->features && m->feature_weights == batch->feature_weights,
              "Inconsistent feature metadata between batches");
      require(batch->values.size() == mul(batch->rows, m->cols), "Invalid batch shape");
      if (pass == 0) {
        require(batch->rows <= UINT64_MAX - m->rows);
        sizes.push_back(batch->rows);
        m->rows += batch->rows;
      } else {
        require(index < sizes.size() && sizes[index] == batch->rows, "Inconsistent iterator shape");
        clean(batch->values, missing);
        F scratch;
        auto data = reference && reference->dictionaries != batch->dictionaries
                        ? category_data(*batch, reference->dictionaries, scratch)
                        : batch->data();
        auto count = batch->values.size();
        if (pass == 1) {
          if (external && count) {
            require(fwrite(data, sizeof(float), count, cache.get()) == count,
                    "Quantile cache write failed");
          } else if (count) {
            m->values.insert(m->values.end(), data, data + count);
          }
          append_batch_metadata(*m, *batch, start);
        } else if (count) {
          require(
              std::equal(data, data + count, m->data() + start * m->cols,
                         [](float x, float y) { return x == y || (std::isnan(x) && std::isnan(y)); }),
              "Inconsistent data between iterator passes");
        }
      }
      ++index;
      start += batch->rows;
    }
    require(index && index == sizes.size(), "Must have at least 1 batch and a consistent iterator");
    if (pass == 0) {
      require(!reference || !m->cols || reference->cols == m->cols,
              "Inconsistent number of features.");
      if (!external) m->values.reserve(mul(m->rows, m->cols));
    }
    if (pass == 1) {
      if (external && m->rows) {
        require(fflush(cache.get()) == 0, "Quantile cache flush failed");
        auto bytes = mul(mul(m->rows, m->cols), sizeof(float));
        auto ptr = mmap(nullptr, bytes, PROT_READ, MAP_PRIVATE, fileno(cache.get()), 0);
        require(ptr != MAP_FAILED, "Cannot map quantile cache");
        m->mapped = static_cast<float const*>(ptr);
        cache.reset();
      }
      if (!m->weights.empty()) {
        auto const& groups = m->group_ptr;
        if (!groups.empty()) {
          require(m->weights.size() + 1 == groups.size(),
                  "Weight count must be equal to the number of query groups");
        } else {
          require(m->weights.size() == m->rows ||
                      (reference && m->weights.size() + 1 == reference->group_ptr.size()),
                  "Invalid sample weight length");
        }
      }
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
