// JVM iterators lend their CSR buffers only for the duration of the setter.
namespace {
struct LegacyBatch {
  Matrix data;
  float missing;
  bool set = false, failed = false;

  static int accept(void* handle, XGBoostBatchCSR in) {
    auto& batch = *static_cast<LegacyBatch*>(handle);
    try {
      require(!batch.set && !batch.failed, "Multiple batches per iterator step");
      auto& m = batch.data;
      m.rows = in.size;
      m.cols = in.columns;
      require(in.offset && m.rows < PTRDIFF_MAX / sizeof(*in.offset) && in.offset[0] >= 0,
              "Invalid CSR offsets");
      vector<U> offsets(m.rows + 1);
      for (U r = 0; r < m.rows; ++r) {
        require(in.offset[r + 1] >= in.offset[r], "Invalid CSR offsets");
        offsets[r + 1] = in.offset[r + 1] - in.offset[0];
      }
      const auto n = offsets.back();
      require(!n || (in.index && U(in.offset[m.rows]) <= PTRDIFF_MAX / sizeof(int)),
              "Invalid CSR indices");
      vector<U> indices;
      F values;
      if (n) {
        auto start = in.offset[0];
        indices.assign(in.index + start, in.index + start + n);
        if (in.value)
          values.assign(in.value + start, in.value + start + n);
        else
          values.assign(n, 1.0f);
      }
      clean(values, batch.missing);
      m.values.assign(mul(m.rows, m.cols), NAN);
      require(xgn_sparse(SLICE(offsets), SLICE(indices), SLICE(values), m.cols, 0, batch.missing,
                         SLICE(m.values)),
              "Invalid CSR batch");
      if (in.label) m.labels.assign(in.label, in.label + m.rows);
      if (in.weight) m.weights.assign(in.weight, in.weight + m.rows);
      batch.set = true;
      return 0;
    } catch (std::exception const& e) {
      error = e.what();
    } catch (...) {
      error = "Failed to read iterator batch";
    }
    batch.failed = true;
    return -1;
  }
};
}  // namespace

int XGDMatrixCreateFromDataIter(DataIterHandle iter, XGBCallbackDataIterNext* next, const char* cache,
                                float missing, DMatrixHandle* out) {
  return guard([&]() -> int {
    require(out && next);
    auto m = std::make_shared<Matrix>();
    std::unique_ptr<FILE, decltype(&fclose)> file(nullptr, fclose);
    if (cache && *cache) {
      file.reset(tmpfile());
      require(bool(file), "Cannot open batch cache");
    }
    bool seen = false;
    for (;;) {
      LegacyBatch batch;
      batch.missing = missing;
      int rc = next(iter, LegacyBatch::accept, &batch);
      if (batch.failed) return -1;
      require(rc >= 0 && (rc != 0) == batch.set, "Iterator failed to provide a batch");
      if (!rc) break;
      auto& src = batch.data;
      if (!seen) m->cols = src.cols;
      seen = true;
      require(m->cols == src.cols && src.rows <= UINT64_MAX - m->rows,
              "Invalid batch shape or inconsistent column count");
      append_batch_metadata(*m, src, m->rows);
      if (file) {
        if (!src.values.empty())
          require(fwrite(src.data(), sizeof(float), src.values.size(), file.get()) == src.values.size(),
                  "Batch cache write failed");
      } else {
        m->values.insert(m->values.end(), src.values.begin(), src.values.end());
      }
      m->rows += src.rows;
    }
    if (file && m->rows && m->cols) {
      require(fflush(file.get()) == 0, "Batch cache flush failed");
      auto size = mul(mul(m->rows, m->cols), sizeof(float));
      auto ptr = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fileno(file.get()), 0);
      require(ptr != MAP_FAILED, "Cannot map batch cache");
      m->mapped = static_cast<float const*>(ptr);
    }
    store_matrix(out, m);
    return 0;
  });
}

int XGDMatrixDataSplitMode(DMatrixHandle handle, bst_ulong* out) {
  return guard([&]() -> int {
    require(out);
    lookup<Matrix>(handle);
    *out = 0;
    return 0;
  });
}
