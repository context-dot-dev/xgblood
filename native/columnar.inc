namespace {
struct ColumnBuffer {
#ifdef XGBLOOD_CUDA
  xgb_cuda::Staged staged;
#endif
  const uint8_t* read([[maybe_unused]] J desc, U address, U size) {
    if (!size) return nullptr;
    require(address && address <= UINTPTR_MAX - size, "Invalid column pointer");
#ifdef XGBLOOD_CUDA
    address = staged.read(desc, address, size);
#endif
    return reinterpret_cast<uint8_t const*>(address);
  }
};

void read_column(J desc, xgblood_ColumnLayout const& col, U cols, U index, float missing, F& values) {
  ColumnBuffer data, valid;
  auto src = data.read(desc, col.address, col.bytes);
  auto mask = valid.read(desc ? get(desc, "mask") : nullptr, col.mask, col.mask_size);
  require(xgn_column(src, col.bytes, mask, col.mask_size, col.kind, col.width, col.stride, col.reverse,
                     index, cols, missing, SLICE(values)),
          "Unsupported column type or input data contains `inf` or a value too large");
}

using Dictionaries = std::map<U, Dictionary>;
struct Categories : Object {
  U cols;
  Dictionaries dictionaries;
  string interfaces;
};

Dictionary read_dictionary(J desc, xgblood_ColumnLayout const& keys,
                           xgblood_ColumnLayout const& chars) {
  Dictionary dict;
  ColumnBuffer index;
  auto src = index.read(chars.kind && desc ? get(desc, "offsets") : desc, keys.address, keys.bytes);
  if (chars.kind) {
    dict.offsets.resize(keys.rows);
  } else {
    dict.type = {char(keys.endian), char(keys.kind), char('0' + keys.width)};
    dict.values.resize(mul(keys.rows, keys.width));
  }
  require(xgn_column_index(&keys, src, keys.bytes, SLICE(dict.offsets), SLICE(dict.values)),
          "Invalid category index");
  if (chars.kind && dict.offsets.back()) {
    U size = dict.offsets.back();
    U capacity = chars.bytes;
#ifdef XGBLOOD_CUDA
    // cuDF can leave the character buffer length implicit in the terminal offset.
    if (xgb_cuda::input && !capacity) capacity = size;
#endif
    require(size <= capacity, "Invalid category offsets");
    ColumnBuffer bytes;
    auto ptr = bytes.read(desc ? get(desc, "values") : nullptr, chars.address, size);
    dict.values.assign(ptr, ptr + size);
  }
  return dict;
}

void columnar(Matrix& m, char const* data, float missing, Dictionaries const* ref = nullptr) {
  require(data && !m.mapped);
  U header[2] = {};
  vector<xgblood_ColumnLayout> plan(3 * 32);
  auto read_plan = [&] {
    return xgn_column_plan(reinterpret_cast<uint8_t const*>(data), std::strlen(data), header, 2, SLICE(plan));
  };
  int status = read_plan();
  if (status == 2) {
    plan.resize(mul(header[0], 3));
    status = read_plan();
  }
  require(status != -1, "Category index has floating point dtype");
  require(status == 1, "Invalid column array interface");
  U cols = header[0], rows = plan.front().rows;
  std::shared_ptr<Categories> handle;
  if (header[1]) {
    handle = lookup<Categories>(reinterpret_cast<void*>(header[1]));
    require(cols == handle->cols, "Invalid column count");
    ref = &handle->dictionaries;
  }
  J columns = nullptr;
#ifdef XGBLOOD_CUDA
  // The staging layer also needs each device buffer's CUDA stream descriptor.
  auto holder = std::shared_ptr<json_object>(json_tokener_parse(data), json_object_put);
  columns = holder.get();
  if (json_object_is_type(columns, json_type_object)) columns = get(columns, "columns");
  require(length(columns) == cols, "Invalid device columns");
#endif
  F values(mul(rows, cols));
  Dictionaries dictionaries;
  for (U j = 0; j < cols; ++j) {
    J col = columns ? at(columns, j) : nullptr;
    bool categorical = plan[3 * j + 1].kind != 0;
    require(!ref || categorical == bool(ref->count(j)),
            "The data type doesn't match the training data");
    read_column(col && categorical ? at(col, 1) : col, plan[3 * j], cols, j, missing, values);
    if (!categorical) continue;
    auto dict = read_dictionary(col ? at(col, 0) : nullptr, plan[3 * j + 1], plan[3 * j + 2]);
    auto const& target = ref ? ref->at(j) : dict;
    require(dict.type == target.type,
            "Category index type must match between the training and test set");
    U width = dict.type.empty() ? 0 : dict.type[2] - '0';
    bool valid = ref ? xgn_recode(SLICE(dict.values), SLICE(dict.offsets), SLICE(target.values),
                                  SLICE(target.offsets), width, j, cols, SLICE(values))
                     : xgn_column_codes(SLICE(dict.values), SLICE(dict.offsets), width, j, cols,
                                        SLICE(values));
    require(valid, "Found a category not in the training data or invalid category index");
    if (!ref) dictionaries.emplace(j, std::move(dict));
  }
  if (ref) dictionaries = *ref;
#ifdef XGBLOOD_CUDA
  m.gpu = xgb_cuda::input ? xgb_cuda::input->ordinal : -1;
#endif
  m.values = std::move(values);
  m.dictionaries = std::move(dictionaries);
  m.rows = rows;
  m.cols = cols;
  m.labels.clear();
  m.weights.clear();
  m.initial.clear();
  m.group_ptr.clear();
  m.feature_weights.clear();
  m.lower.clear();
  m.upper.clear();
  m.features.clear();
}

// The opaque category handle owns all buffers described by the exported interfaces.
template <class T>
void export_categories(void* h, void** out, char const** arrow) {
  require(out);
  auto src = lookup<T>(h);
  *out = nullptr;
  if (arrow) *arrow = nullptr;
  if (src->dictionaries.empty()) return;
  auto cats = std::make_shared<Categories>();
  cats->cols = src->cols;
  cats->dictionaries = src->dictionaries;
  if (arrow) {
    vector<xgblood_DictionaryView> views(cats->cols);
    for (auto const& [index, dict] : cats->dictionaries) {
      auto& view = views.at(index);
      view.offsets = reinterpret_cast<uintptr_t>(dict.offsets.data());
      view.count = dict.offsets.size();
      view.data = reinterpret_cast<uintptr_t>(dict.values.data());
      view.size = dict.values.size();
      require(dict.type.size() <= sizeof(view.dtype));
      std::copy(dict.type.begin(), dict.type.end(), view.dtype);
    }
    cats->interfaces = dictionary_json([&](uint8_t* output, U length) {
      return xgn_arrow_views(SLICE(views), output, length);
    });
  }
  store(out, cats);
  if (arrow) *arrow = cats->interfaces.c_str();
}
}  // namespace

int XGDMatrixCreateFromColumnar(char const* data, char const* cfg, void** out) {
  return guard([&]() -> int {
    auto m = std::make_shared<Matrix>();
    columnar(*m, data, config(parse(cfg).get()));
    store_matrix(out, m);
    return 0;
  });
}
int XGProxyDMatrixSetDataColumnar(void* h, char const* data) {
  return guard([&]() -> int {
    columnar(*lookup<Proxy>(h), data, NAN);
    return 0;
  });
}
int XGBoosterPredictFromColumnar(void* h, char const* data, char const* cfg, void* proxy,
                                 const U** dims, U* nd, const float** out) {
  return guard([&]() -> int {
    auto opts = parse(cfg);
    auto b = lookup<Booster>(h);
    Matrix m;
    columnar(m, data, config(opts.get()), &b->dictionaries);
    if (proxy) m.initial = lookup<Proxy>(proxy)->initial;
    output(h, m, opts.get(), dims, nd, out);
    return 0;
  });
}
int XGDMatrixGetCategories(void* h, char const*, void** out) {
  return guard([&]() -> int {
    export_categories<Matrix>(h, out, nullptr);
    return 0;
  });
}
int XGDMatrixGetCategoriesExportToArrow(void* h, char const*, void** out, char const** arrow) {
  return guard([&]() -> int {
    require(arrow);
    export_categories<Matrix>(h, out, arrow);
    return 0;
  });
}
int XGBoosterGetCategories(void* h, char const*, void** out) {
  return guard([&]() -> int {
    export_categories<Booster>(h, out, nullptr);
    return 0;
  });
}
int XGBoosterGetCategoriesExportToArrow(void* h, char const*, void** out, char const** arrow) {
  return guard([&]() -> int {
    require(arrow);
    export_categories<Booster>(h, out, arrow);
    return 0;
  });
}
int XGBCategoriesFree(void* h) {
  return guard([&]() -> int {
    if (h) release<Categories>(h);
    return 0;
  });
}
