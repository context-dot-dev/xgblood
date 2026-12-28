namespace {
U column_rows(J col) {
  require(json_object_is_type(col, json_type_object), "Expected a column array interface");
  auto dims = get(col, "shape");
  require(length(dims) == 1 || (length(dims) == 2 && number(at(dims, 1)) == 1),
          "Expected a one-dimensional column");
  return number(at(dims, 0));
}

void read_column(J col, U rows, U cols, U index, float missing, F& values) {
  require(column_rows(col) == rows, "Inconsistent column lengths");
  auto type = str(get(col, "typestr"));
  require(type.size() == 3 && (type[0] == '<' || type[0] == '|' || type[0] == '=') && type[2] >= '1' &&
              type[2] <= '8',
          "Unsupported column dtype");
  U width = type[2] - '0';
  auto steps = get(col, "strides");
  int64_t step = width;
  if (steps) {
    require(
        length(steps) == length(get(col, "shape")) && json_object_is_type(at(steps, 0), json_type_int),
        "Invalid column strides");
    step = json_object_get_int64(at(steps, 0));
  }
  U stride = step < 0 ? 0 - static_cast<U>(step) : static_cast<U>(step);
  U span = rows ? mul(rows - 1, stride) : 0;
  auto first = number(at(get(col, "data"), 0));
  require(!rows || (first && (step >= 0 || first > span)), "Invalid column pointer");
  auto base = step < 0 ? first - span : first;
  require(span <= UINTPTR_MAX - width && base <= UINTPTR_MAX - width - span, "Column address overflow");

#ifdef XGBLOOD_CUDA
  xgb_cuda::Staged staged, bitmap;
  base = staged.read(col, base, rows ? span + width : 0);
#endif
  const uint8_t* valid = nullptr;
  U bytes = 0;
  if (auto mask = get(col, "mask")) {
    auto kind = str(get(mask, "typestr"));
    require(column_rows(mask) == rows && (kind == "<t1" || kind == "|t1") && !get(mask, "strides"),
            "Expected a contiguous Arrow validity bitmap");
    bytes = rows / 8 + (rows % 8 != 0);
    auto address = number(at(get(mask, "data"), 0));
    require(!bytes || (address && address <= UINTPTR_MAX - bytes), "Invalid validity bitmap");
#ifdef XGBLOOD_CUDA
    address = bitmap.read(mask, address, bytes);
#endif
    valid = reinterpret_cast<const uint8_t*>(address);
  }
  auto data = reinterpret_cast<const uint8_t*>(base);
  require(xgn_column(data, rows ? span + width : 0, valid, bytes, type[1], width, stride, step < 0,
                     index, cols, missing, SLICE(values)),
          "Unsupported column type or input data contains `inf` or a value too large");
}

using Dictionaries = std::map<U, Dictionary>;
struct Categories : Object {
  U cols;
  Dictionaries dictionaries;
  string interfaces;
};

Dictionary read_dictionary(J desc) {
  Dictionary dict;
  require(json_object_is_type(desc, json_type_object), "Invalid category index");
  if (auto offsets = get(desc, "offsets")) {
    Array lengths(str(offsets).c_str()), bytes(str(get(desc, "values")).c_str());
    require(lengths.type == "i4" && lengths.cols == 1 && lengths.rows > 0 && bytes.type == "u1" &&
                bytes.cols == 1 && bytes.step == 1,
            "Invalid string dictionary");
    dict.offsets = lengths.copy<int32_t>();
    auto end = dict.offsets.back();
#ifdef XGBLOOD_CUDA
    // cuDF exposes the character buffer with size zero. Its terminal offset
    // supplies the byte count, unlike ordinary Arrow host descriptors.
    if (xgb_cuda::input && end > 0 && bytes.rows == 0) {
      require(bytes.address != 0, "Invalid category string buffer");
      bytes.address = bytes.staging.read(get(desc, "values"), bytes.address, end);
      bytes.rows = end;
    }
#endif
    require(end >= 0 && static_cast<U>(end) <= bytes.rows, "Invalid category offsets");
    dict.values.resize(end);
    if (end) std::memcpy(dict.values.data(), reinterpret_cast<void const*>(bytes.address), end);
  } else {
    Array keys(str(desc).c_str());
    require(keys.type[0] == 'i' || keys.type[0] == 'u', "Category index has floating point dtype");
    require(keys.cols == 1 && !get(desc, "mask"), "Invalid category index");
    dict.type = str(get(desc, "typestr"));
    U width = keys.type[1] - '0';
    dict.values.resize(mul(keys.rows, width));
    for (U i = 0; i < keys.rows; ++i) {
      auto src = reinterpret_cast<void const*>(keys.address + i * keys.step);
      std::memcpy(dict.values.data() + i * width, src, width);
    }
  }
  return dict;
}

J column_data(J col) {
  if (!json_object_is_type(col, json_type_array)) return col;
  require(length(col) == 2, "Expected category names and codes");
  return at(col, 1);
}

void columnar(Matrix& m, char const* data, float missing, Dictionaries const* ref = nullptr) {
  require(data && !m.mapped);
  auto holder = std::shared_ptr<json_object>(json_tokener_parse(data), json_object_put);
  std::shared_ptr<Categories> handle;
  J columns = holder.get();
  if (json_object_is_type(columns, json_type_object)) {
    if (auto ptr = get(columns, "ref_categories")) {
      handle = lookup<Categories>(reinterpret_cast<void*>(number(ptr)));
      ref = &handle->dictionaries;
    }
    columns = get(columns, "columns");
  }
  U cols = length(columns);
  require(cols && (!handle || cols == handle->cols), "Invalid column count");
  U rows = column_rows(column_data(at(columns, 0)));
  F values(mul(rows, cols));
  Dictionaries dictionaries;
  for (U j = 0; j < cols; ++j) {
    J col = at(columns, j);
    bool categorical = json_object_is_type(col, json_type_array);
    require(!ref || categorical == bool(ref->count(j)),
            "The data type doesn't match the training data");
    read_column(column_data(col), rows, cols, j, missing, values);
    if (!categorical) continue;
    auto dict = read_dictionary(at(col, 0));
    auto const& target = ref ? ref->at(j) : dict;
    require(dict.type == target.type,
            "Category index type must match between the training and test set");
    U width = dict.type.empty() ? 0 : dict.type[2] - '0';
    require(xgn_recode(SLICE(dict.values), SLICE(dict.offsets), SLICE(target.values),
                       SLICE(target.offsets), width, j, cols, SLICE(values)),
            "Found a category not in the training data or invalid category index");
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

string array_view(void const* ptr, U count, string const& dtype) {
  return "{\"data\":[" + std::to_string(reinterpret_cast<uintptr_t>(ptr)) + ",true],\"shape\":[" +
         std::to_string(count) + "],\"typestr\":\"" + dtype + "\",\"version\":3}";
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
    auto& json = cats->interfaces;
    json = "[";
    for (U i = 0; i < cats->cols; ++i) {
      if (i) json += ",";
      auto it = cats->dictionaries.find(i);
      if (it == cats->dictionaries.end()) {
        json += "null";
        continue;
      }
      auto const& d = it->second;
      if (d.type.empty()) {
        json += "{\"offsets\":" + array_view(SLICE(d.offsets), "<i4") +
                ",\"values\":" + array_view(SLICE(d.values), "|u1") + "}";
      } else {
        json += array_view(d.values.data(), d.values.size() / (d.type[2] - '0'), d.type);
      }
    }
    json += "]";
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
