// The 3.5 DMatrix format uses IDs 9..16 for alternating signed and unsigned integer widths.
static const char* const dictionary_types[] = {"|i1", "|u1", "<i2", "<u2", "<i4", "<u4", "<i8", "<u8"};

template <class T>
void encode_dictionaries(J root, T const& m) {
  if (m.dictionaries.empty()) return;
  auto enc = json_object_new_array();
  json_object_object_add(root, "enc", enc);
  for (U j = 0; j < m.cols; ++j) {
    auto entry = json_object_new_object();
    json_object_array_add(enc, entry);
    auto offsets = json_object_new_array();
    auto bytes = json_object_new_array();
    json_object_object_add(entry, "offsets", offsets);
    json_object_object_add(entry, "values", bytes);
    auto it = m.dictionaries.find(j);
    int kind = 0;
    if (it != m.dictionaries.end()) {
      auto const& d = it->second;
      if (!d.type.empty()) {
        for (int i = 0; i < 8; ++i) {
          if (d.type.substr(1) == dictionary_types[i] + 1) kind = i + 9;
        }
        require(kind, "Unsupported dictionary index type");
      }
      for (auto v : d.offsets) json_object_array_add(offsets, json_object_new_int(v));
      for (auto b : d.values) json_object_array_add(bytes, json_object_new_int(b));
    }
    json_object_object_add(entry, "kind", json_object_new_int(kind));
  }
}

template <class T>
void decode_dictionaries(J root, T& m) {
  auto enc = get(root, "enc");
  if (!enc) return;
  require(length(enc) == m.cols, "Invalid dictionary count");
  for (U j = 0; j < m.cols; ++j) {
    auto entry = at(enc, j);
    auto kind = number(get(entry, "kind"));
    auto offsets = get(entry, "offsets");
    auto bytes = get(entry, "values");
    if (!kind && !length(offsets)) continue;
    auto& d = m.dictionaries[j];
    if (kind) {
      require(kind >= 9 && kind <= 16, "Invalid dictionary index type");
      d.type = dictionary_types[kind - 9];
    }
    d.offsets.resize(length(offsets));
    for (U i = 0; i < d.offsets.size(); ++i) d.offsets[i] = number(at(offsets, i));
    d.values.resize(length(bytes));
    for (U i = 0; i < d.values.size(); ++i) d.values[i] = number(at(bytes, i));
  }
}

string matrix_metadata(Matrix const& m) {
  auto info = metadata(m.features);
  if (m.dictionaries.empty()) return info;
  auto root = parse(info.c_str());
  encode_dictionaries(root.get(), m);
  return str(root.get());
}

void decode_matrix_metadata(string const& info, Matrix& m) {
  decode_metadata(info, m.features);
  decode_dictionaries(parse(info.c_str()).get(), m);
}

template <class T>
void encode_category_metadata(J root, T const& booster) {
  encode_dictionaries(root, booster);
  if (booster.category_masks.empty()) return;
  auto masks = json_object_new_array();
  json_object_object_add(root, "category_masks", masks);
  for (auto word : booster.category_masks) json_object_array_add(masks, json_object_new_uint64(word));
}

template <class T>
void decode_category_metadata(J root, T& booster) {
  decode_dictionaries(root, booster);
  if (auto masks = get(root, "category_masks")) {
    booster.category_masks.resize(length(masks));
    for (U i = 0; i < booster.category_masks.size(); ++i)
      booster.category_masks[i] = json_object_get_uint64(at(masks, i));
  }
}
