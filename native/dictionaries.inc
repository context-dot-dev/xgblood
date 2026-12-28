template <class Writer>
string dictionary_json(Writer write) {
  string text(256, '\0');
  auto render = [&] { return write(reinterpret_cast<uint8_t*>(text.data()), text.size()); };
  U size = render();
  require(size, "Invalid category metadata");
  bool retry = size > text.size();
  text.resize(size);
  if (retry) require(render() == size, "Inconsistent category metadata");
  return text;
}

template <class T>
void encode_dictionaries(J root, T const& m) {
  if (m.dictionaries.empty()) return;
  auto enc = json_object_new_array();
  json_object_object_add(root, "enc", enc);
  Dictionary empty;
  for (U j = 0; j < m.cols; ++j) {
    auto it = m.dictionaries.find(j);
    auto const& d = it == m.dictionaries.end() ? empty : it->second;
    auto entry = dictionary_json([&](uint8_t* output, U length) {
      return xgn_dictionary_write(reinterpret_cast<const uint8_t*>(d.type.data()), d.type.size(),
                                  SLICE(d.offsets), SLICE(d.values), output, length);
    });
    json_object_array_add(enc, json_object_get(parse(entry.c_str()).get()));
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
    auto count = length(get(entry, "offsets")), size = length(get(entry, "values"));
    if (!kind && !count && !size) continue;
    auto& d = m.dictionaries[j];
    d.type.resize(kind ? 3 : 0);
    d.offsets.resize(count);
    d.values.resize(size);
    auto raw = str(entry);
    require(xgn_dictionary_read(reinterpret_cast<uint8_t const*>(raw.data()), raw.size(),
                                reinterpret_cast<uint8_t*>(d.type.data()), d.type.size(),
                                SLICE(d.offsets), SLICE(d.values)), "Invalid category metadata");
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
  auto text = dictionary_json([&](uint8_t* output, U length) {
    return xgn_column_mask_write(SLICE(booster.category_masks), output, length);
  });
  auto masks = json_tokener_parse(text.c_str());
  require(masks, "Invalid category masks");
  json_object_object_add(root, "category_masks", masks);
}

template <class T>
void decode_category_metadata(J root, T& booster) {
  decode_dictionaries(root, booster);
  if (auto masks = get(root, "category_masks")) {
    booster.category_masks.resize(length(masks));
    auto raw = str(masks);
    require(xgn_column_mask_read(reinterpret_cast<uint8_t const*>(raw.data()), raw.size(),
                                 SLICE(booster.category_masks)), "Invalid category masks");
  }
}
