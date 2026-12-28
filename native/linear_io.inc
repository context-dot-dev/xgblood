string save_linear(Booster const& b, bool binary) {
  require(b.linear.initialized && !b.dart && !b.vector_leaf && b.roots.empty() && b.nodes.empty() &&
              b.category_masks.empty() && b.dictionaries.empty(),
          "Invalid or uninitialized linear model");
  auto info = booster_metadata(b);
  auto encode = [&](uint8_t* dst, U len) {
    return xgn_linear_write(SLICE(b.linear.coef), SLICE(b.base), b.cols, b.linear.rounds, wire_id(b),
                            b.automatic, binary, reinterpret_cast<uint8_t const*>(info.data()),
                            info.size(), dst, len);
  };
  U size = encode(nullptr, 0);
  require(size, "Invalid or unsupported linear model");
  string model(size, 0);
  require(encode(reinterpret_cast<uint8_t*>(model.data()), size) == size,
          "Linear model encoding failed");
  return model;
}

void load_linear(Booster& b, void const* buf, U len) {
  auto bytes = static_cast<uint8_t const*>(buf);
  U meta[7] = {};
  require(xgn_linear_read(bytes, len, meta, 7, EMPTY, EMPTY, EMPTY), "Invalid or unsupported model");
  Booster next;
  next.cols = meta[0];
  next.base.resize(meta[2]);
  next.linear.coef.resize(meta[3]);
  next.linear.rounds = meta[4];
  next.linear.enabled = next.linear.initialized = true;
  next.automatic = meta[6];
  string info(meta[5], 0);
  require(xgn_linear_read(bytes, len, meta, 7, SLICE(next.linear.coef), SLICE(next.base),
                          reinterpret_cast<uint8_t*>(info.data()), info.size()),
          "Linear model decoding failed");
  set_wire_metadata(next, meta[1], info);
  b = std::move(next);
}
