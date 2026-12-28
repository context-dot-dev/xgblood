namespace {
void custom_boost(Booster& b, Matrix const& m, int iter, U width, float const* grad, F& hess) {
  require(iter >= 0, "Invalid iteration");
  require(m.rows && m.rows <= UINT32_MAX && m.cols && m.cols <= INT32_MAX &&
              (!b.cols || b.cols == m.cols), "Invalid training matrix");
  require(m.weights.empty() || m.weights.size() == m.rows, "Invalid sample weights");
  require(grad && hess.size() == mul(m.rows, width), "Missing gradient or hessian");
  require(m.initial.empty() || m.initial.size() == hess.size(), "Invalid base margin shape");
  auto p = b.p;
#ifdef XGBLOOD_CUDA
  require(p.max_bins || b.device.rfind("cuda:", 0) != 0, "Exact tree method requires CPU");
#endif
  require(!b.linear.enabled && !b.survival && b.rank < 0 && p.objective <= 2,
          "Unsupported custom objective configuration");
  require(!b.vector_leaf || p.max_bins == b.max_bin, "Only the hist tree method supports vector leaves");
  F next(width);
  xgblood_CustomLayout layout{};
  p.first_round = b.rounds();
  auto status = xgn_custom_layout(m.rows, m.labels.size(), SLICE(b.base), b.roots.empty(), b.vector_leaf,
                                  grad, hess.size(), SLICE(hess), SLICE(next), &p, &layout);
  require(status != -1,
          "The number of columns in gradient should be equal to the number of targets/classes in the "
          "model.");
  require(status != -2, "Vector leaves require multiple outputs");
  require(status != -3, "Invalid logistic base score");
  require(status != -4, "Tree layer exceeds the supported node limit");
  require(status != -5, "Expected finite gradients and Hessians");
  require(status == 1, "Invalid custom objective input");
  vector<Node> layer(layout.capacity);
  vector<uint32_t> starts(layout.trees);
  auto state = b.rng;
  F values, weights, scratch;
  auto x = b.roots.empty() ? m.data() : category_data(m, b.dictionaries, scratch);
  vector<uint32_t> categories, masks;
  prepare_categories(m, p, layout.splits, x, categories, masks);
  if (b.vector_leaf) {
    weights.resize(mul(layout.capacity, b.components(width)));
    values.resize(mul(layout.capacity, width));
  }
  U n = b.run<xgn_custom_round>(
      x, mul(m.rows, m.cols), grad, hess.size(), SLICE(hess), SLICE(next), SLICE(m.weights), &p,
      SLICE(state), SLICE(m.feature_weights), SLICE(b.directions), SLICE(b.interactions),
      SLICE(layer), SLICE(starts), SLICE(categories), SLICE(masks), SLICE(weights), SLICE(values),
      b.nodes.size());
  require(n && n <= layout.capacity, "Blood custom boosting failed");
  // Commit only after all groups succeed.
  b.invalidate();
  if (b.nodes.capacity() < b.nodes.size() + n)
    b.nodes.reserve(std::max<U>(b.nodes.size() * 2, b.nodes.size() + n));
  b.roots.reserve(b.roots.size() + layout.trees);
  append_categories(layer, n, masks, b.category_masks);
  if (b.roots.empty()) b.dictionaries = m.dictionaries;
  if (b.vector_leaf) b.append_weights(weights, n, width);
  if (b.vector_leaf)
    b.leaf_values.insert(b.leaf_values.end(), values.begin(), values.begin() + n * width);
  b.nodes.insert(b.nodes.end(), layer.begin(), layer.begin() + n);
  b.roots.insert(b.roots.end(), starts.begin(), starts.end());
  b.base.swap(next);
  b.add_round(b.vector_leaf);
  b.rng.swap(state);
  b.cols = m.cols;
  b.p.first_round = iter;
}
}  // namespace

int XGBoosterTrainOneIter(void* handle, void* dtrain, int iter, char const* grad, char const* hess) {
  return guard([&]() -> int {
    auto b = lookup<Booster>(handle);
    auto m = lookup<Matrix>(dtrain);
    Array g(grad), h(hess);
    require(g.rows == h.rows && g.cols == h.cols, "Mismatched shape between the gradient and hessian.");
    require(g.rows == m->rows, "Mismatched size between the gradient and training data.");
    for (auto desc : {grad, hess}) {
      auto obj = parse(desc);
      require(!get(obj.get(), "mask"), "Expected unmasked gradient arrays");
#ifndef XGBLOOD_CUDA
      J stream;
      require(!json_object_object_get_ex(obj.get(), "stream", &stream), "Expected CPU gradient arrays");
#endif
    }
    auto gradients = g.copy(), hessians = h.copy();
    m = training_matrix(dtrain, &gradients, &hessians);
    custom_boost(*b, *m, iter, g.cols, gradients.data(), hessians);
    return 0;
  });
}

int XGBoosterBoostOneIter(void* handle, void* dtrain, float* grad, float* hess, U len) {
  return guard([&]() -> int {
    auto b = lookup<Booster>(handle);
    auto m = lookup<Matrix>(dtrain);
    require(len == m->rows, "Mismatched size between the gradient and training data.");
    if (logger)
      logger(
          "WARNING: XGBoosterBoostOneIter is deprecated since 2.1.0, use XGBoosterTrainOneIter "
          "instead.");
    require(!len || (grad && hess), "Missing gradient or hessian");
    F h, g;
    if (len) h.assign(hess, hess + len);
    if (XGCommunicatorGetWorldSize() > 1) {
      if (len) g.assign(grad, grad + len);
      m = training_matrix(dtrain, &g, &h);
      grad = g.data();
    }
    custom_boost(*b, *m, 0, 1, grad, h);
    return 0;
  });
}
