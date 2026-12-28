namespace {
F custom_base(Booster const& b, Matrix const& m, U width) {
  require(
      m.rows && m.rows <= UINT32_MAX && m.cols && m.cols <= INT32_MAX && (!b.cols || b.cols == m.cols),
      "Invalid training matrix");
  auto const& p = b.p;
#ifdef XGBLOOD_CUDA
  require(p.max_bins || b.device.rfind("cuda:", 0) != 0, "Exact tree method requires CPU");
#endif
  require(!b.linear.enabled && !b.survival && b.rank < 0 && p.objective <= 2,
          "Unsupported custom objective configuration");
  auto next = b.base;
  if (b.roots.empty() && p.objective != 2 && next.size() == 1 && m.labels.size() > m.rows)
    next.resize(m.labels.size() / m.rows, next.front());
  require(width == next.size() && width && (p.objective != 2 || width > 1),
          "The number of columns in gradient should be equal to the number of targets/classes in the "
          "model.");
  require(!b.vector_leaf || width > 1, "Vector leaves require multiple outputs");
  require(!b.vector_leaf || b.p.max_bins == b.max_bin, "Only the hist tree method supports vector leaves");
  require(m.initial.empty() || m.initial.size() == mul(m.rows, width), "Invalid base margin shape");
  // Use the configured intercept instead of estimating it from the labels.
  if (b.roots.empty() && p.objective == 1) {
    require(next.front() > 0 && next.front() < 1, "Invalid logistic base score");
    xgb_logit(SLICE(next));
  }
  return next;
}

void custom_boost(Booster& b, Matrix const& m, int iter, F next, float const* grad, float const* hess) {
  b.invalidate();
  require(iter >= 0, "Invalid iteration");
  require(m.weights.empty() || m.weights.size() == m.rows, "Invalid sample weights");
  require(grad && hess, "Missing gradient or hessian");
  U width = next.size(), count = mul(m.rows, width);
  F clipped;
  for (U i = 0; i < count; i++) {
    require(std::isfinite(grad[i]) && std::isfinite(hess[i]), "Expected finite gradients and Hessians");
    if (hess[i] < 0) {
      if (clipped.empty()) clipped.assign(hess, hess + count);
      clipped[i] = 0;
    }
  }
  if (!clipped.empty()) hess = clipped.data();

  auto p = b.p;
  U leaves = std::min(m.rows, U(1) << std::min<uint32_t>(p.depth, 63));
  if (p.max_leaves) leaves = std::min(leaves, U(p.max_leaves));
  U groups = mul(b.vector_leaf ? 1 : width, p.parallel);
  p.eta /= p.parallel;
  auto capacity = mul(2 * leaves - 1, groups);
  require(capacity <= INT32_MAX, "Tree layer exceeds the supported node limit");
  vector<Node> layer(capacity);
  vector<uint32_t> starts(groups);
  p.first_round = b.rounds();
  auto state = b.rng;
  F values, weights, scratch;
  auto x = b.roots.empty() ? m.data() : category_data(m, b.dictionaries, scratch);
  vector<uint32_t> categories, masks;
  prepare_categories(m, p, mul(leaves - 1, groups), x, categories, masks);
  U n = 0;
  // The supplied derivatives already include weights and initial margins.
  // The kernels still use observation weights for quantile cuts.
  if (b.vector_leaf) {
    weights.resize(mul(capacity, b.components(width)));
    values.resize(mul(capacity, width));
    U cap = capacity / p.parallel, c = b.components(width);
    for (U t = 0; t < p.parallel; t++) {
      auto used = b.run<xgb_vector_step>(
          x, mul(m.rows, m.cols), SLICE(m.labels), SLICE(m.weights), EMPTY, SLICE(next), &p, 0,
          layer.data() + n, cap, weights.data() + n * c, cap * c, values.data() + n * width,
          cap * width, EMPTY, grad, count, hess, count, SLICE(state), SLICE(m.feature_weights), t,
          SLICE(b.directions), SLICE(b.interactions), SLICE(categories), SLICE(masks));
      require(used && used <= cap && xgn_append(layer.data() + n, used, starts.data() + t, 1, n),
              "Blood vector boosting failed");
      n += used;
    }
  } else {
    n = b.run<xgn_custom>(x, mul(m.rows, m.cols), grad, count, hess, count, width, SLICE(m.weights), &p,
                   SLICE(state), SLICE(m.feature_weights), SLICE(b.directions), SLICE(b.interactions),
                   SLICE(layer), SLICE(starts), SLICE(categories), SLICE(masks));
    require(n && n <= capacity, "Blood custom boosting failed");
  }
  if (!b.vector_leaf && p.parallel > 1 && width > 1)
    require(xgn_interleave(layer.data(), n, SLICE(starts), width, p.parallel));
  // Append only after all groups succeed so a rejected call leaves the previous model usable.
  require(xgn_append(layer.data(), n, SLICE(starts), b.nodes.size()), "Node offset overflow");
  if (b.nodes.capacity() < b.nodes.size() + n)
    b.nodes.reserve(std::max<U>(b.nodes.size() * 2, b.nodes.size() + n));
  b.roots.reserve(b.roots.size() + groups);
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
    auto next = custom_base(*b, *m, g.cols);
    custom_boost(*b, *m, iter, std::move(next), gradients.data(), hessians.data());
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
    F g, h;
    if (XGCommunicatorGetWorldSize() > 1) {
      require(!len || (grad && hess), "Missing gradient or hessian");
      if (len) {
        g.assign(grad, grad + len);
        h.assign(hess, hess + len);
      }
      m = training_matrix(dtrain, &g, &h);
      grad = g.data();
      hess = h.data();
    }
    custom_boost(*b, *m, 0, custom_base(*b, *m, 1), grad, hess);
    return 0;
  });
}
