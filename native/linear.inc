void convert_base(F& scores, uint32_t link, bool strict_log = false) {
  auto status = xgn_margin(SLICE(scores), link, strict_log);
  require(status != -1, "Invalid logistic base score");
  require(status != -3, "Invalid log-link base score");
  require(status == 1, "Invalid log1p base score");
}

struct LinearState {
  bool enabled = false, initialized = false;
  U rounds = 0;
  F coef;

  bool set(string const& name, string const& value, bool has_trees) {
    if (name == "booster") {
      if (value != "gbtree" && value != "gblinear") return false;
      bool use_linear = value == "gblinear";
      require((!has_trees && !rounds) || use_linear == enabled,
              "Cannot change the booster of a trained model");
      enabled = use_linear;
      return true;
    }
    // The caller parses shared parameters. Record explicit settings even if
    // these keys precede booster=gblinear in the parameter list.
    if (name == "eta" || name == "learning_rate") has_eta = true;
    if (name == "lambda" || name == "reg_lambda") has_lambda = true;
    if (name == "updater") {
      if (value != "coord_descent" && value != "shotgun") return false;
      coordinate = value == "coord_descent";
      return true;
    }
    if (name == "feature_selector") {
      require(value == "cyclic" || value == "shuffle" || value == "random" || value == "greedy" ||
                  value == "thrifty",
              "Unknown linear feature selector");
      if (selector != value) shuffled.clear();
      selector = value;
      return true;
    }
    if (name == "tolerance" || name == "top_k") {
      size_t end;
      double x = std::stod(value, &end);
      require(end == value.size() && x >= 0 && std::isfinite(float(x)), "Invalid " + name);
      if (name == "top_k") {
        require(x <= INT32_MAX && std::floor(x) == x, "Invalid top_k");
        top = U(x);
      } else {
        tolerance = float(x);
      }
      return true;
    }
    return false;
  }

  void update(Matrix const& m, xgblood_Params p, F& base, bool automatic) {
    require(m.cols && m.cols <= UINT32_MAX && !base.empty(), "Invalid linear model shape");
    require(p.objective <= 10, "Unsupported linear objective");
    auto types = m.features.find("feature_type");
    if (types != m.features.end())
      require(std::find(types->second.begin(), types->second.end(), "c") == types->second.end(),
              "Linear models do not support categorical features");
    require(
        coordinate || selector == "cyclic" || selector == "shuffle",
        "Unsupported feature selector for shotgun updater. Supported options are: {cyclic, shuffle}");
    require(selector != "random" || base.size() == 1,
            "Random coordinate selection requires one output");
    auto size = mul(m.cols + 1, base.size());
    require((!rounds && coef.empty()) || coef.size() == size, "Incompatible linear model dimensions");
    require(m.initial.empty() || m.initial.size() == mul(m.rows, base.size()),
            "Invalid shape of base_margin");
    if (converged && tolerance > 0) {
      ++rounds;
      return;
    }

    apply_defaults(p);
    F next = base;
    if (!initialized && !automatic) convert_base(next, prediction_link(p.objective), p.objective == 5);
    auto order = shuffled;
    if (order.empty()) {
      order.resize(m.cols);
      for (U i = 0; i < m.cols; ++i) order[i] = i;
    }
    std::shared_ptr<std::mt19937> random;
    if (selector == "shuffle" || selector == "random") {
      random = rng ? std::make_shared<std::mt19937>(*rng) : std::make_shared<std::mt19937>(p.seed);
      if (p.seed_round) random->seed(p.seed * 127u + rounds);
      if (selector == "shuffle")
        std::shuffle(order.begin(), order.end(), *random);
      else
        for (auto& f : order) f = (*random)() % m.cols;
    }

    F weights = coef.empty() ? F(size) : coef;
    uint32_t mode = selector == "greedy" ? 1 : selector == "thrifty" ? 2 : 0;
    require(xgb_linear_step(m.data(), mul(m.rows, m.cols), SLICE(m.labels), SLICE(m.weights),
                            SLICE(m.initial), SLICE(next), SLICE(weights), &p,
                            !initialized && automatic, SLICE(order), mode, top),
            "Blood linear update failed");
    if (tolerance > 0) converged = xgn_converged(SLICE(coef), SLICE(weights), tolerance);
    if (selector == "shuffle") shuffled.swap(order);
    if (random) rng.swap(random);
    coef.swap(weights);
    base.swap(next);
    initialized = true;
    ++rounds;
  }

  F predict(Matrix const& m, xgblood_Params const& p, F const& base, bool softmax, int type, U begin,
            U /*end*/, bool strict) const {
    require(begin == 0, "Linear booster does not support prediction range.");
    require(type != 6, "gblinear does not support prediction of leaf index");
    auto size = mul(m.cols + 1, base.size());
    require(type >= 0 && type <= 5 && initialized && (coef.size() == size || (!rounds && coef.empty())),
            "Invalid linear prediction request");
    U count = mul(m.rows, base.size());
    shape = {m.rows};
    if (strict || base.size() != 1) shape.push_back(base.size());
    if (type >= 2) {
      shape.push_back(m.cols + 1);
      count = mul(count, m.cols + 1);
      if (type >= 4) {
        // The linear predictor has no interaction terms.
        shape.push_back(m.cols + 1);
        return F(mul(count, m.cols + 1));
      }
    }
    F out(count);
    F zero;
    if (coef.empty()) zero.resize(size);
    auto const& weights = coef.empty() ? zero : coef;
    require(p.objective <= 10, "Unsupported linear objective");
    require(
        xgb_linear_predict(m.data(), mul(m.rows, m.cols), SLICE(base), SLICE(m.initial), SLICE(weights),
                           prediction_link(p.objective), type >= 2 ? 2 : type, SLICE(out)),
        "Blood linear prediction failed");
    if (softmax && type == 0) {
      require(xgn_class(SLICE(out), base.size()));
      out.resize(m.rows);
      shape = {m.rows};
      if (strict) shape.push_back(1);
    }
    return out;
  }

  void apply_defaults(xgblood_Params& p) const {
    if (!has_eta) p.eta = 0.5f;
    if (!has_lambda) p.lambda = 0;
  }

  bool has_eta = false, has_lambda = false, coordinate = false, converged = false;
  string selector = "cyclic";
  U top = 0;
  float tolerance = 0;
  vector<uint32_t> shuffled;
  std::shared_ptr<std::mt19937> rng;
};
