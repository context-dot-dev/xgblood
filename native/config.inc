namespace {
J object(J parent, char const* key) {
  auto obj = json_object_new_object();
  json_object_object_add(parent, key, obj);
  return obj;
}
void put(J obj, char const* key, string const& value) {
  json_object_object_add(obj, key, json_object_new_string(value.c_str()));
}
template <class T>
void set_number(J obj, char const* key, T value) {
  std::ostringstream s;
  s << std::setprecision(9) << value;
  put(obj, key, s.str());
}
void linear_config(J grad, Booster const& b) {
  auto const& state = b.linear;
  auto params = object(grad, "gblinear_train_param");
  set_number(params, "max_row_perbatch", UINT64_MAX);
  set_number(params, "tolerance", state.tolerance);
  put(params, "updater", state.coordinate ? "coord_descent" : "shotgun");
  auto updater = object(grad, "updater");
  if (state.coordinate) set_number(object(updater, "coordinate_param"), "top_k", state.top);
  auto linear = object(updater, "linear_train_param");
  auto p = b.p;
  state.apply_defaults(p);
  put(linear, "feature_selector", state.selector);
  for (auto k : {"alpha", "reg_alpha"}) set_number(linear, k, p.alpha);
  for (auto k : {"lambda", "reg_lambda"}) set_number(linear, k, p.lambda);
  for (auto k : {"eta", "learning_rate"}) set_number(linear, k, p.eta);
}
template <class T>
string config_array(vector<T> const& values, char left = '[', char right = ']') {
  std::ostringstream out;
  out << std::setprecision(9) << left;
  for (U i = 0; i < values.size(); ++i) {
    if (i) out << ',';
    out << values[i];
  }
  out << right;
  return out.str();
}
string default_metric(Booster const& b) {
  if (b.survival) return b.survival == 2 ? "aft-nloglik" : "cox-nloglik";
  if (b.rank >= 0) {
    string name = b.rank == 2 ? "map" : "ndcg";
    return b.mean ? name : name + "@" + std::to_string(b.pairs ? b.pairs : 32);
  }
  if (b.reg_logistic) return "rmse";
  if (b.p.objective == 7) {
    std::ostringstream out;
    out << "tweedie-nloglik@" << b.p.rho;
    return out.str();
  }
  static const vector<string> names = {"rmse",      "logloss",        "mlogloss", "poisson-nloglik",
                                       "error",     "gamma-deviance", "mphe",     "tweedie-nloglik",
                                       "rmsle",     "rmsle",          "mae",      "quantile",
                                       "expectile", "normal-nloglik"};
  return names.at(b.p.objective);
}
void objective_config(J obj, Booster const& b) {
  auto const& p = b.p;
  put(obj, "name", b.objective_name());
  if (b.rank >= 0) {
    auto info = parse(booster_metadata(b).c_str());
    for (auto key : {"lambdarank_param", "ti+", "tj-"})
      if (auto v = get(info.get(), key)) json_object_object_add(obj, key, json_object_get(v));
  } else if (b.survival == 2) {
    auto params = object(obj, "aft_loss_param");
    put(params, "aft_loss_distribution",
        b.distribution == 0   ? "normal"
        : b.distribution == 1 ? "logistic"
                              : "extreme");
    set_number(params, "aft_loss_distribution_scale", b.dist_scale);
  } else if (p.objective == 1)
    set_number(object(obj, "reg_loss_param"), "scale_pos_weight", p.scale);
  else if (p.objective == 2)
    set_number(object(obj, "softmax_multiclass_param"), "num_class", b.base.size());
  else if (p.objective == 6)
    set_number(object(obj, "pseudo_huber_param"), "huber_slope", p.slope);
  else if (p.objective == 7)
    set_number(object(obj, "tweedie_regression_param"), "tweedie_variance_power", p.rho);
  else if (p.objective == 11)
    put(object(obj, "quantile_loss_param"), "quantile_alpha", config_array(b.levels));
  else if (p.objective == 12)
    put(object(obj, "expectile_loss_param"), "expectile_alpha", config_array(b.levels));
}
void metric_config(J learner, J objective, Booster const& b) {
  auto metrics = json_object_new_array();
  json_object_object_add(learner, "metrics", metrics);
  auto names = b.metrics;
  if (names.empty() && b.rounds() && !b.no_metric) names.push_back(default_metric(b));
  for (auto const& name : names) {
    auto entry = json_object_new_object();
    json_object_array_add(metrics, entry);
    put(entry, "name", name);
    auto id = b.metric_id(name);
    auto key = id == 12               ? "pseudo_huber_param"
               : id == 13             ? "quantile_loss_param"
               : id == 14             ? "expectile_loss_param"
               : id == 18 || id == 19 ? "lambdarank_param"
               : id == 23             ? "aft_loss_param"
                                      : nullptr;
    if (key)
      if (auto v = get(objective, key)) json_object_object_add(entry, key, json_object_get(v));
  }
}
float config_score(Booster const& b, float v) {
  if (!b.rounds() && !b.linear.initialized) return v;
  if (b.logitraw) return v;
  if (b.link() == 1) {
    double prob = 1.0 / (1.0 + std::exp(-double(v)));
    if (b.automatic && (prob <= 1.1e-6 || prob >= 1.0 - 1.1e-6)) return prob > 0.5 ? 1.0f : 0.0f;
    return prob;
  }
  if (b.link() == 3) {
    double score = std::exp(double(v));
    return b.automatic && b.p.objective == 7 && score <= 1.1e-6 ? 0.0f : score;
  }
  return b.link() == 5 ? std::expm1(v) : v;
}
string rng_config(Booster const& b) {
  std::ostringstream out;
  auto const& rng = b.linear.rng.empty() ? b.rng : b.linear.rng;
  if (rng[624] > 624)
    out << std::mt19937(b.p.seed);
  else {
    // libc++ serializes the next word first, libstdc++ appends the cursor.
#ifdef _LIBCPP_VERSION
    for (U i = 0; i < 624; ++i) {
      if (i) out << ' ';
      out << rng[(i + rng[624]) % 624];
    }
#else
    for (U i = 0; i < 625; ++i) {
      if (i) out << ' ';
      out << rng[i];
    }
#endif
  }
  return out.str();
}
void updater_config(J grad, Booster const& b, string const& updater) {
  auto items = json_object_new_array();
  json_object_object_add(grad, "updater", items);
  std::istringstream list(updater);
  string name;
  while (std::getline(list, name, ',')) {
    auto entry = json_object_new_object();
    json_object_array_add(items, entry);
    put(entry, "name", name);
    if (name == "grow_colmaker") {
      auto params = object(entry, "colmaker_train_param");
      put(params, "default_direction", "learn");
      put(params, "opt_dense_col", "1");
    } else if (name == "grow_histmaker" || name == "grow_quantile_histmaker" ||
               name == "grow_gpu_hist" || name == "grow_gpu_approx") {
      auto params = object(entry, "hist_train_param");
      put(params, "debug_synchronize", "0");
      set_number(params, "max_cached_hist_node", b.cache_nodes);
    }
  }
}
string configuration(Booster const& b) {
  auto doc = parse(R"({"version":[3,5,0]})");
  auto const& p = b.p;
  auto learner = object(doc.get(), "learner");
  auto generic = object(learner, "generic_param");
  put(generic, "device", b.device);
  set_number(generic, "nthread", b.nthread);
  set_number(generic, "n_jobs", b.nthread);
  put(generic, "validate_parameters", "1");
  put(generic, "rng_state", rng_config(b));
  set_number(generic, "random_state", p.seed);
  set_number(generic, "seed", p.seed);
  set_number(generic, "seed_per_iteration", p.seed_round);
  string name = b.objective_name();
  auto model = object(learner, "learner_model_param");
  set_number(model, "num_feature", b.cols);
  F scores;
  for (float value : b.base) scores.push_back(config_score(b, value));
  put(model, "base_score", config_array(scores));
  auto train = object(learner, "learner_train_param");
  for (auto obj : {model, train}) {
    set_number(obj, "num_class", p.objective == 2 ? b.base.size() : 0);
    set_number(obj, "num_target", p.objective == 2 ? 1 : b.base.size());
    set_number(obj, "boost_from_average", int(b.automatic));
  }
  set_number(train, "disable_default_eval_metric", int(b.no_metric));
  put(train, "multi_strategy", b.vector_leaf ? "multi_output_tree" : "one_output_per_tree");
  put(train, "objective", name);
  put(train, "booster", b.linear.enabled ? "gblinear" : "gbtree");
  auto objective = object(learner, "objective");
  objective_config(objective, b);
  auto grad = object(learner, "gradient_booster");
  put(grad, "name", b.linear.enabled ? "gblinear" : "gbtree");
  if (b.linear.enabled)
    linear_config(grad, b);
  else {
    auto drop = object(grad, "dart_train_param");
    put(drop, "normalize_type", b.forest ? "forest" : "tree");
    put(drop, "sample_type", b.weighted ? "weighted" : "uniform");
    set_number(drop, "one_drop", int(b.one_drop));
    set_number(drop, "rate_drop", b.rate);
    set_number(drop, "skip_drop", b.skip);
    auto tree = object(grad, "tree_train_param");
    put(tree, "interaction_constraints", b.interaction_spec);
    put(tree, "monotone_constraints", config_array(b.directions, '(', ')'));
    set_number(tree, "multi_projection_ratio", b.projection);
    set_number(tree, "refresh_leaf", int(b.refresh_leaf));
    set_number(tree, "max_cat_to_onehot", p.max_cat_to_onehot);
    set_number(tree, "max_cat_threshold", p.max_cat_threshold);
    set_number(tree, "max_depth", p.depth);
    set_number(tree, "max_bin", b.max_bin);
    set_number(tree, "max_leaves", p.max_leaves);
    set_number(tree, "min_child_weight", p.child);
    set_number(tree, "max_delta_step", p.delta);
    set_number(tree, "subsample", p.subsample);
    set_number(tree, "colsample_bytree", p.by_tree);
    set_number(tree, "colsample_bylevel", p.by_level);
    set_number(tree, "colsample_bynode", p.by_node);
    put(tree, "grow_policy", p.lossguide ? "lossguide" : "depthwise");
    put(tree, "sampling_method", p.sampling_method ? "gradient_based" : "uniform");
    for (auto k : {"alpha", "reg_alpha"}) set_number(tree, k, p.alpha);
    for (auto k : {"lambda", "reg_lambda"}) set_number(tree, k, p.lambda);
    for (auto k : {"gamma", "min_split_loss"}) set_number(tree, k, p.gamma);
    for (auto k : {"eta", "learning_rate"}) set_number(tree, k, p.eta);
    auto counts = object(grad, "gbtree_model_param");
    set_number(counts, "num_trees", b.roots.size());
    set_number(counts, "num_parallel_tree", p.parallel);
    auto gb = object(grad, "gbtree_train_param");
    auto method = b.auto_tree              ? "auto"
                  : p.max_bins == 0        ? "exact"
                  : p.max_bins > b.max_bin ? "approx"
                                           : "hist";
    put(gb, "tree_method", method);
    string updater = p.max_bins == 0          ? "grow_colmaker,prune"
                     : p.max_bins > b.max_bin ? "grow_histmaker"
                                              : "grow_quantile_histmaker";
#ifdef XGBLOOD_CUDA
    if (b.device.rfind("cuda:", 0) == 0 && p.max_bins)
      updater = p.max_bins > b.max_bin ? "grow_gpu_approx" : "grow_gpu_hist";
#endif
    if (!b.operations.empty() || !b.grow_updater.empty()) {
      updater = b.grow_updater;
      for (auto step : b.operations) {
        if (!updater.empty()) updater += ',';
        updater += step ? "refresh" : "prune";
      }
    }
    json_object_object_add(grad, "specified_updater",
                           json_object_new_boolean(!b.operations.empty() || !b.grow_updater.empty()));
    updater_config(grad, b, updater);
    put(gb, "updater", updater);
    put(gb, "updater_seq", updater);
    put(gb, "process_type", b.updating ? "update" : "default");
  }
  metric_config(learner, objective, b);
  return json_object_to_json_string_ext(doc.get(), JSON_C_TO_STRING_PLAIN);
}
void load_config(Booster& b, J doc) {
  auto learner = get(doc, "learner");
  auto grad = get(learner, "gradient_booster");
  auto kind = str(get(grad, "name"));
  require(kind == "gbtree" || kind == "gblinear", "Unsupported booster config");
  require(!b.dart || kind == "gbtree", "Incompatible booster config");
  b.set("booster", kind);
  auto apply = [&](J obj, const char* key) {
    auto v = get(obj, key);
    if (v) b.set(key, str(v));
  };
  auto train = get(learner, "learner_train_param");
  apply(train, "objective");
  apply(train, "num_class");
  apply(train, "multi_strategy");
  apply(train, "disable_default_eval_metric");
  auto model = get(learner, "learner_model_param");
  if (auto flag = get(model, "boost_from_average")) {
    auto value = str(flag);
    require(value == "0" || value == "1");
    b.automatic = value == "1";
  }
  auto generic = get(learner, "generic_param");
  apply(generic, "device");
  apply(generic, "nthread");
  apply(generic, "seed");
  apply(generic, "seed_per_iteration");
  auto obj = get(learner, "objective");
  apply(get(obj, "reg_loss_param"), "scale_pos_weight");
  apply(get(obj, "pseudo_huber_param"), "huber_slope");
  apply(get(obj, "tweedie_regression_param"), "tweedie_variance_power");
  apply(get(obj, "quantile_loss_param"), "quantile_alpha");
  apply(get(obj, "expectile_loss_param"), "expectile_alpha");
  for (auto k : {"aft_loss_distribution", "aft_loss_distribution_scale"})
    apply(get(obj, "aft_loss_param"), k);
  if (auto params = get(obj, "lambdarank_param")) {
    for (auto key : {"lambdarank_pair_method", "lambdarank_bias_norm", "lambdarank_normalization",
                     "lambdarank_unbiased", "lambdarank_score_normalization", "ndcg_exp_gain"})
      apply(params, key);
    if (auto pairs = get(params, "lambdarank_num_pair_per_sample")) {
      if (str(pairs) == "4294967295")
        b.pairs = 0;
      else
        b.set("lambdarank_num_pair_per_sample", str(pairs));
    }
  }
  if (b.linear.enabled) {
    auto params = get(grad, "gblinear_train_param");
    auto updater = get(grad, "updater");
    auto linear = get(updater, "linear_train_param");
    auto method = str(get(params, "updater"));
    require(linear && (method == "shotgun" || method == "coord_descent"), "Unsupported linear updater");
    b.set("updater", method);
    apply(params, "tolerance");
    for (auto key : {"feature_selector", "eta", "alpha", "lambda"}) apply(linear, key);
    if (b.linear.coordinate) apply(get(updater, "coordinate_param"), "top_k");
  } else {
    if (auto drop = get(grad, "dart_train_param")) {
      bool enabled = b.dart;
      for (auto key : {"sample_type", "normalize_type", "one_drop", "rate_drop", "skip_drop"})
        apply(drop, key);
      b.dart = enabled || b.rate || b.skip || b.one_drop || b.forest || b.weighted;
    }
    auto gb = get(grad, "gbtree_train_param");
    apply(gb, "tree_method");
    apply(gb, "process_type");
    if (json_object_get_boolean(get(grad, "specified_updater")))
      apply(gb, "updater");
    else {
      b.operations.clear();
      b.grow_updater.clear();
    }
    if (auto items = get(grad, "updater"))
      for (U i = 0; i < length(items); ++i) {
        auto params = get(at(items, i), "hist_train_param");
        if (auto n = get(params, "max_cached_hist_node"))
          if (str(n) != "18446744073709551615") apply(params, "max_cached_hist_node");
      }
    auto tree = get(grad, "tree_train_param");
    if (auto value = get(tree, "monotone_constraints")) {
      if (str(value) == "()")
        b.directions.clear();
      else
        apply(tree, "monotone_constraints");
    }
    apply(tree, "interaction_constraints");
    if (auto onehot = get(tree, "max_cat_to_onehot"))
      if (str(onehot) != "4294967295") apply(tree, "max_cat_to_onehot");
    for (auto key : {"multi_projection_ratio", "refresh_leaf", "max_cat_threshold", "max_depth",
                     "max_bin", "max_leaves", "min_child_weight", "max_delta_step", "subsample",
                     "colsample_bytree", "colsample_bylevel", "colsample_bynode", "grow_policy",
                     "sampling_method", "alpha", "lambda", "gamma", "eta"})
      apply(tree, key);
  }
  auto metrics = get(learner, "metrics");
  b.metrics.clear();
  if (metrics)
    for (U i = 0; i < length(metrics); i++) b.set("eval_metric", str(get(at(metrics, i), "name")));
}
}  // namespace
int XGBoosterSaveJsonConfig(void* h, U* n, const char** out) {
  return guard([&]() -> int {
    require(n && out);
    text = configuration(*lookup<Booster>(h));
    *n = text.size();
    *out = text.c_str();
    return 0;
  });
}
int XGBoosterLoadJsonConfig(void* h, const char* cfg) {
  return guard([&]() -> int {
    auto b = lookup<Booster>(h);
    auto next = *b;
    next.invalidate();
    load_config(next, parse(cfg).get());
    *b = std::move(next);
    return 0;
  });
}
int XGBoosterSerializeToBuffer(void* h, U* n, const char** out) {
  return guard([&]() -> int {
    require(n && out);
    auto b = lookup<Booster>(h);
    auto doc = parse("{}");
    put(doc.get(), "Model", save(*b, false));
    put(doc.get(), "Config", configuration(*b));
    if (b->metrics.empty())
      json_object_object_add(doc.get(), "ImplicitMetrics", json_object_new_boolean(true));
    if (b->rank >= 0) {
      std::ostringstream stream;
      stream << b->rank_rng;
      put(doc.get(), "RankRNG", stream.str());
    }
    if (b->linear.enabled) {
      auto const& state = b->linear;
      auto linear = object(doc.get(), "LinearState");
      json_object_object_add(linear, "converged", json_object_new_boolean(state.converged));
      if (!state.rng.empty()) put(linear, "rng", rng_config(*b));
      auto order = json_object_new_array();
      json_object_object_add(linear, "order", order);
      for (auto v : state.shuffled) json_object_array_add(order, json_object_new_uint64(v));
    }
    auto rng = json_object_new_array();
    json_object_object_add(doc.get(), "RNG", rng);
    for (auto v : b->rng) json_object_array_add(rng, json_object_new_uint64(v));
    text = json_object_to_json_string_ext(doc.get(), JSON_C_TO_STRING_PLAIN);
    *out = text.c_str();
    *n = text.size();
    return 0;
  });
}
int XGBoosterUnserializeFromBuffer(void* h, const void* buf, U n) {
  return guard([&]() -> int {
    require(buf && n);
    auto doc = parse(string(static_cast<char const*>(buf), n).c_str());
    Booster next;
    auto model = str(get(doc.get(), "Model"));
    load(next, SLICE(model));
    load_config(next, parse(str(get(doc.get(), "Config")).c_str()).get());
    if (json_object_get_boolean(get(doc.get(), "ImplicitMetrics"))) next.metrics.clear();
    if (auto encoded = get(doc.get(), "RankRNG")) {
      std::istringstream stream(str(encoded));
      require(bool(stream >> next.rank_rng) && stream.peek() == EOF, "Invalid ranking RNG state");
    }
    if (next.linear.enabled) {
      auto linear = get(doc.get(), "LinearState");
      auto& state = next.linear;
      state.converged = json_object_get_boolean(get(linear, "converged"));
      if (auto encoded = get(linear, "rng")) {
        std::istringstream stream(str(encoded));
        state.rng.resize(625);
        for (U i = 0; i < 624; ++i)
          require(bool(stream >> state.rng[i]), "Invalid linear RNG state");
#ifndef _LIBCPP_VERSION
        require(bool(stream >> state.rng[624]) && state.rng[624] <= 624, "Invalid linear RNG cursor");
#endif
        require(stream.peek() == EOF, "Invalid linear RNG state");
      }
      auto order = get(linear, "order");
      if (length(order)) {
        require(length(order) == next.cols, "Invalid linear feature order");
        vector<bool> seen(next.cols);
        for (U i = 0; i < next.cols; ++i) {
          auto feature = number(at(order, i));
          require(feature < next.cols && !seen[feature], "Invalid linear feature index");
          seen[feature] = true;
          state.shuffled.push_back(feature);
        }
      }
    }
    auto rng = get(doc.get(), "RNG");
    require(length(rng) == next.rng.size());
    for (U i = 0; i < next.rng.size(); i++) {
      auto value = number(at(rng, i));
      require(value <= UINT32_MAX && (i != 624 || value <= 625), "Invalid RNG state");
      next.rng[i] = value;
    }
    *lookup<Booster>(h) = std::move(next);
    return 0;
  });
}
