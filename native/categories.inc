// Recode only changed dictionaries. Dense arrays without dictionary metadata
// already contain category codes in the training order.
float const* category_data(Matrix const& m, std::map<U, Dictionary> const& reference, F& scratch) {
  if (m.dictionaries.empty() && m.features.count("feature_type") == 0) return m.data();
  require(m.dictionaries.size() == reference.size(), "The data type doesn't match the training data");
  for (auto const& item : reference) {
    auto j = item.first;
    auto it = m.dictionaries.find(j);
    require(it != m.dictionaries.end(), "The data type doesn't match the training data");
    auto const& source = it->second;
    auto const& target = item.second;
    if (source == target) continue;
    require(source.type == target.type,
            "Category index type must match between the training and test set");
    if (scratch.empty() && m.rows) scratch.assign(m.data(), m.data() + mul(m.rows, m.cols));
    U width = source.type.empty() ? 0 : source.type[2] - '0';
    require(xgn_recode(SLICE(source.values), SLICE(source.offsets), SLICE(target.values),
                       SLICE(target.offsets), width, j, m.cols, SLICE(scratch)),
            "Found a category not in the training data");
  }
  return scratch.empty() ? m.data() : scratch.data();
}

F expand_groups(vector<uint32_t> const& groups, F const& weights, U rows) {
  F output;
  if (!weights.empty()) {
    output.resize(rows);
    require(xgn_group_weights(SLICE(groups), SLICE(weights), SLICE(output)), "Invalid group structure");
  }
  return output;
}

U category_sizes(Matrix const& m, float const* data, vector<uint32_t>& categories) {
  auto types = m.features.find("feature_type");
  bool typed = types != m.features.end() && !types->second.empty();
  if (!typed && m.dictionaries.empty()) return 0;
  require(!typed || types->second.size() == m.cols, "Invalid feature type count");
  for (U j = 0; j < m.cols; ++j) {
    if (!m.dictionaries.count(j) && !(typed && types->second[j] == "c")) continue;
    if (categories.empty()) categories.resize(m.cols);
    categories[j] = 1;
  }
  if (categories.empty()) return 0;
  U largest = xgn_category_sizes(data, mul(m.rows, m.cols), SLICE(categories));
  require(largest, "Invalid categorical value detected. Categorical value should be non-negative and less "
                   "than 16777216.");
  return largest;
}

void prepare_categories(Matrix const& m, xgblood_Params const& params, U max_splits, float const* data,
                        vector<uint32_t>& categories, vector<uint32_t>& masks) {
  U largest = category_sizes(m, data, categories);
  if (!largest) return;
  require(params.max_bins != 0, "Categorical splits require hist or approx");
  U words = mul(max_splits, (largest + 31) / 32 + 1);
  require(words < (1u << 30) - 1, "Too many category masks");
  masks.resize(words + 1);
  masks[0] = 1;
}

// Blood stores the next free word in masks[0]. A categorical node stores a
// word offset above its low missing-direction bit, relative to this round.
void append_categories(vector<Node>& layer, U count, vector<uint32_t> const& masks,
                       vector<uint32_t>& forest) {
  if (masks.empty()) {
    require(forest.empty(), "Cannot remove categorical features during training");
    return;
  }
  U offset = forest.empty() ? 0 : forest.size() - 1;
  require(count <= layer.size());
  U used = xgn_rebase_masks(layer.data(), count, SLICE(masks), offset);
  require(used, "Invalid category mask size or offset");
  auto first = masks.begin() + (forest.empty() ? 0 : 1);
  forest.insert(forest.end(), first, masks.begin() + used);
  forest[0] = static_cast<uint32_t>(offset + used);
}
