#include "src/gbm/gbtree_model.h"
#include "xgb.h"

namespace xgboost::gbm {
namespace {
template <class Values>
Json List(Values const& values) {
  std::vector<Json> items;
  items.reserve(values.size());
  for (auto value : values) {
    if constexpr (std::is_integral_v<decltype(value)>)
      items.emplace_back(Integer{value});
    else
      items.emplace_back(Number{value});
  }
  return Json{Array{std::move(items)}};
}

std::vector<int64_t> Integers(Json const& list) {
  std::vector<int64_t> result;
  for (auto const& item : get<Array const>(list)) result.push_back(get<Integer const>(item));
  return result;
}
}  // namespace

void GBTreeModel::SaveModel(Json* out) const {
  CHECK_EQ(trees.size(), param.num_trees);
  CHECK_EQ(trees.size(), tree_info.Size());
  CHECK_LE(weight_drop.size(), trees.size());
  std::vector<Json> encoded;
  encoded.reserve(trees.size());
  for (auto const& tree : trees) {
    Json item{Object{}};
    tree->SaveModel(&item);
    item["id"] = Integer{static_cast<int64_t>(encoded.size())};
    encoded.push_back(std::move(item));
  }
  *out = Object{};
  (*out)["gbtree_model_param"] = ToJson(param);
  (*out)["trees"] = Array{std::move(encoded)};
  (*out)["tree_info"] = List(tree_info.ConstHostVector());
  (*out)["iteration_indptr"] = List(iteration_indptr);
  if (!weight_drop.empty()) (*out)["weight_drop"] = List(weight_drop);
  Cats()->Save(&(*out)["cats"]);
}

void GBTreeModel::LoadModel(Json const& in) {
  GBTreeModelParam next;
  FromJson(in["gbtree_model_param"], &next);
  auto const& obj = get<Object const>(in);
  auto const& forest = get<Array const>(in["trees"]);
  CHECK_EQ(forest.size(), next.num_trees);
  auto groups = Integers(in["tree_info"]);
  std::vector<int64_t> rounds;
  if (obj.count("iteration_indptr")) {
    rounds = Integers(in["iteration_indptr"]);
    CHECK(!rounds.empty());
  }
  std::vector<bst_target_t> ids(forest.size());
  std::vector<bst_tree_t> boundaries(forest.size() + 1);
  auto count = xgn_forest_layout(groups.data(), groups.size(), rounds.data(), rounds.size(),
                                 learner_model_state->num_output_group, next.num_parallel_tree,
                                 ids.data(), ids.size(), boundaries.data(), boundaries.size());
  CHECK(count) << "Invalid forest group IDs or boosting round boundaries";
  boundaries.resize(count);
  std::vector<float> weights;
  if (obj.count("weight_drop")) {
    for (auto const& value : get<Array const>(in["weight_drop"])) {
      weights.push_back(IsA<Integer>(value) ? static_cast<float>(get<Integer const>(value))
                                            : get<Number const>(value));
    }
    CHECK_LE(weights.size(), forest.size());
  }
  auto categories = std::make_shared<CatContainer>();
  if (obj.count("cats")) categories->Load(in["cats"]);
  TreesOneGroup loaded;
  for (auto const& item : forest) {
    CHECK_EQ(get<Integer const>(item["id"]), loaded.size());
    auto tree = std::make_unique<RegTree>();
    tree->LoadModel(item);
    loaded.push_back(std::move(tree));
  }
  param = std::move(next);
  trees = std::move(loaded);
  trees_to_update.clear();
  tree_info.HostVector() = std::move(ids);
  iteration_indptr = std::move(boundaries);
  weight_drop = std::move(weights);
  Cats(std::move(categories));
}

bst_tree_t GBTreeModel::CommitModel(TreesOneIter&& batches) {
  CHECK(!iteration_indptr.empty());
  CHECK_EQ(iteration_indptr.back(), param.num_trees);
  CHECK_EQ(param.num_trees, trees.size());
  CHECK_EQ(tree_info.Size(), trees.size());
  auto groups = learner_model_state->IsVectorLeaf() ? 1u : learner_model_state->OutputLength();
  CHECK_EQ(groups, batches.size());
  size_t n = 0;
  std::vector<uint64_t> counts;
  for (auto const& batch : batches) {
    CHECK_LE(batch.size(), INT32_MAX - trees.size() - n);
    counts.push_back(batch.size());
    n += batch.size();
  }
  CHECK_GT(n, 0);
  auto base = trees.size();
  trees.reserve(base + n);
  iteration_indptr.reserve(iteration_indptr.size() + 1);
  auto& ids = tree_info.HostVector();
  ids.resize(base + n);
  CHECK(xgn_forest_groups(counts.data(), counts.size(), ids.data() + base, n));
  for (auto& batch : batches)
    for (auto& tree : batch) trees.push_back(std::move(tree));
  param.num_trees = trees.size();
  iteration_indptr.push_back(param.num_trees);
  return n;
}

void GBTreeModel::CommitModelGroup(TreesOneGroup&& batch, bst_target_t group) {
  CHECK_LE(batch.size(), INT32_MAX - trees.size());
  trees.reserve(trees.size() + batch.size());
  tree_info.HostVector().insert(tree_info.HostVector().end(), batch.size(), group);
  for (auto& tree : batch) trees.emplace_back(std::move(tree));
  param.num_trees = trees.size();
}

void GBTreeModel::InitTreesToUpdate() {
  if (!trees_to_update.empty()) return;
  trees_to_update.swap(trees);
  param.num_trees = 0;
  tree_info.HostVector().clear();
  iteration_indptr.assign(1, 0);
}

common::Span<bst_target_t const> GBTreeModel::TreeGroups(DeviceOrd device) const {
  CHECK(device.IsCPU()) << "CUDA is unavailable";
  return tree_info.ConstHostSpan();
}
}  // namespace xgboost::gbm
