#include <xgboost/context.h>
#include <xgboost/feature_map.h>
#include <xgboost/json.h>
#include <xgboost/tree_model.h>

#include <cmath>
#include <istream>

#include "src/tree/io_utils.h"
#include "src/tree/param.h"
#include "src/tree/tree_view.h"
#include "xgb.h"

namespace std {
istream& operator>>(istream& in, vector<int>& values) {
  values.clear();
  in >> ws;
  if (in.peek() != '(') {
    int single;
    if (in >> single) values.push_back(single);
    return in;
  }
  in.get();
  string text;
  if (!getline(in, text, ')') || in.eof()) {
    in.setstate(ios::failbit);
    return in;
  }
  text.erase(remove_if(text.begin(), text.end(), [](unsigned char c) { return isspace(c); }),
             text.end());
  values.resize(text.size());
  auto count = xgn_tree_tuple(reinterpret_cast<uint8_t const*>(text.data()), text.size(),
                              values.data(), values.size());
  if (count < 0) in.setstate(ios::failbit);
  values.resize(max<int64_t>(count, 0));
  return in;
}
}  // namespace std

namespace xgboost {
namespace tree {
DMLC_REGISTER_PARAMETER(TrainParam);

ScalarTreeView::ScalarTreeView(DeviceOrd device, bool need_stat, RegTree const* model)
    : CategoriesMixIn{model->GetCategoriesMatrix(device)},
      nodes{model->GetNodes(device).data()},
      stats{need_stat ? model->GetStats(device).data() : nullptr},
      n{model->NumNodes()} {
  CHECK(!model->IsMultiTarget());
}

MultiTargetTreeView::MultiTargetTreeView(DeviceOrd device, bool need_stat, RegTree const* model)
    : CategoriesMixIn{model->GetCategoriesMatrix(device)},
      leaf_weights{linalg::MakeTensorView(device, model->GetMultiTargetTree()->LeafWeights(device),
                                         model->GetMultiTargetTree()->NumLeaves(), model->NumTargets())} {
  CHECK(device.IsCPU());
  auto mt = model->GetMultiTargetTree();
  CHECK(mt);
  n = model->NumNodes();
  left = mt->left_.ConstHostPointer();
  right = mt->right_.ConstHostPointer();
  parent = mt->parent_.ConstHostPointer();
  split_index = mt->split_index_.ConstHostPointer();
  split_conds = mt->split_conds_.ConstHostPointer();
  default_left = mt->default_left_.ConstHostPointer();
  loss_chg = need_stat ? mt->loss_chg_.ConstHostPointer() : nullptr;
  sum_hess = need_stat ? mt->sum_hess_.ConstHostPointer() : nullptr;
}
MultiTargetTreeView::MultiTargetTreeView(RegTree const* model)
    : MultiTargetTreeView(DeviceOrd::CPU(), true, model) {}
}  // namespace tree

void ParseInteractionConstraint(std::string const& input, std::vector<std::vector<bst_feature_t>>* out) {
  auto json = Json::Load({input.data(), input.size()});
  out->clear();
  for (auto const& group : get<Array const>(json)) {
    auto& features = out->emplace_back();
    for (auto const& item : get<Array const>(group)) {
      double id = IsA<Integer>(item) ? static_cast<double>(get<Integer const>(item))
                                     : get<Number const>(item);
      CHECK(id >= 0 && id <= UINT32_MAX && std::floor(id) == id)
          << "Expected non-negative integer feature in interaction constraints";
      features.push_back(static_cast<bst_feature_t>(id));
    }
  }
}

namespace {
#define TREE_SLICE(v) (v).data(), (v).size()

template <class T>
void Write(Json* out, char const* key, std::vector<T> const& values, bool wide = false) {
  auto put = [&](auto array) {
    array.GetArray().assign(values.begin(), values.end());
    (*out)[key] = std::move(array);
  };
  if constexpr (std::is_same_v<T, float>) put(F32Array{});
  else if constexpr (std::is_same_v<T, uint8_t>) put(U8Array{});
  else if (wide || sizeof(T) == 8) put(I64Array{});
  else put(I32Array{});
}

template <class T>
void Read(Json const& in, char const* key, std::vector<T>* out) {
  auto const& field = in[key];
  auto copy = [&](auto const& data) { out->assign(data.begin(), data.end()); };
  if (IsA<F32Array>(field)) copy(get<F32Array const>(field));
  else if (IsA<U8Array>(field)) copy(get<U8Array const>(field));
  else if (IsA<I32Array>(field)) copy(get<I32Array const>(field));
  else if (IsA<I64Array>(field)) copy(get<I64Array const>(field));
  else {
    out->clear();
    for (auto const& value : get<Array const>(field)) {
      if (IsA<Integer>(value)) out->push_back(get<Integer const>(value));
      else if (IsA<Boolean>(value)) out->push_back(get<Boolean const>(value));
      else out->push_back(get<Number const>(value));
    }
  }
}

void StoreCategories(tree::SplitInfo const& split, std::vector<FeatureType>* types,
                     std::vector<RegTree::CategoricalSplitMatrix::Segment>* segments,
                     std::vector<uint32_t>* words) {
  auto cats = split.categories;
  types->at(split.nidx) = cats.empty() ? FeatureType::kNumerical : FeatureType::kCategorical;
  auto& segment = segments->at(split.nidx);
  segment = {};
  if (cats.empty()) return;
  segment = {words->size(), cats.size()};
  words->insert(words->end(), cats.begin(), cats.end());
}

std::vector<int32_t> Shape(RegTree const& tree) {
  auto n = tree.NumNodes();
  std::vector<int32_t> left(n), right(n), depth(n + 3);
  auto read = [&](auto view) {
    for (bst_node_t i = 0; i < n; ++i) {
      left[i] = view.LeftChild(i);
      right[i] = view.RightChild(i);
    }
  };
  if (tree.IsMultiTarget()) read(tree.HostMtView());
  else read(tree.HostScView());
  CHECK(xgn_tree_shape(TREE_SLICE(left), TREE_SLICE(right), TREE_SLICE(depth)));
  return depth;
}
}  // namespace

tree::ScalarTreeView RegTree::HostScView() const { return tree::ScalarTreeView{this}; }
tree::MultiTargetTreeView RegTree::HostMtView() const { return tree::MultiTargetTreeView{this}; }
bst_node_t RegTree::GetDepth(bst_node_t n) const { return Shape(*this).at(n); }
bst_node_t RegTree::MaxDepth() const { return Shape(*this)[NumNodes()]; }
bst_node_t RegTree::GetNumLeaves() const { return Shape(*this)[NumNodes() + 1]; }
bst_node_t RegTree::GetNumSplitNodes() const { return Shape(*this)[NumNodes() + 2]; }

void TreeParam::FromJson(Json const& in) {
  auto const& obj = get<Object const>(in);
  num_deleted = obj.count("num_deleted") ? std::stoi(get<String const>(in["num_deleted"])) : 0;
  num_nodes = std::stoi(get<String const>(in["num_nodes"]));
  num_feature = std::stoul(get<String const>(in["num_feature"]));
  size_leaf_vector = std::stoul(get<String const>(in["size_leaf_vector"]));
  CHECK_GT(num_nodes, 0);
  CHECK_GE(num_deleted, 0);
  CHECK_LT(num_deleted, num_nodes);
}

void TreeParam::ToJson(Json* out) const {
  *out = Object{};
  (*out)["num_nodes"] = String{std::to_string(num_nodes)};
  (*out)["num_deleted"] = String{std::to_string(num_deleted)};
  (*out)["num_feature"] = String{std::to_string(num_feature)};
  (*out)["size_leaf_vector"] = String{std::to_string(size_leaf_vector)};
}

void RegTree::SetRoot(float weight, float cover) {
  CHECK(!IsMultiTarget() && NumNodes() == 1);
  Stat(0) = {0, cover, weight};
}

void RegTree::Expand(tree::ExpandData<float> const& entry, bst_node_t tag) {
  CHECK(!IsMultiTarget());
  auto const& s = entry.split;
  auto id = s.nidx;
  CHECK(nodes_.HostVector().at(id).IsLeaf());
  auto l = AllocNode();
  auto r = AllocNode();
  auto& nodes = nodes_.HostVector();
  nodes[id].SetSplit(s.fidx, s.categories.empty() ? s.cond : DftBadValue(), s.default_left);
  nodes[id].SetLeftChild(l);
  nodes[id].SetRightChild(r);
  Stat(id) = {entry.loss_chg, static_cast<float>(entry.parent.sum_hess), entry.parent.weight};
  for (auto child : {l, r}) {
    auto const& stat = child == l ? entry.left : entry.right;
    nodes[child].SetParent(id, child == l);
    nodes[child].SetLeaf(0, tag);
    Stat(child) = {0, static_cast<float>(stat.sum_hess), stat.weight};
  }
  StoreCategories(s, &split_types_.HostVector(), &split_categories_segments_.HostVector(),
                  &split_categories_.HostVector());
}

void RegTree::Expand(Context const* ctx, tree::ExpandBatch const& batch) {
  CHECK(IsMultiTarget());
  p_mt_tree_->Expand(ctx, batch);
  param_.num_nodes = p_mt_tree_->Size();
  split_types_.Resize(NumNodes(), FeatureType::kNumerical);
  split_categories_segments_.Resize(NumNodes());
  for (auto const& entry : batch)
    StoreCategories(entry.split, &split_types_.HostVector(), &split_categories_segments_.HostVector(),
                    &split_categories_.HostVector());
}

void RegTree::FinalizeLeaves(float rate) {
  if (IsMultiTarget()) return p_mt_tree_->FinalizeLeaves(rate);
  auto& nodes = nodes_.HostVector();
  std::vector<int32_t> left(NumNodes(), 0), right(NumNodes(), -1);
  std::vector<float> weights(NumNodes()), values(GetNumLeaves());
  for (int i = 0; i < NumNodes(); ++i) {
    if (!nodes[i].IsDeleted() && nodes[i].IsLeaf()) left[i] = -1;
    weights[i] = Stat(i).base_weight;
  }
  CHECK(xgn_finalize_leaves(TREE_SLICE(left), TREE_SLICE(right), nullptr, 0, TREE_SLICE(weights),
                            1, rate, TREE_SLICE(values)));
  for (int i = 0; i < NumNodes(); ++i)
    if (left[i] == -1) nodes[i].SetLeaf(values[right[i]]);
}

void RegTree::FinalizeLeaves(common::Span<bst_node_t const> ids, common::Span<float const> values,
                             float rate) {
  CHECK(IsMultiTarget());
  CHECK_EQ(ids.size(), GetNumLeaves());
  p_mt_tree_->FinalizeLeaves(ids, values, rate);
}

RegTree* RegTree::Copy() const {
  auto out = std::make_unique<RegTree>();
  out->param_ = param_;
  out->nodes_.HostVector() = nodes_.ConstHostVector();
  out->stats_.HostVector() = stats_.ConstHostVector();
  out->deleted_nodes_ = deleted_nodes_;
  out->split_types_.HostVector() = split_types_.ConstHostVector();
  out->split_categories_.HostVector() = split_categories_.ConstHostVector();
  out->split_categories_segments_.HostVector() = split_categories_segments_.ConstHostVector();
  if (p_mt_tree_) out->p_mt_tree_.reset(p_mt_tree_->Copy(&out->param_));
  return out.release();
}

MultiTargetTree::MultiTargetTree(TreeParam const* config)
    : param_{config}, left_(1, -1), right_(1, -1), parent_(1, -1),
      split_index_(1, 0), default_left_(1, 0), split_conds_(1, DftBadValue()),
      loss_chg_(1, 0.0f), sum_hess_(1, 0.0f) {
  CHECK_GT(NumTargets(), 1);
}

MultiTargetTree::MultiTargetTree(MultiTargetTree const& other) : param_{other.param_} {
  left_.HostVector() = other.left_.ConstHostVector();
  right_.HostVector() = other.right_.ConstHostVector();
  parent_.HostVector() = other.parent_.ConstHostVector();
  split_index_.HostVector() = other.split_index_.ConstHostVector();
  default_left_.HostVector() = other.default_left_.ConstHostVector();
  split_conds_.HostVector() = other.split_conds_.ConstHostVector();
  weights_.HostVector() = other.weights_.ConstHostVector();
  leaf_weights_.HostVector() = other.leaf_weights_.ConstHostVector();
  loss_chg_.HostVector() = other.loss_chg_.ConstHostVector();
  sum_hess_.HostVector() = other.sum_hess_.ConstHostVector();
}
MultiTargetTree* MultiTargetTree::Copy(TreeParam const* config) const {
  auto clone = new MultiTargetTree(*this);
  clone->param_ = config;
  return clone;
}
std::size_t MultiTargetTree::Size() const { return left_.Size(); }
bst_target_t MultiTargetTree::NumTargets() const { return param_->size_leaf_vector; }
bst_target_t MultiTargetTree::NumSplitTargets() const {
  CHECK_GE(weights_.Size(), Size());
  return weights_.Size() / Size();
}
std::size_t MultiTargetTree::MemCostBytes() const {
  return left_.SizeBytes() + right_.SizeBytes() + parent_.SizeBytes() + split_index_.SizeBytes() +
         default_left_.SizeBytes() + split_conds_.SizeBytes() + weights_.SizeBytes() +
         leaf_weights_.SizeBytes() + loss_chg_.SizeBytes() + sum_hess_.SizeBytes();
}

void MultiTargetTree::SetRoot(linalg::VectorView<float const> weight, float cover) {
  CHECK(weight.Device().IsCPU() && !weight.Empty());
  CHECK_EQ(Size(), 1);
  CHECK_LE(weight.Size(), NumTargets());
  weights_.Resize(weight.Size());
  for (std::size_t i = 0; i < weight.Size(); ++i) weights_.HostVector()[i] = weight(i);
  sum_hess_.HostVector()[0] = cover;
}

void MultiTargetTree::Expand(Context const* ctx, tree::ExpandBatch const& batch) {
  auto width = NumSplitTargets();
  auto previous = Size();
  auto total = previous + 2 * batch.size();
  CHECK_LE(total, INT32_MAX);
  left_.Resize(total, -1);
  right_.Resize(total, -1);
  parent_.Resize(total, -1);
  split_index_.Resize(total, 0);
  default_left_.Resize(total, 0);
  split_conds_.Resize(total, DftBadValue());
  weights_.Resize(total * width);
  sum_hess_.Resize(total, 0);
  loss_chg_.Resize(total, 0);
  auto store = [&](std::size_t i, auto const& stat) {
    CHECK_EQ(stat.weight.size(), width);
    std::copy(stat.weight.begin(), stat.weight.end(), weights_.HostVector().begin() + i * width);
    sum_hess_.HostVector()[i] = stat.sum_hess;
  };
  for (auto const& entry : batch) {
    auto const& split = entry.split;
    auto i = split.nidx;
    CHECK_GE(i, 0);
    CHECK_LT(i, previous);
    CHECK(IsLeaf(i));
    auto l = previous++, r = previous++;
    left_.HostVector()[i] = l;
    right_.HostVector()[i] = r;
    parent_.HostVector()[l] = parent_.HostVector()[r] = i;
    default_left_.HostVector()[i] = split.default_left;
    split_index_.HostVector()[i] = split.fidx;
    split_conds_.HostVector()[i] = split.categories.empty() ? split.cond : DftBadValue();
    loss_chg_.HostVector()[i] = entry.loss_chg;
    store(i, entry.parent);
    store(l, entry.left);
    store(r, entry.right);
  }
}

void MultiTargetTree::FinalizeLeaves(common::Span<bst_node_t const> ids,
                                     common::Span<float const> weights, float rate) {
  CHECK_EQ(NumLeaves(), 0);
  auto count = std::count(left_.ConstHostVector().begin(), left_.ConstHostVector().end(), -1);
  auto& leaves = leaf_weights_.HostVector();
  leaves.resize(count * NumTargets());
  auto const& left = left_.ConstHostVector();
  auto& right = right_.HostVector();
  CHECK(xgn_finalize_leaves(TREE_SLICE(left), TREE_SLICE(right), TREE_SLICE(ids), TREE_SLICE(weights),
                            NumTargets(), rate, TREE_SLICE(leaves)));
}

void MultiTargetTree::FinalizeLeaves(float rate) {
  CHECK_EQ(NumTargets(), NumSplitTargets());
  FinalizeLeaves({}, weights_.ConstHostSpan(), rate);
}

void MultiTargetTree::SaveModel(Json* out) const {
  Write(out, "left_children", left_.ConstHostVector());
  Write(out, "right_children", right_.ConstHostVector());
  Write(out, "parents", parent_.ConstHostVector());
  Write(out, "default_left", default_left_.ConstHostVector());
  Write(out, "split_indices", split_index_.ConstHostVector(), param_->num_feature > INT32_MAX);
  Write(out, "split_conditions", split_conds_.ConstHostVector());
  Write(out, "base_weights", weights_.ConstHostVector());
  Write(out, "leaf_weights", leaf_weights_.ConstHostVector());
  Write(out, "loss_changes", loss_chg_.ConstHostVector());
  Write(out, "sum_hessian", sum_hess_.ConstHostVector());
}

void MultiTargetTree::LoadModel(Json const& in) {
  auto read_nodes = [&](char const* key, auto& field) {
    Read(in, key, &field.HostVector());
    CHECK_EQ(field.Size(), param_->num_nodes);
  };
  read_nodes("left_children", left_);
  read_nodes("right_children", right_);
  read_nodes("parents", parent_);
  read_nodes("default_left", default_left_);
  read_nodes("split_indices", split_index_);
  read_nodes("split_conditions", split_conds_);
  read_nodes("loss_changes", loss_chg_);
  read_nodes("sum_hessian", sum_hess_);
  Read(in, "base_weights", &weights_.HostVector());
  Read(in, "leaf_weights", &leaf_weights_.HostVector());
  CHECK_EQ(weights_.Size(), NumSplitTargets() * Size());
  CHECK_EQ(leaf_weights_.Size(), NumLeaves() * NumTargets());
  for (std::size_t i = 0; i < Size(); ++i) {
    if (IsLeaf(i)) {
      CHECK_GE(RightChild(i), 0);
      CHECK_LT(RightChild(i), NumLeaves());
    }
  }
}

void RegTree::SaveCategoricalSplit(Json* out) const {
  std::vector<uint8_t> types;
  std::vector<int32_t> nodes, codes;
  std::vector<int64_t> starts, sizes;
  for (bst_node_t i = 0; i < NumNodes(); ++i) {
    auto type = split_types_.ConstHostVector().at(i);
    types.push_back(static_cast<uint8_t>(type));
    if (type != FeatureType::kCategorical) continue;
    auto const& segment = GetSplitCategoriesPtr().at(i);
    auto bits = split_categories_.ConstHostSpan().subspan(segment.beg, segment.size);
    auto count = xgn_tree_codes(TREE_SLICE(bits), nullptr, 0);
    CHECK_GT(count, 0);
    nodes.push_back(i);
    starts.push_back(codes.size());
    sizes.push_back(count);
    codes.resize(codes.size() + count);
    CHECK_EQ(xgn_tree_codes(TREE_SLICE(bits), codes.data() + starts.back(), count), count);
  }
  Write(out, "split_type", types);
  Write(out, "categories_nodes", nodes);
  Write(out, "categories_segments", starts);
  Write(out, "categories_sizes", sizes);
  Write(out, "categories", codes);
}

template <bool typed>
void RegTree::LoadCategoricalSplit(Json const& in) {
  std::vector<uint8_t> types;
  std::vector<int32_t> nodes, codes;
  std::vector<int64_t> starts, sizes;
  Read(in, "split_type", &types);
  Read(in, "categories_nodes", &nodes);
  Read(in, "categories_segments", &starts);
  Read(in, "categories_sizes", &sizes);
  Read(in, "categories", &codes);
  CHECK_EQ(types.size(), NumNodes());
  CHECK_EQ(nodes.size(), starts.size());
  CHECK_EQ(nodes.size(), sizes.size());
  auto& words = split_categories_.HostVector();
  for (std::size_t i = 0; i < nodes.size(); ++i) {
    CHECK_EQ(types.at(nodes[i]), static_cast<uint8_t>(FeatureType::kCategorical));
    CHECK_GE(starts[i], 0);
    CHECK_GT(sizes[i], 0);
    CHECK_LE(starts[i], codes.size());
    CHECK_LE(sizes[i], codes.size() - starts[i]);
    auto input = common::Span<int32_t const>{codes}.subspan(starts[i], sizes[i]);
    auto count = xgn_tree_words(TREE_SLICE(input), nullptr, 0);
    CHECK_GT(count, 0);
    auto offset = words.size();
    words.resize(offset + count);
    CHECK_EQ(xgn_tree_words(TREE_SLICE(input), words.data() + offset, count), count);
    split_types_.HostVector()[nodes[i]] = FeatureType::kCategorical;
    split_categories_segments_.HostVector()[nodes[i]] = {offset, count};
  }
}

void RegTree::SaveModel(Json* out) const {
  if (!IsA<Object>(*out)) *out = Object{};
  param_.ToJson(&(*out)["tree_param"]);
  SaveCategoricalSplit(out);
  if (IsMultiTarget()) return p_mt_tree_->SaveModel(out);
  auto n = NumNodes();
  std::vector<int32_t> left(n), right(n), parents(n);
  std::vector<uint32_t> feature(n);
  std::vector<uint8_t> missing(n);
  std::vector<float> split(n), cover(n), gain(n), weight(n);
  for (bst_node_t i = 0; i < n; ++i) {
    auto const& node = nodes_.ConstHostVector()[i];
    auto const& stat = stats_.ConstHostVector()[i];
    left[i] = node.LeftChild();
    right[i] = node.RightChild();
    parents[i] = node.Parent();
    feature[i] = node.SplitIndex();
    missing[i] = node.DefaultLeft();
    split[i] = node.SplitCond();
    cover[i] = stat.sum_hess;
    gain[i] = stat.loss_chg;
    weight[i] = stat.base_weight;
  }
  Write(out, "left_children", left);
  Write(out, "right_children", right);
  Write(out, "parents", parents);
  Write(out, "split_indices", feature, NumFeatures() > INT32_MAX);
  Write(out, "default_left", missing);
  Write(out, "split_conditions", split);
  Write(out, "sum_hessian", cover);
  Write(out, "loss_changes", gain);
  Write(out, "base_weights", weight);
}

void RegTree::LoadModel(Json const& in) {
  param_.FromJson(in["tree_param"]);
  auto n = NumNodes();
  split_types_.HostVector().assign(n, FeatureType::kNumerical);
  split_categories_segments_.HostVector().assign(n, {});
  split_categories_.HostVector().clear();
  if (get<Object const>(in).count("split_type")) LoadCategoricalSplit<false>(in);
  deleted_nodes_.clear();
  p_mt_tree_.reset();
  if (NumTargets() > 1) {
    p_mt_tree_ = std::make_unique<MultiTargetTree>(&param_);
    p_mt_tree_->LoadModel(in);
  } else {
    auto read = [&](auto key, auto& data) {
      Read(in, key, &data);
      CHECK_EQ(data.size(), n);
    };
    std::vector<int32_t> left, right, parent;
    std::vector<uint32_t> feature;
    std::vector<uint8_t> missing;
    std::vector<float> split, cover, gain, weight;
    read("left_children", left);
    read("right_children", right);
    read("parents", parent);
    read("split_indices", feature);
    read("default_left", missing);
    read("split_conditions", split);
    read("sum_hessian", cover);
    read("loss_changes", gain);
    read("base_weights", weight);
    auto& nodes = nodes_.HostVector();
    nodes.resize(n);
    stats_.Resize(n);
    for (bst_node_t i = 0; i < n; ++i) {
      nodes[i] = Node{left[i], right[i], parent[i], feature[i], split[i], missing[i] != 0};
      if (i > 0) nodes[i].SetParent(parent[i], left.at(parent[i]) == i);
      if (nodes[i].IsDeleted()) deleted_nodes_.push_back(i);
      Stat(i) = {gain[i], cover[i], weight[i]};
    }
    CHECK_EQ(deleted_nodes_.size(), param_.num_deleted);
  }
  auto shape = Shape(*this);
  CHECK_EQ(shape[n + 1] + shape[n + 2], NumValidNodes());
}

namespace {
struct PackedTree {
  std::vector<xgblood_Node> nodes;
  std::vector<uint32_t> masks{1};
  std::vector<float> values;
  std::size_t width;
  explicit PackedTree(RegTree const& tree)
      : nodes(tree.NumNodes()), width(tree.IsMultiTarget() ? tree.NumTargets() : 0) {
    values.resize(width * nodes.size());
    auto pack = [&](auto view) {
      for (bst_node_t i = 0; i < tree.NumNodes(); ++i) {
        auto& node = nodes[i];
        node.left = view.LeftChild(i);
        node.right = view.IsLeaf(i) ? -1 : view.RightChild(i);
        node.cover = view.SumHess(i);
        node.gain = view.LossChg(i);
        if (view.IsLeaf(i)) {
          if constexpr (std::is_same_v<decltype(view), tree::ScalarTreeView>) {
            node.value = view.LeafValue(i);
          } else {
            auto leaf = view.LeafValue(i);
            for (std::size_t k = 0; k < width; ++k) values[i * width + k] = leaf(k);
          }
          continue;
        }
        node.feature = view.SplitIndex(i);
        node.value = view.SplitCond(i);
        node.default_left = view.DefaultLeft(i);
        if (view.SplitType(i) == FeatureType::kCategorical) {
          auto cats = view.NodeCats(i);
          node.default_left |= masks.size() << 1;
          masks.push_back(cats.size());
          auto start = masks.size();
          masks.insert(masks.end(), cats.begin(), cats.end());
          xgn_tree_reverse(masks.data() + start, cats.size());
        }
      }
    };
    if (width) pack(tree.HostMtView());
    else pack(tree.HostScView());
  }
};
}  // namespace

bool RegTree::Equal(RegTree const& other) const {
  if (NumTargets() != other.NumTargets() || NumNodes() != other.NumNodes() || NumValidNodes() != other.NumValidNodes())
    return false;
  PackedTree a(*this), b(other);
  return a.masks == b.masks &&
         xgn_tree_equal(TREE_SLICE(a.nodes), TREE_SLICE(b.nodes), TREE_SLICE(a.values),
                        TREE_SLICE(b.values), kRtEps);
}

std::string RegTree::DumpModel(FeatureMap const& fmap, bool stats, std::string format) const {
  auto colon = format.find(':');
  std::string style;
  if (colon != std::string::npos) {
    style = format.substr(colon + 1);
    std::replace(style.begin(), style.end(), '\'', '"');
    format.resize(colon);
  }
  CHECK(format == "text" || format == "json" || format == "dot") << "Unknown Model Builder:" << format;
  uint32_t kind = format == "dot" ? 2 : format == "json" ? 1 : 0;
  Json map{Object{}};
  std::vector<Json> names, types;
  static char const* const codes[] = {"i", "q", "int", "float", "c"};
  for (std::size_t i = 0; i < fmap.Size(); ++i) {
    names.emplace_back(String{fmap.Name(i)});
    types.emplace_back(String{codes[fmap.TypeOf(i)]});
  }
  map["feature_names"] = Array{std::move(names)};
  map["feature_types"] = Array{std::move(types)};
  auto text = Json::Dump(map);
  PackedTree tree(*this);
  auto write = [&](std::string& out) {
    return xgn_dump_vector(TREE_SLICE(tree.nodes), 0, reinterpret_cast<uint8_t const*>(text.data()),
                           text.size(), stats, kind, TREE_SLICE(tree.values), tree.width,
                           reinterpret_cast<uint8_t*>(out.data()), out.size(), TREE_SLICE(tree.masks),
                           reinterpret_cast<uint8_t const*>(style.data()), style.size());
  };
  std::string out;
  auto count = write(out);
  CHECK_GT(count, 0) << "Invalid model or feature map";
  out.resize(count);
  CHECK_EQ(write(out), count);
  return out;
}
#undef TREE_SLICE
}  // namespace xgboost
