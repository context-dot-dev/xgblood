#include <xgboost/context.h>
#include <xgboost/c_api.h>
#include <xgboost/json.h>
#include <xgboost/tree_updater.h>

#include "src/tree/param.h"
#include "src/tree/tree_view.h"
#include "xgb.h"
#ifdef XGBOOST_USE_CUDA
#include "../cuda/private.h"
#endif

namespace xgboost {
namespace {
using Node = xgblood_Node;
using Params = xgblood_Params;

Params Options(tree::TrainParam const& source, std::size_t forest, bool modify) {
  Params options{};
  options.depth = !modify && !source.max_depth ? 63 : source.max_depth;
  options.max_bins = source.max_bin;
  options.eta = source.learning_rate / forest;
  options.lambda = source.reg_lambda;
  options.alpha = source.reg_alpha;
  options.gamma = source.min_split_loss;
  options.child = source.min_child_weight;
  options.delta = source.max_delta_step;
  options.max_leaves = source.max_leaves;
  options.subsample = source.subsample;
  options.by_tree = source.colsample_bytree;
  options.by_level = source.colsample_bylevel;
  options.by_node = source.colsample_bynode;
  options.max_cat_to_onehot = source.max_cat_to_onehot;
  options.max_cat_threshold = source.max_cat_threshold;
  options.sampling_method = source.sampling_method;
  options.lossguide = source.grow_policy;
  return options;
}

void ReadTree(RegTree& tree, std::vector<Node>* nodes, std::vector<uint32_t>* masks) {
  CHECK(!tree.IsMultiTarget());
  auto view = tree.HostScView();
  for (bst_node_t i = 0; i < tree.NumNodes(); ++i) {
    auto const& node = tree[i];
    auto const& stat = tree.Stat(i);
    Node& out = nodes->at(i);
    out = {node.IsDeleted() ? -1 : 0, -1, -1, 0, 0, stat.sum_hess, stat.loss_chg, stat.base_weight};
    if (node.IsDeleted()) continue;
    if (node.IsLeaf()) {
      out.value = node.LeafValue();
      continue;
    }
    out.feature = node.SplitIndex();
    out.left = node.LeftChild();
    out.right = node.RightChild();
    out.value = node.SplitCond();
    out.default_left = node.DefaultLeft();
    if (view.SplitType(i) == FeatureType::kCategorical) {
      auto bits = view.NodeCats(i);
      out.default_left |= masks->size() << 1;
      masks->push_back(bits.size());
      auto first = masks->size();
      masks->insert(masks->end(), bits.begin(), bits.end());
      xgn_tree_reverse(masks->data() + first, bits.size());
    }
  }
}

void Modify(RegTree* tree, std::vector<Node> const& nodes) {
  for (bst_node_t i = tree->NumNodes() - 1; i >= 0; --i) {
    auto const& node = nodes[i];
    if ((*tree)[i].IsDeleted()) continue;
    auto& stat = tree->Stat(i);
    stat.sum_hess = node.cover;
    stat.base_weight = node.weight;
    stat.loss_chg = node.gain;
    if (node.left == -1) {
      if ((*tree)[i].IsLeaf()) (*tree)[i].SetLeaf(node.value);
      else tree->ChangeToLeaf(i, node.value);
    }
  }
}

void Build(Context const* ctx, RegTree* tree, std::vector<Node> const& nodes,
           std::vector<uint32_t> const& masks, std::vector<float> const& values,
           std::size_t width, std::vector<float> const& leaves, float rate) {
  auto vector_stat = [&](int i) {
    return tree::ExpandNodeStat<common::Span<float const>>{
        {values.data() + i * width, width}, nodes[i].cover};
  };
  auto scalar_stat = [&](int i) {
    return tree::ExpandNodeStat<float>{nodes[i].weight, nodes[i].cover};
  };
  if (tree->IsMultiTarget()) tree->SetRoot(linalg::MakeVec(values.data(), width), nodes[0].cover);
  else tree->SetRoot(nodes[0].weight, nodes[0].cover);
  std::vector<bst_node_t> parents(nodes.size() / 2);
  for (bst_node_t i = 0; i < static_cast<bst_node_t>(nodes.size()); ++i)
    if (nodes[i].left != -1) parents.at(nodes[i].left / 2) = i;
  for (auto i : parents) {
    auto const& n = nodes[i];
    tree::SplitInfo split{i, static_cast<bst_feature_t>(n.feature), n.value, bool(n.default_left & 1)};
    std::vector<uint32_t> bits;
    if (auto pos = n.default_left >> 1) {
      auto first = masks.begin() + pos + 1;
      bits.assign(first, first + masks.at(pos));
      xgn_tree_reverse(bits.data(), bits.size());
      split.categories = common::Span<uint32_t const>{bits};
    }
    if (tree->IsMultiTarget()) {
      tree->Expand(ctx, {{split, vector_stat(i), vector_stat(n.left), vector_stat(n.right), n.gain}});
    } else {
      tree->Expand({split, scalar_stat(i), scalar_stat(n.left), scalar_stat(n.right), n.gain});
    }
  }
  if (leaves.empty()) return tree->FinalizeLeaves(rate);
  std::vector<bst_node_t> ids;
  std::vector<float> weights;
  for (std::size_t i = 0; i < nodes.size(); ++i) {
    if (nodes[i].left != -1) continue;
    auto first = leaves.begin() + i * tree->NumTargets();
    ids.push_back(i);
    weights.insert(weights.end(), first, first + tree->NumTargets());
  }
  tree->FinalizeLeaves(ids, weights, rate);
}

// The single-machine growing kernels consume a global, rank-ordered row stream.
// Return each worker's row offset so that only its local positions are exported.
std::size_t Gather(std::vector<float>* data) {
  std::vector<float> all;
  auto rank = XGCommunicatorGetRank();
  std::size_t offset = 0;
  for (int root = 0; root < XGCommunicatorGetWorldSize(); ++root) {
    std::size_t count = data->size(), start = all.size();
    CHECK_EQ(XGCommunicatorBroadcast(&count, sizeof(count), root), 0) << XGBGetLastError();
    CHECK_LE(count, all.max_size() - start);
    all.resize(start + count);
    if (rank == root) {
      offset = start;
      std::copy(data->begin(), data->end(), all.begin() + start);
    }
    if (count)
      CHECK_EQ(XGCommunicatorBroadcast(all.data() + start, count * sizeof(float), root), 0)
          << XGBGetLastError();
  }
  data->swap(all);
  return offset;
}

class BloodUpdater final : public TreeUpdater {
  std::string name_;
  uint32_t kind_;
#ifdef XGBOOST_USE_SYCL
  tree::TrainParam train_;
  bool single_precision_{false};
#endif
  std::string direction_{"learn"}, dense_{"1"};

 public:
  BloodUpdater(std::string name, Context const* ctx, uint32_t kind)
      : TreeUpdater(ctx), name_(std::move(name)), kind_(kind) {}
  char const* Name() const override {
#ifdef XGBOOST_USE_SYCL
    if (name_ == "grow_quantile_histmaker_sycl") return "grow_quantile_histmaker_sycl";
#endif
    return name_.c_str();
  }
  bool CanModifyTree() const override { return kind_ == 4 || kind_ == 5; }
  std::set<std::string> Configure(Args const& args) override {
    std::set<std::string> used;
#ifdef XGBOOST_USE_SYCL
    if (name_ == "grow_quantile_histmaker_sycl") {
      used = UpdateAndGetUsedParameters(&train_, args);
      for (auto const& [key, value] : args) {
        if (key != "single_precision_histogram") continue;
        CHECK(value == "1" || value == "true" || value == "0" || value == "false");
        single_precision_ = value == "1" || value == "true";
        used.insert(key);
      }
      return used;
    }
#endif
    if (kind_ != 3) return used;
    for (auto const& [key, value] : args) {
      if (key == "default_direction") {
        CHECK(value == "learn" || value == "left" || value == "right");
        direction_ = value;
      } else if (key == "opt_dense_col") {
        std::size_t end;
        auto threshold = std::stof(value, &end);
        CHECK(end == value.size() && threshold >= 0 && threshold <= 1);
        dense_ = value;
      } else continue;
      used.insert(key);
    }
    return used;
  }
  void SaveConfig(Json* out) const override {
    *out = Object{};
#ifdef XGBOOST_USE_SYCL
    if (name_ == "grow_quantile_histmaker_sycl") {
      (*out)["train_param"] = ToJson(train_);
      auto& sycl = (*out)["sycl_hist_train_param"];
      sycl = Object{};
      sycl["single_precision_histogram"] = String{single_precision_ ? "1" : "0"};
      return;
    }
#endif
    (*out)["name"] = String{name_};
    if (kind_ == 1 || kind_ == 2) (*out)["hist_train_param"] = Object{};
    if (kind_ != 3) return;
    auto& param = (*out)["colmaker_train_param"];
    param = Object{};
    param["default_direction"] = String{direction_};
    param["opt_dense_col"] = String{dense_};
  }
  void LoadConfig(Json const& in) override {
#ifdef XGBOOST_USE_SYCL
    if (name_ == "grow_quantile_histmaker_sycl") {
      FromJson(in["train_param"], &train_);
      single_precision_ = get<String const>(in["sycl_hist_train_param"]["single_precision_histogram"]) == "1";
      return;
    }
#endif
    if (kind_ != 3) return;
    Args args;
    for (auto const& [key, value] : get<Object const>(in["colmaker_train_param"]))
      args.emplace_back(key, get<String const>(value));
    Configure(args);
  }

  void Update(tree::TrainParam const* param, GradientContainer* gradients, DMatrix* matrix,
              common::Span<HostDeviceVector<bst_node_t>> positions,
              std::vector<RegTree*> const& trees) override {
    CHECK(ctx_->IsCPU() || ctx_->IsCUDA() || ctx_->IsSycl());
    bool projected = gradients->HasValueGrad();
    if (projected) {
      CHECK_EQ(kind_, 1) << "Projected gradients require the histogram updater";
      CHECK(!param->HasMonotone()) << "Monotonic constraints require full split gradients";
    }
    CHECK(!trees.empty());
    CHECK_EQ(positions.size(), trees.size());
    auto const& info = matrix->Info();
    std::size_t rows = info.num_row_, cols = info.num_col_;
    std::size_t local_rows = rows, first_row = 0;
    CHECK_GE(cols, 1);
    CHECK_LE(rows, SIZE_MAX / cols);
    std::vector<float> x(rows * cols);
    for (auto const& page : matrix->GetBatches<SparsePage>(ctx_)) {
      auto const& ptr = page.offset.ConstHostVector();
      auto const& entries = page.data.ConstHostVector();
      if (!page.Size()) continue;
      CHECK_LE(page.base_rowid + page.Size(), rows);
      CHECK(xgn_tree_page(ptr.data(), ptr.size(),
                          reinterpret_cast<xgblood_PageEntry const*>(entries.data()), entries.size(),
                          x.data() + page.base_rowid * cols, page.Size() * cols));
    }
    auto gpair = gradients->gpair.HostView();
    std::vector<float> grad, hess, full;
    grad.reserve(gpair.Size());
    hess.reserve(gpair.Size());
    for (std::size_t i = 0; i < gpair.Shape(0); ++i) {
      for (std::size_t k = 0; k < gpair.Shape(1); ++k) {
        grad.push_back(gpair(i, k).GetGrad());
        hess.push_back(gpair(i, k).GetHess());
      }
    }
    if (projected) {
      auto values = gradients->value_gpair.HostView();
      CHECK_EQ(values.Shape(0), local_rows);
      CHECK_GT(gpair.Shape(1), 0);
      CHECK_LT(gpair.Shape(1), values.Shape(1));
      full.reserve(2 * values.Size());
      for (std::size_t i = 0; i < local_rows; ++i) {
        for (std::size_t k = 0; k < values.Shape(1); ++k) {
          full.push_back(values(i, k).GetGrad());
          full.push_back(values(i, k).GetHess());
        }
      }
    }
    auto options = Options(*param, trees.size(), CanModifyTree());
    auto weights = info.weights_.ConstHostVector();
    if (XGCommunicatorGetWorldSize() > 1) {
      first_row = Gather(&x) / cols;
      Gather(&grad);
      Gather(&hess);
      if (projected) Gather(&full);
      Gather(&weights);
      rows = x.size() / cols;
    }
    CHECK_GT(rows, 0);
    auto const& fw = info.feature_weights.ConstHostVector();
    auto directions = param->monotone_constraints;
    if (!directions.empty()) directions.resize(cols);
    std::vector<uint64_t> interactions;
    if (!param->interaction_constraints.empty()) {
      std::vector<std::vector<bst_feature_t>> groups;
      ParseInteractionConstraint(param->interaction_constraints, &groups);
      CHECK_LE(groups.size(), 64);
      interactions.resize(cols);
      for (std::size_t j = 0; j < groups.size(); ++j)
        for (auto f : groups[j]) interactions.at(f) |= uint64_t{1} << j;
    }
    std::vector<uint32_t> categories;
    auto const& types = info.feature_types.ConstHostVector();
    if (!CanModifyTree() && std::count(types.begin(), types.end(), FeatureType::kCategorical)) {
      CHECK_EQ(types.size(), cols);
      for (auto t : types) categories.push_back(t == FeatureType::kCategorical);
    }
    std::size_t max_cat = 0;
    if (!categories.empty()) {
      max_cat = xgn_category_sizes(x.data(), x.size(), categories.data(), categories.size());
      CHECK_NE(max_cat, 0);
    }
    std::size_t leaves = std::min(rows, std::size_t{1} << std::min(63u, options.depth));
    if (options.max_leaves) leaves = std::min<std::size_t>(leaves, options.max_leaves);
    for (std::size_t t = 0; t < trees.size(); ++t) {
      auto tree = trees[t];
      std::size_t cap = CanModifyTree() ? tree->NumNodes() : 2 * leaves - 1;
      CHECK_LE(cap, INT32_MAX);
      if (!CanModifyTree()) {
        CHECK_EQ(tree->NumNodes(), 1);
        CHECK_EQ(projected ? gradients->value_gpair.Shape(1) : gpair.Shape(1), tree->NumTargets());
        CHECK_EQ(gpair.Shape(0), local_rows);
      }
      std::vector<Node> nodes(cap);
      std::vector<uint32_t> masks(1, 1);
      if (max_cat) masks.resize(1 + (leaves - 1) * (1 + (max_cat + 31) / 32));
      if (CanModifyTree()) ReadTree(*tree, &nodes, &masks);
      std::vector<float> values(tree->IsMultiTarget() ? cap * gpair.Shape(1) : 0);
      std::vector<float> leaf_weights(projected ? cap * tree->NumTargets() : 0);
      std::vector<bst_node_t> pos(rows);
      options.seed = ctx_->Rng()();
      if (XGCommunicatorGetWorldSize() > 1)
        CHECK_EQ(XGCommunicatorBroadcast(&options.seed, sizeof(options.seed), 0), 0);
      uint32_t direction = direction_ == "left" ? 1 : direction_ == "right" ? 2 : 0;
      auto update = [&]() { return xgn_tree_update(kind_, direction, std::stof(dense_), x.data(), x.size(), grad.data(), grad.size(), hess.data(),
                                   hess.size(), weights.data(), weights.size(), fw.data(), fw.size(),
                                   &options, directions.data(), directions.size(), interactions.data(),
                                   interactions.size(), categories.data(), categories.size(),
                                   masks.data(), masks.size(), nodes.data(), nodes.size(),
                                   values.data(), values.size(), pos.data(), pos.size(),
                                   full.data(), full.size(), leaf_weights.data(), leaf_weights.size(),
                                   param->refresh_leaf); };
      uint64_t count;
#ifdef XGBOOST_USE_CUDA
      if (ctx_->IsCUDA()) {
        auto call = [](void* p) { return (*static_cast<decltype(update)*>(p))(); };
        CHECK_EQ(xgblood_cuda_update(ctx_->Ordinal(), call, &update, &count), 0) << XGBGetLastError();
      } else
#endif
      count = update();
      CHECK_GT(count, 0) << "Blood updater failed for " << name_;
      auto first = pos.begin() + first_row;
      positions[t].SetDevice(ctx_->Device());
      positions[t].HostVector().assign(first, first + local_rows);
      nodes.resize(count);
      if (CanModifyTree()) Modify(tree, nodes);
      else Build(ctx_, tree, nodes, masks, values, gpair.Shape(1), leaf_weights, options.eta);
    }
  }
};
}  // namespace

TreeUpdater* TreeUpdater::Create(std::string const& name, Context const* ctx, ObjInfo const*) {
  auto kind = xgn_updater_kind(reinterpret_cast<uint8_t const*>(name.data()), name.size());
#ifdef XGBOOST_USE_CUDA
  if (ctx->IsCUDA() && name == "grow_gpu_hist") kind = 1;
  if (ctx->IsCUDA() && name == "grow_gpu_approx") kind = 2;
#endif
#ifdef XGBOOST_USE_SYCL
  if (ctx->IsSycl() && name == "grow_quantile_histmaker_sycl") kind = 1;
#endif
  CHECK_NE(kind, 0) << "Unknown tree updater " << name;
  return new BloodUpdater(name, ctx, kind);
}
}  // namespace xgboost
