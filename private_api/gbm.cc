#include <xgboost/context.h>
#include <xgboost/data.h>
#include <xgboost/gradient.h>
#include <xgboost/learner.h>

#include <random>
#include <sstream>
#include "xgb.h"
#include "src/gbm/gbtree.h"
#include "src/gbm/random_projection.h"
#include "src/common/kernel.h"

namespace xgboost::gbm {
GradientBooster* MakeLinear(Context const*, LearnerModelState const*);
DMLC_REGISTER_PARAMETER(GBTreeModelParam);
DMLC_REGISTER_PARAMETER(GBTreeTrainParam);
DMLC_REGISTER_PARAMETER(DartTrainParam);

std::set<std::string> GBTree::Configure(Args const& args) {
  auto used = model_.Configure(args);
  used.merge(UpdateAndGetUsedParameters(&tparam_, args));
  used.merge(UpdateAndGetUsedParameters(&tree_param_, args));
  used.merge(UpdateAndGetUsedParameters(&dparam_, args));
  for (auto const& [name, value] : args) {
    if (name == "updater") {
      specified_updater_ = true;
      tparam_.updater_seq = value;
    }
  }
  if (!specified_updater_) {
    switch (tparam_.tree_method) {
      case TreeMethod::kApprox:
        tparam_.updater_seq = ctx_->IsCUDA() ? "grow_gpu_approx" : "grow_histmaker";
        break;
      case TreeMethod::kExact:
        tparam_.updater_seq = "grow_colmaker,prune";
        break;
      default:
        tparam_.updater_seq = ctx_->IsCUDA() ? "grow_gpu_hist" : "grow_quantile_histmaker";
    }
  }
  std::istringstream names{tparam_.updater_seq};
  updaters_.clear();
  for (std::string name; std::getline(names, name, ',');) {
    updaters_.emplace_back(TreeUpdater::Create(name, ctx_, &model_.learner_model_state->task));
    used.merge(updaters_.back()->Configure(args));
  }
  return used;
}

void GBTree::DoBoost(std::shared_ptr<DMatrix> matrix, GradientContainer* gradients,
                     ObjFunction const*) {
  CHECK(!updaters_.empty());
  auto state = model_.learner_model_state;
  auto groups = state->IsVectorLeaf() ? 1u : state->OutputLength();
  auto width = state->IsVectorLeaf() ? state->OutputLength() : 1u;
  auto n = matrix->Info().num_row_;
  CHECK_EQ(gradients->gpair.Size(), n * groups * width);
  auto components = static_cast<bst_target_t>(tree_param_.multi_projection_ratio * width);
  if (tree_param_.multi_projection_ratio < 1.0f) {
    CHECK(state->IsVectorLeaf()) << "multi_projection_ratio requires multi_strategy=multi_output_tree.";
    CHECK(ctx_->IsCPU() || ctx_->IsCUDA());
    CHECK_EQ(tparam_.updater_seq, ctx_->IsCUDA() ? "grow_gpu_hist" : "grow_quantile_histmaker")
        << "multi_projection_ratio requires the hist tree method.";
    CHECK(!tree_param_.HasMonotone()) << "Monotonic constraints are not supported with projected gradients.";
    CHECK_GT(components, 0) << "multi_projection_ratio must retain at least one target.";
    CHECK_EQ(gradients->gpair.Shape(1), width);
  }
  TreesOneIter trees(groups);
  for (unsigned group = 0; group < groups; ++group) {
    GradientContainer column;
    auto* selected = gradients;
    if (components < width) {
      auto basis = MakeRandomProjection(ctx_, width, components);
      column.gpair = linalg::Empty<GradientPair>(ctx_, n, components);
      common::DispatchKernel<ProjectGradientKernel>(
          ctx_, std::as_const(gradients->gpair).View(ctx_->Device()),
          std::as_const(basis).View(ctx_->Device()), column.gpair.View(ctx_->Device()));
      column.value_gpair = std::move(gradients->gpair);
      selected = &column;
    } else if (groups > 1) {
      column.gpair.Reshape(n, 1);
      auto in = gradients->gpair.HostView();
      auto out = column.gpair.HostView();
      for (bst_idx_t r = 0; r < n; ++r) out(r, 0) = in(r, group);
      selected = &column;
    }
    struct RestoreInput {
      GradientContainer& input;
      GradientContainer& projected;
      ~RestoreInput() {
        if (projected.HasValueGrad()) input.gpair = std::move(projected.value_gpair);
      }
    } restore{*gradients, column};
    std::vector<RegTree*> pointers;
    for (int j = 0; j < model_.param.num_parallel_tree; ++j) {
      trees[group].push_back(std::make_unique<RegTree>(width, state->num_feature));
      pointers.push_back(trees[group].back().get());
    }
    node_position_.resize(pointers.size());
    for (auto& updater : updaters_)
      updater->Update(&tree_param_, selected, matrix.get(), common::Span{node_position_}, pointers);
  }
  CommitModel(std::move(trees));
  if (!model_.TreeWeights()) {
    auto cache = prediction_cache_.Cache(matrix, ctx_->Device());
    PredictBatch(matrix, &cache->predictions, false, 0, 0);
  }
}

std::vector<float> GBTree::DropTrees(bool training) {
  auto& weights = model_.weight_drop;
  if (!training || model_.trees.empty() || (weights.empty() && !dparam_.HasDropout())) return {};
  idx_drop_.clear();
  weights.resize(model_.trees.size(), 1.0f);
  auto& rng = ctx_->Rng();
  std::uniform_real_distribution<double> uniform;
  if (dparam_.skip_drop > 0 && uniform(rng) < dparam_.skip_drop) return {};
  bool weighted = dparam_.sample_type == DartSampleType::kWeighted;
  std::vector<double> draws(weights.size());
  for (auto& draw : draws) draw = uniform(rng);
  idx_drop_.resize(weights.size());
  idx_drop_.resize(xgn_dropout_indices(weights.data(), weights.size(), draws.data(), draws.size(),
                                       dparam_.rate_drop, weighted, idx_drop_.data(), idx_drop_.size()));
  if (idx_drop_.empty() && dparam_.one_drop) {
    idx_drop_.push_back(weighted ? std::discrete_distribution<size_t>(weights.begin(), weights.end())(rng)
                                 : std::uniform_int_distribution<size_t>(0, weights.size() - 1)(rng));
  }
  if (idx_drop_.empty()) return {};
  auto masked = weights;
  for (auto i : idx_drop_) masked.at(i) = 0;
  return masked;
}

size_t GBTree::NormalizeTrees(size_t added) {
  auto& weights = model_.weight_drop;
  auto count = idx_drop_.size();
  weights.resize(weights.size() + added);
  CHECK(xgn_normalize_trees(weights.data(), weights.size(), idx_drop_.data(), count, added,
                            tree_param_.learning_rate, dparam_.normalize_type == 1));
  idx_drop_.clear();
  return count;
}

void GBTree::CommitModel(TreesOneIter&& trees) {
  bool track = !model_.weight_drop.empty() || dparam_.HasDropout();
  if (track) model_.weight_drop.resize(model_.trees.size(), 1.0f);
  auto added = model_.CommitModel(std::move(trees));
  if (track) (void)NormalizeTrees(added);
}

void GBTree::SaveConfig(Json* out) const {
  (*out)["name"] = String{"gbtree"};
  (*out)["gbtree_train_param"] = ToJson(tparam_);
  (*out)["gbtree_model_param"] = ToJson(model_.param);
  (*out)["tree_train_param"] = ToJson(tree_param_);
  (*out)["dart_train_param"] = ToJson(dparam_);
  (*out)["specified_updater"] = Boolean{specified_updater_};
  (*out)["updater"] = Array{};
  for (auto const& updater : updaters_) {
    Json cfg{Object{}};
    updater->SaveConfig(&cfg);
    get<Array>((*out)["updater"]).push_back(std::move(cfg));
  }
}

void GBTree::LoadConfig(Json const& in) {
  auto const& cfg = get<String const>(in["name"]) == "dart" ? in["gbtree"] : in;
  FromJson(cfg["gbtree_train_param"], &tparam_);
  FromJson(cfg["tree_train_param"], &tree_param_);
  if (get<Object const>(in).count("dart_train_param")) FromJson(in["dart_train_param"], &dparam_);
  specified_updater_ = get<Boolean const>(cfg["specified_updater"]);
  updaters_.clear();
  for (auto const& update : get<Array const>(cfg["updater"])) {
    updaters_.emplace_back(TreeUpdater::Create(get<String const>(update["name"]), ctx_,
                                             &model_.learner_model_state->task));
    updaters_.back()->LoadConfig(update);
  }
}

void GBTree::SaveModel(Json* out) const {
  (*out)["name"] = String{"gbtree"};
  (*out)["model"] = Object{};
  model_.SaveModel(&(*out)["model"]);
}

void GBTree::LoadModel(Json const& in) {
  auto const& name = get<String const>(in["name"]);
  CHECK(name == "gbtree" || name == "dart");
  auto const& source = name == "dart" ? in["gbtree"] : in;
  model_.LoadModel(source["model"]);
  if (get<Object const>(in).count("weight_drop")) {
    model_.weight_drop.clear();
    for (auto const& value : get<Array const>(in["weight_drop"]))
      model_.weight_drop.push_back(get<Number const>(value));
  }
  CHECK_LE(model_.weight_drop.size(), model_.trees.size());
}

void GBTree::Slice(bst_layer_t begin, bst_layer_t end, bst_layer_t step,
                   GradientBooster* output, bool* out_of_bound) const {
  if (!end) end = BoostedRounds();
  CHECK_GT(step, 0);
  *out_of_bound = end > BoostedRounds() || begin >= end;
  if (*out_of_bound) return;
  auto& dest = dynamic_cast<GBTree&>(*output);
  dest.model_.param.num_parallel_tree = model_.param.num_parallel_tree;
  for (auto round = begin; round < end; round += step) {
    auto [lo, hi] = detail::LayerToTree(model_, round, round + 1);
    TreesOneIter iter(model_.learner_model_state->IsVectorLeaf() ? 1 : model_.learner_model_state->OutputLength());
    for (auto i = lo; i < hi; ++i) {
      Json tree{Object{}};
      model_.trees[i]->SaveModel(&tree);
      auto copy = std::make_unique<RegTree>();
      copy->LoadModel(tree);
      iter.at(model_.tree_info.ConstHostVector().at(i)).emplace_back(std::move(copy));
      if (model_.TreeWeights()) dest.model_.weight_drop.push_back(model_.weight_drop.at(i));
    }
    dest.model_.CommitModel(std::move(iter));
  }
}

std::vector<bst_ulong> GBTree::PredictBatch(std::shared_ptr<DMatrix> matrix,
                                            HostDeviceVector<float>* out, bool training,
                                            bst_layer_t begin, bst_layer_t end) {
  auto cache = prediction_cache_.Cache(matrix, ctx_->Device());
  if (end == 0) end = BoostedRounds();
  CHECK_LE(begin, end);
  CHECK_LE(end, BoostedRounds());
  auto dropped = DropTrees(training);
  bool reusable = !begin && !model_.TreeWeights() && !training;
  if (!reusable || cache->version > end) cache->version = 0;
  if (!cache->version) predictor::InitOutPredictions(ctx_, matrix->Info(), &cache->predictions, model_);
  auto [first, last] = detail::LayerToTree(model_, cache->version ? cache->version : begin, end);
  if (last > first)
    common::DispatchKernel<predictor::PredictBatchKernel>(ctx_, matrix.get(), &cache->predictions,
                                                         model_, first, last, dropped.empty() ? model_.TreeWeights() : &dropped);
  cache->version = reusable ? end : 0;
  if (out != &cache->predictions) out->HostVector() = cache->predictions.ConstHostVector();
  return {matrix->Info().num_row_, model_.learner_model_state->OutputLength()};
}

std::vector<bst_ulong> GBTree::InplacePredict(std::shared_ptr<DMatrix> matrix, float missing,
                                              HostDeviceVector<float>* out, bst_layer_t begin,
                                              bst_layer_t end) const {
  auto [first, last] = detail::LayerToTree(model_, begin, end);
  CHECK(common::DispatchKernel<predictor::InplacePredictKernel>(ctx_, matrix, model_, missing,
                                                               out, first, last));
  return {matrix->Info().num_row_, model_.learner_model_state->OutputLength()};
}
}  // namespace xgboost::gbm

namespace xgboost {
GradientBooster* GradientBooster::Create(std::string const& name, Context const* ctx,
                                        LearnerModelState const* state) {
  if (name == "gblinear") return gbm::MakeLinear(ctx, state);
  CHECK(name == "gbtree" || name == "dart") << "Unknown booster " << name;
  return new gbm::GBTree(state, ctx);
}
}  // namespace xgboost
