#include <xgboost/gbm.h>
#include <xgboost/gradient.h>
#include <xgboost/linear_updater.h>

#include "src/common/random.h"
#include "src/gbm/gblinear_model.h"
#include "src/linear/param.h"
#include "xgb.h"

namespace xgboost {
namespace linear {
DMLC_REGISTER_PARAMETER(LinearTrainParam);
}

namespace {
std::vector<float> Dense(Context const* ctx, DMatrix* data, size_t cols) {
  auto rows = data->Info().num_row_;
  CHECK_GT(cols, 0u);
  CHECK_LE(data->Info().num_col_, cols);
  CHECK_LE(rows, SIZE_MAX / cols);
  std::vector<float> x(rows * cols);
  for (auto const& page : data->GetBatches<SparsePage>(ctx)) {
    if (!page.Size()) continue;
    CHECK_LE(page.base_rowid + page.Size(), rows);
    auto const& offsets = page.offset.ConstHostVector();
    auto const& entries = page.data.ConstHostVector();
    CHECK(xgn_tree_page(offsets.data(), offsets.size(),
                        reinterpret_cast<xgblood_PageEntry const*>(entries.data()), entries.size(),
                        x.data() + page.base_rowid * cols, page.Size() * cols));
  }
  return x;
}

class CoordinateUpdater final : public LinearUpdater {
  linear::LinearTrainParam param;
  bool shotgun;
  size_t top = 0;

 public:
  CoordinateUpdater(Context const* ctx, bool shotgun) : shotgun{shotgun} { ctx_ = ctx; }
  std::set<std::string> Configure(Args const& args) override {
    auto used = UpdateAndGetUsedParameters(&param, args);
    CHECK(!shotgun || param.feature_selector <= linear::kShuffle)
        << "Unsupported feature selector for shotgun updater.";
    for (auto const& [key, value] : args) {
      if (!shotgun && key == "top_k") {
        auto k = std::stoi(value);
        CHECK_GE(k, 0);
        top = k;
        used.insert(key);
      }
    }
    return used;
  }
  void SaveConfig(Json* out) const override {
    (*out)["linear_train_param"] = ToJson(param);
    if (!shotgun) {
      (*out)["coordinate_param"] = Object{};
      (*out)["coordinate_param"]["top_k"] = String{std::to_string(top)};
    }
  }
  void LoadConfig(Json const& in) override {
    FromJson(in["linear_train_param"], &param);
    if (!shotgun) top = std::stoul(get<String const>(in["coordinate_param"]["top_k"]));
  }
  void Update(linalg::Matrix<GradientPair>* gradients, DMatrix* data, gbm::GBLinearModel* model,
              double total) override {
    auto cols = model->learner_model_state->num_feature;
    model->LazyInitModel();
    auto x = Dense(ctx_, data, cols);
    std::vector<uint32_t> order(cols);
    std::iota(order.begin(), order.end(), 0);
    auto sel = param.feature_selector;
    if (sel == linear::kShuffle) std::shuffle(order.begin(), order.end(), ctx_->Rng());
    if (sel == linear::kRandom)
      for (auto& f : order) f = ctx_->Rng()() % cols;
    xgblood_Params p{};
    p.eta = param.learning_rate;
    p.alpha = param.reg_alpha;
    p.lambda = param.reg_lambda;
    auto pairs = gradients->HostView().Values();
    std::vector<float> gh;
    gh.reserve(2 * pairs.size());
    for (auto pair : pairs) {
      gh.push_back(pair.GetGrad());
      gh.push_back(pair.GetHess());
    }
    CHECK(xgn_linear_update(x.data(), x.size(), gh.data(), gh.size(), model->weight.data(),
                            model->weight.size(), &p, order.data(), order.size(),
                            sel == linear::kGreedy ? 1 : sel == linear::kThrifty ? 2 : 0, top, total));
    for (size_t i = 0; i < pairs.size(); ++i) pairs[i] = GradientPair{gh[2*i], gh[2*i+1]};
  }
};
}  // namespace

LinearUpdater* LinearUpdater::Create(std::string const& name, Context const* ctx) {
#ifdef XGBOOST_USE_CUDA
  if (name == "gpu_coord_descent") return new CoordinateUpdater(ctx, false);
#endif
  CHECK(name == "shotgun" || name == "coord_descent") << "Unknown linear updater " << name;
  return new CoordinateUpdater(ctx, name == "shotgun");
}

namespace gbm {
void GBLinearModel::SaveModel(Json* out) const {
  F32Array values{weight.size()};
  std::copy(weight.begin(), weight.end(), values.GetArray().begin());
  (*out)["weights"] = std::move(values);
  (*out)["boosted_rounds"] = Integer{num_boosted_rounds};
}

void GBLinearModel::LoadModel(Json const& in) {
  auto const& values = in["weights"];
  weight.clear();
  if (IsA<F32Array>(values)) {
    auto const& array = get<F32Array const>(values);
    weight.assign(array.begin(), array.end());
  } else {
    for (auto const& value : get<Array const>(values)) weight.push_back(get<Number const>(value));
  }
  CHECK_EQ(weight.size(), (learner_model_state->num_feature + 1) * learner_model_state->OutputLength());
  num_boosted_rounds = get<Object const>(in).count("boosted_rounds")
                           ? get<Integer const>(in["boosted_rounds"]) : 0;
}
}  // namespace gbm
}  // namespace xgboost

#include "src/predictor/prediction_shape.h"

namespace xgboost::gbm {
namespace {
class Linear final : public GradientBooster {
  GBLinearModel model;
  std::unique_ptr<LinearUpdater> updater;
  std::string name = "shotgun";
  float tolerance = 0;
  std::vector<float> previous;

  std::vector<bst_ulong> Predict(DMatrix* data, HostDeviceVector<float>* output,
                                 bst_layer_t begin, bool contribution) {
    CHECK_EQ(begin, 0);
    model.LazyInitModel();
    auto state = model.learner_model_state;
    auto rows = data->Info().num_row_;
    auto groups = state->OutputLength();
    auto cols = state->num_feature;
    auto x = Dense(ctx_, data, cols);
    auto const& margins = data->Info().base_margin_.Data()->ConstHostVector();
    std::vector<float> base(groups, state->BaseScore(DeviceOrd::CPU())(0));
    output->Resize(rows * groups * (contribution ? cols + 1 : 1));
    CHECK(xgb_linear_predict(x.data(), x.size(), base.data(), groups, margins.data(), margins.size(),
                             model.weight.data(), model.weight.size(), 0, contribution ? 2 : 1,
                             output->HostVector().data(), output->Size()));
    if (contribution) return predictor::ContributionPredictionShape(rows, cols, groups, false);
    return {rows, groups};
  }

 public:
  Linear(Context const* ctx, LearnerModelState const* state) : GradientBooster(ctx), model(state) {}
  std::set<std::string> Configure(Args const& args) override {
    for (auto const& [k, v] : args) {
      if (k == "updater") name = v;
      if (k == "tolerance") tolerance = std::stof(v);
    }
    CHECK_GE(tolerance, 0);
    updater.reset(LinearUpdater::Create(name, ctx_));
    auto used = updater->Configure(args);
    used.insert({"updater", "tolerance"});
    return used;
  }
  int32_t BoostedRounds() const override { return model.num_boosted_rounds; }
  void LoadModel(Json const& in) override {
    model.LoadModel(in["model"]);
    previous.clear();
  }
  void SaveModel(Json* out) const override {
    (*out)["name"] = String{"gblinear"};
    (*out)["model"] = Object{};
    model.SaveModel(&(*out)["model"]);
  }
  void LoadConfig(Json const& in) override {
    auto const& cfg = in["gblinear_train_param"];
    Configure({{"updater", get<String const>(cfg["updater"])},
               {"tolerance", get<String const>(cfg["tolerance"])}});
    updater->LoadConfig(in["updater"]);
  }
  void SaveConfig(Json* out) const override {
    (*out)["name"] = String{"gblinear"};
    (*out)["gblinear_train_param"] = Object{};
    auto& cfg = (*out)["gblinear_train_param"];
    cfg["updater"] = String{name};
    cfg["tolerance"] = String{std::to_string(tolerance)};
    (*out)["updater"] = Object{};
    updater->SaveConfig(&(*out)["updater"]);
  }
  void DoBoost(std::shared_ptr<DMatrix> data, GradientContainer* grad, ObjFunction const*) override {
    CHECK(!data->Info().HasCategorical());
    model.LazyInitModel();
    auto& w = model.weight;
    if (tolerance == 0 || previous.empty() ||
        !xgn_converged(previous.data(), previous.size(), w.data(), w.size(), tolerance)) {
      if (tolerance > 0) previous = w;
      auto const& weights = data->Info().weights_.ConstHostVector();
      double total = weights.empty() ? data->Info().num_row_
                                     : xgn_sum(weights.data(), weights.size());
      updater->Update(&grad->gpair, data.get(), &model, total);
    }
    ++model.num_boosted_rounds;
  }
  std::vector<bst_ulong> PredictBatch(std::shared_ptr<DMatrix> data, HostDeviceVector<float>* out,
                                     bool, bst_layer_t begin, bst_layer_t) override {
    return Predict(data.get(), out, begin, false);
  }
  std::vector<bst_ulong> PredictContribution(DMatrix* data, HostDeviceVector<float>* out,
                                             bst_layer_t begin, bst_layer_t, bool) override {
    return Predict(data, out, begin, true);
  }
  std::vector<bst_ulong> PredictInteractionContributions(DMatrix* data, HostDeviceVector<float>* out,
                                                         bst_layer_t begin, bst_layer_t, bool) override {
    CHECK_EQ(begin, 0);
    auto state = model.learner_model_state;
    auto rows = data->Info().num_row_;
    size_t width = state->num_feature + 1;
    out->HostVector().assign(rows * width * width * state->OutputLength(), 0);
    return predictor::ContributionPredictionShape(rows, state->num_feature, state->OutputLength(), true);
  }
  std::vector<bst_ulong> PredictLeaf(DMatrix*, HostDeviceVector<float>*, bst_layer_t, bst_layer_t,
                                    bool) override {
    LOG(FATAL) << "gblinear does not support prediction of leaf index";
    return {};
  }
  std::vector<std::string> DumpModel(FeatureMap const& fmap, bool stats, std::string fmt) const override {
    return model.DumpModel(fmap, stats, fmt);
  }
  void FeatureScore(std::string const& type, common::Span<int32_t const> trees,
                    std::vector<bst_feature_t>* features, std::vector<float>* scores) const override {
    CHECK_EQ(type, "weight");
    CHECK(trees.empty());
    CHECK(!model.weight.empty());
    features->resize(model.learner_model_state->num_feature);
    std::iota(features->begin(), features->end(), 0);
    scores->assign(model.weight.begin(), model.weight.end() - model.learner_model_state->OutputLength());
  }
};
}  // namespace

GradientBooster* MakeLinear(Context const* ctx, LearnerModelState const* state) {
  return new Linear(ctx, state);
}
}  // namespace xgboost::gbm
