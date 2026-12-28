#include <xgboost/context.h>
#include <xgboost/c_api.h>
#include "src/objective/radix_select.h"
#include <xgboost/data.h>
#include <xgboost/json.h>
#include <xgboost/objective.h>
#include <xgboost/metric.h>
#include <random>
#include <xgboost/task.h>

#include <algorithm>
#include <map>
#include <sstream>
#include <stdexcept>

#include "src/common/param_array.h"
#include "src/tree/fit_stump.h"
#include "xgb.h"

namespace dmlc {
DMLC_REGISTRY_ENABLE(::xgboost::ObjFunctionReg);
}

namespace xgboost {
namespace {
#define VIEW(x) (x).data(), (x).size()

struct Loss {
  unsigned objective;
  unsigned link;
  ObjInfo::Task task;
  char const* metric;
};

std::map<std::string, Loss> const losses{
    {"rank:pairwise", {16, 0, ObjInfo::kRanking, "ndcg@32"}},
    {"rank:ndcg", {17, 0, ObjInfo::kRanking, "ndcg@32"}},
    {"rank:map", {18, 0, ObjInfo::kRanking, "map@32"}},
    {"mylogistic", {1, 1, ObjInfo::kBinary, "logloss"}},
    {"reg:linear", {0, 0, ObjInfo::kRegression, "rmse"}},
    {"reg:squarederror", {0, 0, ObjInfo::kRegression, "rmse"}},
    {"reg:logistic", {1, 1, ObjInfo::kRegression, "rmse"}},
    {"binary:logistic", {1, 1, ObjInfo::kBinary, "logloss"}},
    {"binary:logitraw", {1, 0, ObjInfo::kBinary, "logloss"}},
    {"multi:softmax", {2, 2, ObjInfo::kClassification, "mlogloss"}},
    {"multi:softprob", {2, 2, ObjInfo::kClassification, "mlogloss"}},
    {"count:poisson", {3, 3, ObjInfo::kRegression, "poisson-nloglik"}},
    {"binary:hinge", {4, 4, ObjInfo::kBinary, "error"}},
    {"reg:gamma", {5, 3, ObjInfo::kRegression, "gamma-nloglik"}},
    {"reg:pseudohubererror", {6, 0, ObjInfo::kRegression, "mphe"}},
    {"reg:tweedie", {7, 3, ObjInfo::kRegression, "tweedie-nloglik@1.5"}},
    {"reg:squaredlogerror", {8, 0, ObjInfo::kRegression, "rmsle"}},
    {"reg:squaredlog1perror", {9, 5, ObjInfo::kRegression, "rmsle"}},
    {"reg:absoluteerror", {10, 0, ObjInfo::kRegression, "mae"}},
    {"reg:quantileerror", {11, 7, ObjInfo::kRegression, "quantile"}},
    {"reg:expectileerror", {12, 6, ObjInfo::kRegression, "expectile"}},
    {"reg:normal", {13, 0, ObjInfo::kRegression, "normal-nloglik"}},
    {"survival:aft", {15, 3, ObjInfo::kSurvival, "aft-nloglik"}},
    {"survival:cox", {14, 3, ObjInfo::kSurvival, "cox-nloglik"}},
};

class Objective final : public ObjFunction {
  std::string name_;
  Loss loss_;
  std::string metric_;
  xgblood_Params p_{};
  std::vector<double> bias_;
  std::mt19937 engine_{0};
  bool mean_{false}, unbiased_{false}, exponent_{true}, normalize_{true}, normalize_score_{true};
  uint32_t count_{UINT32_MAX};
  MetaInfo const* rank_info_{nullptr};
  float weight_norm_{0};
  double norm_{1};
  float distribution_{0}, scale_{1};
  bst_target_t classes_{0};
  std::vector<float> levels_;
  std::map<std::string, std::string> config_;

 public:
  Objective(std::string name, Context const* ctx)
      : name_(std::move(name)), loss_(losses.at(name_)), metric_(loss_.metric) {
    ctx_ = ctx;
    p_.objective = loss_.objective;
    p_.scale = p_.slope = 1;
    p_.rho = 1.5f;
    if (loss_.task == ObjInfo::kRanking) {
      config_["ndcg_exp_gain"] = "1";
      config_["lambdarank_num_pair_per_sample"] = std::to_string(count_);
    }
  }
  std::set<std::string> Configure(Args const& args) override {
    std::set<std::string> used;
    for (auto const& [key, value] : args) {
      if (loss_.task == ObjInfo::kRanking) {
        auto on = value == "1" || value == "true";
        if (key == "lambdarank_pair_method") {
          CHECK(value == "mean" || value == "topk");
          mean_ = value == "mean";
        } else if (key == "lambdarank_num_pair_per_sample") {
          auto count = std::stoul(value);
          CHECK_GT(count, 0);
          CHECK_LE(count, UINT32_MAX);
          count_ = count;
        } else if (key == "ndcg_exp_gain") {
          exponent_ = on;
        } else if (key == "lambdarank_unbiased") {
          unbiased_ = on;
        } else if (key == "lambdarank_bias_norm") {
          norm_ = std::stod(value);
          CHECK_GE(norm_, 0);
        } else if (key == "lambdarank_normalization") {
          normalize_ = on;
        } else if (key == "lambdarank_score_normalization") {
          normalize_score_ = on;
        } else {
          continue;
        }
        metric_ = p_.objective == 18 ? "map" : "ndcg";
        if (!mean_) metric_ += "@" + std::to_string(PairCount());
      } else if (p_.objective == 2 && key == "num_class") {
        int classes = std::stoi(value);
        CHECK_GT(classes, 1);
        classes_ = classes;
      } else if (p_.objective == 1 && key == "scale_pos_weight") {
        p_.scale = std::stof(value);
        CHECK_GE(p_.scale, 0);
      } else if (p_.objective == 6 && key == "huber_slope") {
        p_.slope = std::stof(value);
        CHECK_GT(p_.slope, 0);
      } else if (p_.objective == 7 && key == "tweedie_variance_power") {
        p_.rho = std::stof(value);
        CHECK_GE(p_.rho, 1);
        CHECK_LE(p_.rho, 2);
        std::ostringstream metric;
        metric << "tweedie-nloglik@" << p_.rho;
        metric_ = metric.str();
      } else if (p_.objective == 15 && key == "aft_loss_distribution") {
        CHECK(value == "normal" || value == "logistic" || value == "extreme");
        distribution_ = value == "normal" ? 0 : value == "logistic" ? 1 : 2;
      } else if (p_.objective == 15 && key == "aft_loss_distribution_scale") {
        scale_ = std::stof(value);
        CHECK_GT(scale_, 0);
      } else if ((p_.objective == 11 && key == "quantile_alpha") ||
                 (p_.objective == 12 && key == "expectile_alpha")) {
        common::ParamArray<float> levels{key};
        std::istringstream stream{value};
        stream >> levels;
        auto const& v = levels.Get();
        CHECK(!v.empty() && std::is_sorted(v.begin(), v.end()) && v.front() >= 0 && v.back() <= 1);
        levels_ = v;
      } else {
        continue;
      }
      if (loss_.task == ObjInfo::kRanking && config_[key] != value) rank_info_ = nullptr;
      config_[key] = value;
      used.emplace(key);
    }
    return used;
  }
  uint32_t PairCount() const { return count_ == UINT32_MAX ? (mean_ ? 1 : 32) : count_; }
  Json DefaultMetricConfig() const override {
    if (loss_.task != ObjInfo::kRanking) return Json{Null{}};
    std::unique_ptr<Metric> metric{Metric::Create(metric_, ctx_)};
    Json cfg{Object{}};
    metric->SaveConfig(&cfg);
    return cfg;
  }
  char const* Section() const {
    if (loss_.task == ObjInfo::kRanking) return "lambdarank_param";
    switch (p_.objective) {
      case 1: return "reg_loss_param";
      case 2: return "softmax_multiclass_param";
      case 6: return "pseudo_huber_param";
      case 7: return "tweedie_regression_param";
      case 11: return "quantile_loss_param";
      case 12: return "expectile_loss_param";
      case 15: return "aft_loss_param";
      default: return "parameters";
    }
  }
  void SaveConfig(Json* out) const override {
    *out = Object{};
    (*out)["name"] = String{name_};
    if (!bias_.empty()) {
      auto mid = bias_.begin() + bias_.size() / 2;
      (*out)["ti+"] = F32Array{bias_.size() / 2};
      (*out)["tj-"] = F32Array{bias_.size() / 2};
      std::copy(bias_.begin(), mid, get<F32Array>((*out)["ti+"]).begin());
      std::copy(mid, bias_.end(), get<F32Array>((*out)["tj-"]).begin());
    }
    if (!config_.empty()) {
      (*out)[Section()] = Object{};
      for (auto const& [key, value] : config_) (*out)[Section()][key] = String{value};
    }
  }
  void LoadConfig(Json const& in) override {
    CHECK_EQ(get<String const>(in["name"]), name_);
    if (get<Object const>(in).count("ti+")) {
      auto const& positive = get<F32Array const>(in["ti+"]);
      auto const& negative = get<F32Array const>(in["tj-"]);
      CHECK_EQ(positive.size(), negative.size());
      bias_.assign(positive.begin(), positive.end());
      bias_.insert(bias_.end(), negative.begin(), negative.end());
    }
    if (get<Object const>(in).count(Section())) {
      Args args;
      for (auto const& [key, v] : get<Object const>(in[Section()]))
        args.emplace_back(key, get<String const>(v));
      Configure(args);
    }
  }
  ObjInfo Task() const override {
    return {loss_.task, p_.objective == 0 || p_.objective == 9};
  }
  char const* DefaultEvalMetric() const override { return metric_.c_str(); }

  bst_target_t Targets(MetaInfo const& info) const override {
    auto n = std::max<size_t>(1, info.labels.Shape(1));
    if (p_.objective == 2 || p_.objective >= 11) CHECK_EQ(n, 1);
    if (p_.objective == 13) return 2;
    if (p_.objective == 11 || p_.objective == 12) return levels_.size();
    return n;
  }

  void Compute(MetaInfo const& info, std::vector<float> const& margins, bst_target_t width,
               std::vector<float>* out) const {
    CHECK_GT(width, 0);
    CHECK_EQ(margins.size(), info.num_row_ * width);
    auto const& y = info.labels.Data()->ConstHostVector();
    auto const& w = info.weights_.ConstHostVector();
    auto rc = xgn_objective(VIEW(margins), VIEW(y), VIEW(w), width, &p_, VIEW(levels_), VIEW(*out));
    CHECK_NE(rc, -1) << "label must be greater than -1";
    CHECK_EQ(rc, 1) << "Invalid label, weight or output shape";
  }
  void GetGradient(HostDeviceVector<float> const& pred, MetaInfo const& info, int32_t,
                   linalg::Matrix<GradientPair>* output) override {
    auto width = p_.objective == 2 ? classes_ : Targets(info);
    std::vector<float> pairs(2 * pred.Size());
    if (loss_.task == ObjInfo::kRanking) {
      auto const& y = info.labels.Data()->ConstHostVector();
      auto const& w = info.weights_.ConstHostVector();
      CHECK_EQ(pred.Size(), y.size());
      CHECK_EQ(info.num_row_, y.size());
      CHECK_LE(y.size(), UINT32_MAX);
      auto groups = info.group_ptr_;
      if (groups.empty()) groups = {0, static_cast<unsigned>(y.size())};
      CHECK(std::is_sorted(groups.begin(), groups.end()));
      CHECK_EQ(groups.back(), y.size());
      if (unbiased_) {
        uint32_t n = 0;
        for (size_t i = 1; i < groups.size(); ++i) n = std::max(n, groups[i] - groups[i - 1]);
        if (!mean_) n = std::min(n, PairCount());
        if (bias_.size() != 2ul * n) bias_.assign(2ul * n, 1.0);
      } else {
        bias_.clear();
      }
      uint32_t opts[]{p_.objective - 16, exponent_, mean_, PairCount(), normalize_,
                      normalize_score_, mean_ ? static_cast<uint32_t>(engine_()) : 0u};
      std::vector<float> g(pred.Size()), h(pred.Size());
      if (rank_info_ != &info) weight_norm_ = 0;
      CHECK(xgn_rank_cached(VIEW(pred.ConstHostVector()), VIEW(y), VIEW(w), VIEW(groups), opts, 7,
                     VIEW(bias_), 1.0 / (1 + norm_), VIEW(g), VIEW(h), &weight_norm_, 1));
      rank_info_ = &info;
      for (size_t i = 0; i < g.size(); ++i) {
        pairs[2 * i] = g[i];
        pairs[2 * i + 1] = h[i];
      }
    } else if (p_.objective == 15) {
      auto const& lower = info.labels_lower_bound_.ConstHostVector();
      auto const& upper = info.labels_upper_bound_.ConstHostVector();
      auto const& w = info.weights_.ConstHostVector();
      CHECK_EQ(info.num_row_, pred.Size());
      CHECK_EQ(lower.size(), pred.Size());
      CHECK_EQ(upper.size(), pred.Size());
      std::vector<float> g(pred.Size()), h(pred.Size());
      CHECK(xgb_survival(VIEW(pred.ConstHostVector()), VIEW(lower), VIEW(upper), VIEW(w),
                         distribution_, scale_, VIEW(g), VIEW(h)));
      for (size_t i = 0; i < g.size(); ++i) {
        pairs[2 * i] = g[i];
        pairs[2 * i + 1] = h[i];
      }
    } else {
      Compute(info, pred.ConstHostVector(), width, &pairs);
    }
    output->Reshape(info.num_row_, width);
    auto& out = output->Data()->HostVector();
    for (size_t i = 0; i < out.size(); ++i) out[i] = GradientPair{pairs[i * 2], pairs[i * 2 + 1]};
  }
  std::vector<bst_ulong> EvalTransform(HostDeviceVector<float>* in,
                                      std::vector<bst_ulong> shape) override {
    CHECK_EQ(shape.size(), 2);
    CHECK_EQ(shape[0] * shape[1], in->Size());
    CHECK(xgn_transform(VIEW(in->HostVector()), shape[1], loss_.link));
    return shape;
  }
  std::vector<bst_ulong> PredTransform(HostDeviceVector<float>* in,
                                      std::vector<bst_ulong> shape) const override {
    CHECK_EQ(shape.size(), 2);
    CHECK_EQ(shape[0] * shape[1], in->Size());
    if (name_ == "multi:softmax") {
      CHECK(xgn_class(VIEW(in->HostVector()), shape[1]));
      in->Resize(shape[0]);
      shape[1] = 1;
    } else {
      CHECK(xgn_transform(VIEW(in->HostVector()), shape[1], loss_.link));
    }
#ifdef XGBOOST_USE_CUDA
    if (in->Device().IsCUDA()) in->DevicePointer();
#endif
    return shape;
  }
  void ProbToMargin(linalg::Vector<float>* scores) const override {
    auto rc = xgn_margin(VIEW(scores->Data()->HostVector()), loss_.link, p_.objective == 5);
    CHECK_NE(rc, -1) << "base_score must be in (0,1)";
    CHECK_NE(rc, -5) << "base_score must be greater than -1";
    CHECK_EQ(rc, 1);
  }
  void InitEstimation(MetaInfo const& info, linalg::Vector<float>* base) const override {
    auto width = p_.objective == 2 ? classes_ : Targets(info);
    if (p_.objective == 15 || loss_.task == ObjInfo::kRanking) {
      base->Reshape(1);
      (*base)(0) = loss_.task == ObjInfo::kRanking ? 0.0f : DefaultBaseScore();
      return;
    }
    if (p_.objective == 10 || p_.objective == 11) {
      auto levels = p_.objective == 10 ? std::vector<float>{0.5f} : levels_;
      obj::RadixSelect(ctx_, info.labels, info.weights_, HostDeviceVector<float>{levels}, width, base);
      return;
    }
    std::vector<float> empty;
    Compute(info, std::vector<float>(info.num_row_ * width), width, &empty);
    base->Reshape(width);
    auto& values = base->Data()->HostVector();
    if (p_.objective == 14) {
      values[0] = 1;
      return;
    }
    auto const& y = info.labels.Data()->ConstHostVector();
    auto const& w = info.weights_.ConstHostVector();
    CHECK(xgb_base(VIEW(y), VIEW(w), &p_, VIEW(levels_), VIEW(values)));
    if (loss_.link != 2 && loss_.link != 4) {
      CHECK(xgn_transform(VIEW(values), width, loss_.link));
    }
  }
};
auto const registered = [] {
  for (auto const& entry : losses) {
    dmlc::Registry<ObjFunctionReg>::Get()->__REGISTER__(entry.first).set_body(
        [name = entry.first]() { return new Objective(name, nullptr); });
  }
  return true;
}();
}  // namespace

ObjFunction* ObjFunction::Create(std::string const& name, Context const* ctx) {
  auto entry = dmlc::Registry<ObjFunctionReg>::Get()->Find(name.c_str());
  CHECK(entry) << "Unknown objective function: " << name;
  auto obj = entry->body();
  obj->ctx_ = ctx;
  return obj;
}

void ObjFunction::InitEstimation(MetaInfo const&, linalg::Vector<float>* out) const {
  out->Reshape(1);
  (*out)(0) = DefaultBaseScore();
}

#ifdef XGBOOST_USE_SYCL
namespace tree {
void FitStumpSycl(Context const*, linalg::Matrix<GradientPair> const&, bst_target_t,
                  linalg::Vector<float>*);
}
#endif
void tree::FitStump(Context const* ctx, linalg::Matrix<GradientPair> const& gpair, bst_target_t width,
                    linalg::Vector<float>* out) {
  CHECK_EQ(gpair.Shape(1), width);
#ifdef XGBOOST_USE_SYCL
  if (ctx->IsSycl()) return FitStumpSycl(ctx, gpair, width, out);
#endif
  std::vector<float> pairs;
  pairs.reserve(2 * gpair.Size());
  for (auto const& p : gpair.Data()->ConstHostVector()) {
    pairs.push_back(p.GetGrad());
    pairs.push_back(p.GetHess());
  }
  out->Reshape(width);
  CHECK(xgn_fit_stump(VIEW(pairs), VIEW(out->Data()->HostVector())));
}
void obj::RadixSelect(Context const*, linalg::Matrix<float> const& values,
                      HostDeviceVector<float> const& weights, HostDeviceVector<float> const& alphas,
                      bst_target_t n, linalg::Vector<float>* out) {
  CHECK_GT(n, 0);
  CHECK(!values.Size() || values.Shape(1) * alphas.Size() == n);
  out->Reshape(n);
  std::vector<uint32_t> prefix(n);
  std::vector<double> ranks(n), histogram(256ul * n);
  for (uint32_t pass = 0; pass < 4; ++pass) {
    CHECK(xgn_radix_hist(VIEW(values.Data()->ConstHostVector()), VIEW(weights.ConstHostVector()),
                         alphas.Size(), VIEW(prefix), pass, VIEW(histogram)));
    if (XGCommunicatorGetWorldSize() > 1)
      CHECK_EQ(XGCommunicatorAllreduce(VIEW(histogram), 2, 2), 0) << XGBGetLastError();
    CHECK(xgn_radix_step(VIEW(histogram), VIEW(alphas.ConstHostVector()), pass,
                         VIEW(prefix), VIEW(ranks), VIEW(out->Data()->HostVector())));
  }
}
#undef VIEW
}  // namespace xgboost
