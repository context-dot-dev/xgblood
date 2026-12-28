#include <xgboost/c_api.h>
#include <xgboost/context.h>
#include <xgboost/json.h>
#include <xgboost/metric.h>

#include <algorithm>
#include <cmath>
#include <map>
#include <sstream>

#include "src/common/param_array.h"
#include "xgb.h"

namespace dmlc {
DMLC_REGISTRY_ENABLE(::xgboost::MetricReg);
}

namespace xgboost {
namespace {
constexpr char const* names[] = {"rmse",
                                 "mae",
                                 "rmsle",
                                 "mape",
                                 "error",
                                 "logloss",
                                 "merror",
                                 "mlogloss",
                                 "gamma-deviance",
                                 "gamma-nloglik",
                                 "poisson-nloglik",
                                 "tweedie-nloglik",
                                 "mphe",
                                 "quantile",
                                 "expectile",
                                 "normal-nloglik",
                                 "auc",
                                 "aucpr",
                                 "ndcg",
                                 "map",
                                 "pre",
                                 "ams",
                                 "cox-nloglik",
                                 "aft-nloglik",
                                 "interval-regression-accuracy"};

float ParseFloat(std::string const& value) {
  char* end = nullptr;
  auto v = std::strtof(value.c_str(), &end);
  CHECK(end != value.c_str() && (!*end || std::string(end) == "f") && std::isfinite(v));
  return v;
}

class BloodMetric final : public Metric {
  std::uint32_t kind_;
  std::string name_;
  std::string section_;
  std::map<std::string, std::string> config_;
  std::vector<float> args_{1.0f};

 public:
  BloodMetric(std::uint32_t kind, std::string param) : kind_{kind}, name_{names[kind]} {
    if (kind >= 18 && kind <= 20) {
      section_ = "lambdarank_param";
      bool minus = !param.empty() && param.back() == '-';
      if (minus) param.pop_back();
      if (!param.empty()) name_ += "@" + param;
      if (minus) name_ += "-";
      args_ = {param.empty() ? 0.0f : ParseFloat(param), static_cast<float>(minus), 1.0f};
      CHECK(args_[0] >= 0 && std::floor(args_[0]) == args_[0]);
      config_["lambdarank_num_pair_per_sample"] = param.empty() ? "0" : param;
      config_["ndcg_exp_gain"] = "true";
    } else if (kind == 4 || kind == 11 || kind == 21) {
      args_[0] = param.empty() && kind == 4 ? 0.5f : ParseFloat(param);
      if (kind == 11) CHECK(args_[0] >= 1 && args_[0] < 2);
      if (kind == 21) CHECK(args_[0] >= 0 && args_[0] <= 1);
      if (kind != 4 || args_[0] != 0.5f) {
        std::ostringstream out;
        out << name_ << '@' << args_[0];
        name_ = out.str();
      }
    } else if (kind == 12) {
      section_ = "pseudo_huber_param";
      config_["huber_slope"] = "1";
    } else if (kind == 13 || kind == 14) {
      section_ = name_ + "_loss_param";
      args_ = {0.5f};
      config_[name_ + "_alpha"] = "[0.5]";
    } else if (kind >= 23) {
      section_ = "aft_loss_param";
      args_ = {0, 1};
      config_["aft_loss_distribution"] = "normal";
      config_["aft_loss_distribution_scale"] = "1";
    }
  }

  char const* Name() const override { return name_.c_str(); }

  std::set<std::string> Configure(Args const& args) override {
    std::set<std::string> used;
    for (auto const& [key, value] : args) {
      if (!config_.count(key)) continue;
      if (key == "quantile_alpha" || key == "expectile_alpha") {
        common::ParamArray<float> levels{key};
        std::istringstream input{value};
        input >> levels;
        auto const& v = levels.Get();
        CHECK(!v.empty() && std::is_sorted(v.begin(), v.end()) && v.front() >= 0 && v.back() <= 1);
        args_ = v;
      } else if (key == "aft_loss_distribution") {
        CHECK(value == "normal" || value == "logistic" || value == "extreme");
        args_[0] = value == "normal" ? 0 : value == "logistic" ? 1 : 2;
      } else if (key == "aft_loss_distribution_scale") {
        args_[1] = ParseFloat(value);
        CHECK_GT(args_[1], 0);
      } else if (key == "ndcg_exp_gain") {
        args_[2] = value == "true" || value == "1";
      } else {
        args_[0] = ParseFloat(value);
      }
      config_[key] = value;
      used.emplace(key);
    }
    return used;
  }

  void SaveConfig(Json* out) const override {
    *out = Object{};
    (*out)["name"] = String{name_};
    if (config_.empty()) return;
    (*out)[section_] = Object{};
    for (auto const& [key, value] : config_) (*out)[section_][key] = String{value};
  }

  void LoadConfig(Json const& in) override {
    if (!get<Object const>(in).count(section_)) return;
    Args args;
    for (auto const& [key, value] : get<Object const>(in[section_]))
      args.emplace_back(key, get<String const>(value));
    Configure(args);
  }

  double Evaluate(HostDeviceVector<float> const& scores, std::shared_ptr<DMatrix> data) override {
    auto const& info = data->Info();
    auto const& pred = scores.ConstHostVector();
    auto const& weights = info.weights_.ConstHostVector();
    auto const* y = &info.labels.Data()->ConstHostVector();
    auto groups = info.group_ptr_;
    std::size_t rows = info.labels.Shape(0), targets = info.labels.Shape(1);
    std::vector<float> intervals;
    if (kind_ >= 23) {
      intervals = info.labels_lower_bound_.ConstHostVector();
      auto const& upper = info.labels_upper_bound_.ConstHostVector();
      CHECK_EQ(intervals.size(), upper.size());
      rows = upper.size();
      targets = 2;
      intervals.insert(intervals.end(), upper.begin(), upper.end());
      y = &intervals;
    } else if (kind_ == 16 || kind_ == 17) {
      if (y->empty()) rows = 0;
    } else if (kind_ == 13 || kind_ == 14) {
      CHECK_EQ(rows, info.num_row_);
    }
    if (kind_ == 6 || kind_ == 7 || (kind_ >= 18 && kind_ <= 20))
      CHECK_LE(targets, 1) << name_ << " does not support multi-target labels";
    if (kind_ >= 18 && kind_ <= 20 && groups.empty()) groups = {0, static_cast<unsigned>(rows)};
    bool distributed = XGCommunicatorGetWorldSize() > 1;
    std::size_t n = 2;
    if (kind_ == 16 || kind_ == 17) {
      std::uint64_t shape[]{rows ? pred.size() / rows : 0, !groups.empty()};
      if (distributed) CHECK_EQ(XGCommunicatorAllreduce(shape, 2, 11, 0), 0) << XGBGetLastError();
      if (!shape[1]) n = 3 * std::max<std::uint64_t>(shape[0], 1);
    }
    std::vector<double> state(n);
#define VIEW(v) (v).data(), (v).size()
    CHECK(xgn_metric_state(VIEW(pred), VIEW(*y), VIEW(weights), VIEW(groups), VIEW(args_), rows,
                           targets, kind_, VIEW(state)))
        << "Invalid input for " << name_;
    if (distributed) CHECK_EQ(XGCommunicatorAllreduce(VIEW(state), 2, 2), 0) << XGBGetLastError();
    return xgn_metric_value(VIEW(state), kind_, name_.back() == '-');
#undef VIEW
  }
};

auto const registered = [] {
  for (std::uint32_t i = 0; i < std::size(names); ++i) {
    dmlc::Registry<MetricReg>::Get()->__REGISTER__(names[i]).set_body(
        [i](char const* param) { return new BloodMetric(i, param ? param : ""); });
  }
  return true;
}();
}  // namespace

Metric* Metric::Create(std::string const& name, Context const* ctx) {
  auto pos = name.find('@');
  if (pos == std::string::npos && !name.empty() && name.back() == '-') pos = name.size() - 1;
  auto entry = dmlc::Registry<MetricReg>::Get()->Find(name.substr(0, pos).c_str());
  CHECK(entry) << "Unknown metric function " << name;
  char const* suffix = pos == std::string::npos ? nullptr : name.c_str() + pos + (name[pos] == '@');
  auto metric = entry->body(suffix);
  metric->ctx_ = ctx;
  return metric;
}
}  // namespace xgboost
