#include <xgboost/context.h>


#include "src/common/random.h"
#include "src/tree/constraints.h"
#include "xgb.h"

namespace xgboost {
namespace common {
std::shared_ptr<HostDeviceVector<bst_feature_t>> ColumnSampler::ColSample(
    Context const* ctx, std::shared_ptr<HostDeviceVector<bst_feature_t>> features, float rate) {
  if (rate == 1.0f) return features;
  auto const& input = features->ConstHostVector();
  auto const& weights = feature_weights_.ConstHostVector();
  auto result = std::make_shared<HostDeviceVector<bst_feature_t>>(input.size());
  auto& out = result->HostVector();
  auto count = xgn_colsample(input.data(), input.size(), rate, ctx->Rng()(), weights.data(),
                             weights.size(), out.data(), out.size());
  CHECK_NE(count, 0);
  out.resize(count);
  result->SetDevice(ctx->Device());
  if (ctx->IsCUDA()) result->ConstDevicePointer();
  return result;
}
}  // namespace common

void FeatureInteractionConstraintHost::Configure(tree::TrainParam const& param, bst_feature_t n) {
  interaction_constraint_str_ = param.interaction_constraints;
  has_constraint_ = !interaction_constraint_str_.empty();
  n_features_ = n;
  Reset();
}

void FeatureInteractionConstraintHost::Reset() {
  interaction_constraints_.clear();
  splits_.clear();
  node_constraints_.clear();
  if (!has_constraint_) return;
  std::vector<std::vector<bst_feature_t>> groups;
  ParseInteractionConstraint(interaction_constraint_str_, &groups);
  for (auto const& group : groups)
    interaction_constraints_.emplace_back(group.begin(), group.end());
  splits_.resize(1);
  node_constraints_.resize(1);
  for (bst_feature_t f = 0; f < n_features_; ++f) node_constraints_[0].insert(f);
}

void FeatureInteractionConstraintHost::SplitImpl(bst_node_t node, bst_feature_t feature,
                                                  bst_node_t left, bst_node_t right) {
  CHECK_GE(left, 0);
  CHECK_GE(right, 0);
  CHECK_NE(left, node);
  CHECK_NE(right, node);
  auto path = splits_.at(node);
  path.insert(feature);
  std::vector<bst_feature_t> history(path.begin(), path.end()), features;
  std::vector<uint64_t> ends;
  for (auto const& group : interaction_constraints_) {
    features.insert(features.end(), group.begin(), group.end());
    ends.push_back(features.size());
  }
  std::vector<uint8_t> allowed(n_features_);
  CHECK(xgn_allowed_features(features.data(), features.size(), ends.data(), ends.size(),
                             history.data(), history.size(), allowed.data(), allowed.size()));
  std::unordered_set<bst_feature_t> set;
  for (bst_feature_t f = 0; f < n_features_; ++f)
    if (allowed[f]) set.insert(f);
  auto count = std::max<std::size_t>(splits_.size(), 1 + std::max(left, right));
  splits_.resize(count);
  node_constraints_.resize(count);
  for (auto child : {left, right}) {
    splits_[child] = path;
    node_constraints_[child] = set;
  }
}
}  // namespace xgboost
