#include <xgboost/context.h>
#include <xgboost/json.h>
#include <xgboost/learner.h>
#include <xgboost/task.h>
#include <xgboost/tree_updater.h>

#include <iostream>
#include <limits>

#include "src/data/adapter.h"
#include "src/data/simple_dmatrix.h"
#include "src/tree/param.h"
#include "src/gbm/gbtree.h"

int main() {
  using namespace xgboost;
  Context ctx;
  ctx.nthread = 1;
  constexpr std::size_t rows = 16, targets = 4;
  std::vector<float> x;
  for (int i = 0; i < rows; ++i) {
    x.push_back(i % 2);
    x.push_back(i / 4);
  }
  data::DenseAdapter adapter(x.data(), rows, 2);
  auto matrix = std::make_shared<data::SimpleDMatrix>(&adapter, std::numeric_limits<float>::quiet_NaN(), 1);
  ObjInfo task{ObjInfo::kRegression};
  for (auto dim : {1, 2}) {
    for (auto mode : {"constant", "stump", "deep", "uniform", "gradient_based"}) {
      std::string name{mode};
      bool sample = name == "uniform" || name == "gradient_based";
      tree::TrainParam param;
      param.Init(Args{{"max_depth", name == "stump" ? "1" : "2"},
                      {"learning_rate", "0.25"}, {"reg_lambda", "1"},
                      {"sampling_method", sample ? mode : "uniform"},
                      {"subsample", sample ? "0.75" : "1"}});
      GradientContainer gradients;
      gradients.gpair.Reshape(rows, dim);
      gradients.value_gpair.Reshape(rows, targets);
      auto split = gradients.gpair.HostView(), value = gradients.value_gpair.HostView();
      for (int i = 0; i < rows; ++i) {
        for (int t = 0; t < dim; ++t) {
          float g = name == "constant" ? 0 : (i / 4 * 2 - 3) * (t + 1);
          split(i, t) = GradientPair{g, 1.0f + t};
        }
        // The strongest full-gradient split is on the other feature.
        for (int t = 0; t < targets; ++t) {
          float g = (i % 2 ? 10 : -10) + (i / 4 - t) * (t + 1);
          value(i, t) = GradientPair{g, 1.0f + 0.25f * t};
        }
      }
      ctx.Rng().seed(13);
      std::unique_ptr<TreeUpdater> updater{
          TreeUpdater::Create("grow_quantile_histmaker", &ctx, &task)};
      updater->Configure({});
      RegTree tree{targets, 2};
      std::vector<HostDeviceVector<bst_node_t>> positions(1);
      updater->Update(&param, &gradients, matrix.get(), common::Span{positions}, {&tree});
      Json model{Object{}};
      tree.SaveModel(&model);
      RegTree restored;
      restored.LoadModel(model);
      Json roundtrip{Object{}};
      restored.SaveModel(&roundtrip);
      std::cout << dim << " " << mode << " " << Json::Dump(roundtrip) << "\n";
      if (name != "deep") continue;
      LearnerModelState state{2, linalg::Vector<float>{{0, 0, 0, 0}, {targets}, ctx.Device()},
                              1, targets, MultiStrategy::kMultiOutputTree};
      gbm::GBTree booster{&state, &ctx};
      booster.Configure({{"tree_method", "hist"}, {"max_depth", "2"},
                         {"multi_projection_ratio", dim == 1 ? "0.25" : "0.5"},
                         {"num_parallel_tree", "2"}});
      ctx.Rng().seed(13);
      GradientContainer input;
      input.gpair = std::move(gradients.value_gpair);
      booster.DoBoost(matrix, &input, nullptr);
      CHECK_EQ(input.gpair.Shape(1), targets);
      CHECK(!input.HasValueGrad());
      booster.SaveModel(&model);
      gbm::GBTree loaded{&state, &ctx};
      loaded.LoadModel(model);
      loaded.SaveModel(&roundtrip);
      auto const& trees = get<Array const>(roundtrip["model"]["trees"]);
      CHECK_EQ(trees.size(), 2);
      for (std::size_t j = 0; j < trees.size(); ++j) {
        std::cout << dim << " forest-" << j << " " << Json::Dump(trees[j]) << "\n";
      }
    }
  }
}
