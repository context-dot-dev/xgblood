#include "../cpp/bridge.h"
#include "src/common/kernel.h"
#include "../cpp/gradient.h"
#include "src/data/proxy_dmatrix.h"
#include "src/gbm/gbtree_model.h"
#include "src/predictor/interpretability/shap.h"
#include "src/predictor/prediction_kernel.h"
#include "src/tree/tree_view.h"
#include "xgb.h"
#ifdef XGBOOST_USE_CUDA
#include "../cuda/private.h"
#endif

namespace xgboost {
linalg::VectorView<float const> LearnerModelState::BaseScore(DeviceOrd device) const {
  CHECK_GT(base_score_.Size(), 0);
  return device.IsCPU() ? base_score_.HostView() : base_score_.View(device);
}
linalg::VectorView<float const> LearnerModelState::BaseScore(Context const* ctx) const {
  return BaseScore(ctx->Device());
}

LearnerModelState::LearnerModelState(Context const* ctx, bst_feature_t features, int32_t classes,
                                     bst_target_t targets, bool average, std::vector<float> raw,
                                     linalg::Vector<float> score, ObjInfo info, MultiStrategy strategy)
    : num_feature{features}, num_class{classes}, num_target{targets}, boost_from_average{average},
      num_output_group{std::max({targets, static_cast<bst_target_t>(classes), bst_target_t{1}})},
      task{info}, multi_strategy{strategy} {
  CHECK(classes <= 1 || targets <= 1);
  SetBaseScore(ctx, std::move(raw), std::move(score));
}

void LearnerModelState::SetBaseScore(Context const* ctx, std::vector<float> raw,
                                     linalg::Vector<float> score) {
  base_score_value_ = std::move(raw);
  base_score_ = std::move(score);
  ConfigureDevice(ctx);
}

void LearnerModelState::ConfigureDevice(Context const* ctx) {
  if (base_score_.Device() != ctx->Device()) {
    auto const& host = base_score_.Data()->ConstHostVector();
    base_score_ = linalg::Vector<float>{host.begin(), host.end(), {host.size()}, ctx->Device()};
  }
  std::as_const(base_score_).HostView();
  if (!ctx->IsCPU()) std::as_const(base_score_).View(ctx->Device());
}

void LearnerModelState::Copy(LearnerModelState const& src) {
  if (this == &src) return;
  base_score_ = linalg::Vector<float>{src.base_score_.Shape(), src.base_score_.Device()};
  base_score_.Data()->Copy(*src.base_score_.Data());
  base_score_value_ = src.base_score_value_;
  num_class = src.num_class;
  num_target = src.num_target;
  num_feature = src.num_feature;
  num_output_group = src.num_output_group;
  boost_from_average = src.boost_from_average;
  multi_strategy = src.multi_strategy;
  task = src.task;
}

#ifndef XGBOOST_USE_CUDA
void data::DMatrixProxy::SetCudaArray(StringView) {
  throw dmlc::Error("CUDA proxy data requires the GPU backend");
}

#endif
namespace predictor {
namespace {
using Values = std::vector<float>;
using Predictions = HostDeviceVector<float>;
using Model = gbm::GBTreeModel;
#define SLICE(v) (v).data(), (v).size()

Values Intercept(Model const& model) {
  auto state = model.learner_model_state;
  auto score = state->BaseScore(DeviceOrd::CPU());
  Values base(state->OutputLength());
  CHECK(!base.empty() && (score.Size() == 1 || score.Size() == base.size()));
  CHECK(xgn_initial(score.Values().data(), score.Size(), SLICE(base)));
  return base;
}

common::Span<float const> Dense(DMatrix* matrix, bst_feature_t columns, float missing, Values& scratch) {
  auto handle = blood::Native(matrix);
  auto rows = matrix->Info().num_row_;
  CHECK_LE(matrix->Info().num_col_, columns);
  CHECK(!columns || rows <= SIZE_MAX / columns);
  auto quantized = !matrix->PageExists<SparsePage>() && matrix->PageExists<GHistIndexMatrix>();
  if (!quantized && std::isnan(missing) && matrix->Info().num_col_ == columns) {
    float const* values;
    blood::Check(xgblood_batch_data(handle, rows, columns, &values));
    return {values, rows * columns};
  }
  scratch.resize(rows * columns, NAN);
  common::Span<float> data{scratch};
  if (quantized) {
    auto const& types = matrix->Info().feature_types.ConstHostVector();
    for (auto const& page : matrix->GetBatches<GHistIndexMatrix>(matrix->Ctx(), {})) {
      auto const& cuts = page.Cuts();
      for (auto row = page.base_rowid; row < page.base_rowid + page.Size(); ++row) {
        for (bst_feature_t col = 0; col < page.Features(); ++col) {
          auto bin = page.GetGindex(row, col);
          if (bin < 0) continue;
          data[row * columns + col] = !types.empty() && types.at(col) == FeatureType::kCategorical
              ? cuts.Values()[bin]
              : common::HistogramCuts::NumericBinLowerBound(cuts.Ptrs(), cuts.Values(), col, bin);
        }
      }
    }
    return data;
  }
  bst_ulong count = 0;
  blood::Check(__real_XGDMatrixNumNonMissing(handle, &count));
  std::vector<bst_ulong> offsets(rows + 1);
  std::vector<unsigned> indices(count);
  Values values(count);
  blood::Check(__real_XGDMatrixGetDataAsCSR(handle, "{}", offsets.data(), indices.data(), values.data()));
  std::vector<uint64_t> wide(indices.begin(), indices.end());
  CHECK(xgn_sparse(SLICE(offsets), SLICE(wide), SLICE(values), columns, 0, missing, SLICE(data)));
  return data;
}

// Only multi-output models need separate leaves for arbitrary tree group order.
struct Forest {
  std::vector<xgblood_Node> nodes;
  std::vector<uint32_t> roots, masks{1};
  Values leaves;
  size_t width;

  template <class View>
  void Add(View const& tree, size_t group) {
    auto start = nodes.size();
    CHECK_LT(start + tree.Size(), INT32_MAX);
    roots.push_back(start);
    if (width > 1) {
      CHECK_LE(start + tree.Size(), SIZE_MAX / width);
      leaves.resize((start + tree.Size()) * width);
    }
    for (bst_node_t i = 0; i < tree.Size(); i++) {
      xgblood_Node n{};
      n.cover = tree.SumHess(i);
      if (tree.IsLeaf(i)) {
        n.left = n.right = -1;
        auto offset = (start + i) * width;
        if constexpr (std::is_same_v<View, tree::ScalarTreeView>) {
          CHECK_LT(group, width);
          n.value = tree.LeafValue(i);
          if (width > 1) leaves[offset + group] = n.value;
        } else {
          auto value = tree.LeafValue(i);
          CHECK_EQ(value.Size(), width);
          if (width == 1) {
            n.value = value(0);
          } else {
            for (size_t j = 0; j < width; j++) leaves[offset + j] = value(j);
          }
        }
      } else {
        n.feature = tree.SplitIndex(i);
        n.left = start + tree.LeftChild(i);
        n.right = start + tree.RightChild(i);
        n.value = tree.SplitCond(i);
        n.default_left = tree.DefaultLeft(i);
        if (tree.SplitType(i) == FeatureType::kCategorical) {
          auto const& cats = tree.GetCategoriesMatrix();
          auto segment = cats.node_ptr[i];
          CHECK_LT(masks.size(), 1u << 30);
          n.default_left |= static_cast<int>(masks.size() << 1);
          masks.push_back(segment.size);
          auto bits = cats.categories.subspan(segment.beg, segment.size);
          auto first = masks.size();
          masks.insert(masks.end(), bits.begin(), bits.end());
          xgn_tree_reverse(masks.data() + first, bits.size());
        }
      }
      nodes.push_back(n);
    }
  }

  Forest(Model const& model, size_t first, size_t end, Values const* weights)
      : width(model.learner_model_state->OutputLength()) {
    if (!end || end > model.trees.size()) end = model.trees.size();
    CHECK_LE(first, end);
    CHECK(!weights || weights->size() >= end);
    auto const& groups = model.tree_info.ConstHostVector();
    for (auto t = first; t < end; ++t) {
      auto tree = model.trees[t].get();
      if (tree->IsMultiTarget()) Add(tree::MultiTargetTreeView(tree), 0);
      else Add(tree::ScalarTreeView(tree), groups.at(t));
    }
    if (masks.size() == 1) masks.clear();
    else masks[0] = masks.size();
    if (!weights || roots.empty()) return;
    auto scale = weights->data() + first;
    if (width == 1) {
      CHECK(xgn_weight(SLICE(nodes), SLICE(roots), scale, roots.size(), nullptr, 0, 1, 1));
    } else {
      // This view already has external tree order. Keep its weights in that order.
      uint32_t count = roots.size();
      CHECK(xgn_vector_weight(SLICE(leaves), SLICE(roots), &count, 1, scale, roots.size(),
                              nullptr, 0, width, 1));
    }
  }
};

void Evaluate(Context const* ctx, DMatrix* m, Predictions* output, Model const& model, bst_tree_t begin, bst_tree_t end,
              Values const* weights, unsigned mode, float missing = NAN) {
  auto cols = model.learner_model_state->num_feature;
  Values scratch;
  auto data = Dense(m, cols, missing, scratch);
  auto base = Intercept(model);
  CHECK_GE(begin, 0);
  CHECK_GE(end, 0);
  Forest forest{model, static_cast<size_t>(begin), static_cast<size_t>(end), weights};
  Values result;
  auto rows = m->Info().num_row_;
  auto const& initial = mode == 1 || mode == 6 ? output->ConstHostVector()
                                                : m->Info().base_margin_.Data()->ConstHostVector();
  size_t stride = mode == 6 ? forest.roots.size() : base.size();
  if (mode != 1 && mode != 6) stride *= (cols + 1) * (mode == 4 ? cols + 1 : 1);
  CHECK(!stride || rows <= SIZE_MAX / stride);
  result.resize(rows * stride);
#ifdef XGBOOST_USE_CUDA
  if (ctx->IsCUDA()) {
    blood::Check(xgblood_cuda_predict(ctx->Ordinal(), SLICE(data), cols, SLICE(forest.nodes),
                                     SLICE(forest.roots), SLICE(forest.leaves), SLICE(base),
                                     mode == 6 ? nullptr : initial.data(),
                                     mode == 6 ? 0 : initial.size(), SLICE(result),
                                     SLICE(forest.masks), mode));
    output->SetDevice(ctx->Device());
    output->HostVector() = std::move(result);
    output->ConstDevicePointer();
    return;
  }
#endif
  if ((mode == 1 || mode == 6) && base.size() == 1) {
    CHECK(xgb_predict(SLICE(data), cols, SLICE(forest.nodes), SLICE(forest.roots), SLICE(base),
                      mode == 6 ? nullptr : initial.data(), mode == 6 ? 0 : initial.size(), 0,
                      mode == 6 ? 2 : 1, SLICE(result), SLICE(forest.masks)));
  } else if (mode == 1 || mode == 6) {
    CHECK(xgb_vector_predict(SLICE(data), cols, SLICE(forest.nodes), SLICE(forest.roots),
                             SLICE(forest.leaves), SLICE(base), mode == 6 ? nullptr : initial.data(),
                             mode == 6 ? 0 : initial.size(), 0, mode, SLICE(result), SLICE(forest.masks)));
  } else {
    CHECK(xgn_explain(SLICE(data), cols, SLICE(forest.nodes), SLICE(forest.roots),
                      SLICE(forest.leaves), SLICE(base), SLICE(initial), SLICE(result),
                      SLICE(forest.masks), mode));
  }
  output->HostVector() = std::move(result);
}

void Batch(Context const* ctx, DMatrix* m, Predictions* out, Model const& model,
           bst_tree_t first, bst_tree_t end, Values const* weights) {
  Evaluate(ctx, m, out, model, first, end, weights ? weights : model.TreeWeights(), 1);
}

bool Inplace(Context const* ctx, std::shared_ptr<DMatrix> m, Model const& model, float missing,
             Predictions* out, bst_tree_t first, bst_tree_t end) {
  auto proxy = dynamic_cast<data::DMatrixProxy*>(m.get());
  if (!proxy || proxy->Device().IsCUDA() != ctx->IsCUDA()) return false;
  InitOutPredictions(ctx, m->Info(), out, model);
  Evaluate(ctx, m.get(), out, model, first, end, model.TreeWeights(), 1, missing);
  return true;
}

void Leaf(Context const* ctx, DMatrix* m, Predictions* out, Model const& model, bst_tree_t end) {
  Evaluate(ctx, m, out, model, 0, end, nullptr, 6);
}
#undef SLICE
}  // namespace

void InitOutPredictions(Context const* ctx, MetaInfo const& info, Predictions* out, Model const& model) {
  auto base = Intercept(model);
  out->SetDevice(ctx->Device());
  auto const& margin = info.base_margin_;
  if (margin.Size()) {
    CHECK_EQ(margin.Shape(0), info.num_row_);
    CHECK_EQ(margin.Shape(1), base.size());
    out->HostVector() = margin.Data()->ConstHostVector();
    return;
  }
  auto& result = out->HostVector();
  CHECK_LE(info.num_row_, SIZE_MAX / base.size());
  result.resize(info.num_row_ * base.size());
  CHECK(xgn_initial(base.data(), base.size(), result.data(), result.size()));
}
}  // namespace predictor

namespace interpretability::cpu_impl {
void ShapValues(Context const* ctx, DMatrix* m, HostDeviceVector<float>* out, gbm::GBTreeModel const& model,
                bst_tree_t end, std::vector<float> const* weights) {
  predictor::Evaluate(ctx, m, out, model, 0, end, weights, 2);
}
void ApproxFeatureImportance(Context const* ctx, DMatrix* m, HostDeviceVector<float>* out,
                             gbm::GBTreeModel const& model, bst_tree_t end,
                             std::vector<float> const* weights) {
  predictor::Evaluate(ctx, m, out, model, 0, end, weights, 3);
}
void ShapInteractionValues(Context const* ctx, DMatrix* m, HostDeviceVector<float>* out,
                           gbm::GBTreeModel const& model, bst_tree_t end,
                           std::vector<float> const* weights, bool approximate) {
  CHECK(!approximate) << "Approximate SHAP interactions are not supported";
  predictor::Evaluate(ctx, m, out, model, 0, end, weights, 4);
}
}  // namespace interpretability::cpu_impl

#ifdef XGBOOST_USE_CUDA
namespace interpretability::cuda_impl {
void ShapValues(Context const* ctx, DMatrix* m, HostDeviceVector<float>* out, gbm::GBTreeModel const& model,
                bst_tree_t end, std::vector<float> const* weights) {
  predictor::Evaluate(ctx, m, out, model, 0, end, weights, 2);
}
void ApproxFeatureImportance(Context const* ctx, DMatrix* m, HostDeviceVector<float>* out,
                             gbm::GBTreeModel const& model, bst_tree_t end,
                             std::vector<float> const* weights) {
  predictor::Evaluate(ctx, m, out, model, 0, end, weights, 3);
}
void ShapInteractionValues(Context const* ctx, DMatrix* m, HostDeviceVector<float>* out,
                           gbm::GBTreeModel const& model, bst_tree_t end,
                           std::vector<float> const* weights, bool approximate) {
  CHECK(!approximate) << "Approximate SHAP interactions are not supported";
  predictor::Evaluate(ctx, m, out, model, 0, end, weights, 4);
}
}  // namespace interpretability::cuda_impl

#endif
namespace predictor {
namespace {
using namespace interpretability::cpu_impl;
common::KernelRegistration<PredictBatchKernel> const batch{DeviceOrd::kCPU, Batch};
common::KernelRegistration<InplacePredictKernel> const inplace{DeviceOrd::kCPU, Inplace};
common::KernelRegistration<PredictLeafKernel> const leaf{DeviceOrd::kCPU, Leaf};
common::KernelRegistration<PredictContributionKernel> const shap{DeviceOrd::kCPU, ShapValues};
common::KernelRegistration<PredictApproxContributionKernel> const approx{DeviceOrd::kCPU,
                                                                        ApproxFeatureImportance};
common::KernelRegistration<PredictInteractionContributionsKernel> const interactions{
    DeviceOrd::kCPU, ShapInteractionValues};
#ifdef XGBOOST_USE_CUDA
common::KernelRegistration<PredictBatchKernel> const gpu_batch{DeviceOrd::kCUDA, Batch};
common::KernelRegistration<InplacePredictKernel> const gpu_inplace{DeviceOrd::kCUDA, Inplace};
common::KernelRegistration<PredictLeafKernel> const gpu_leaf{DeviceOrd::kCUDA, Leaf};
common::KernelRegistration<PredictContributionKernel> const gpu_shap{DeviceOrd::kCUDA, ShapValues};
common::KernelRegistration<PredictApproxContributionKernel> const gpu_approx{
    DeviceOrd::kCUDA, ApproxFeatureImportance};
common::KernelRegistration<PredictInteractionContributionsKernel> const gpu_interactions{
    DeviceOrd::kCUDA, ShapInteractionValues};
#endif
}  // namespace
}  // namespace predictor
}  // namespace xgboost
