#include <dmlc/registry.h>
#include <xgboost/c_api.h>

#include "src/common/kernel.h"
#include "src/objective/absolute_error_obj.h"
#include "src/objective/hinge.h"
#include "src/objective/multiclass_obj.h"
#include "src/objective/pseudohuber_obj.h"
#include "src/objective/quantile_obj.h"
#include "xgb.h"

namespace xgboost::sycl::obj {
DMLC_REGISTRY_FILE_TAG(absolute_error_kernel_sycl);
DMLC_REGISTRY_FILE_TAG(hinge_kernel_sycl);
DMLC_REGISTRY_FILE_TAG(multiclass_kernel_sycl);
DMLC_REGISTRY_FILE_TAG(pseudohuber_kernel_sycl);
DMLC_REGISTRY_FILE_TAG(quantile_kernel_sycl);
}  // namespace xgboost::sycl::obj

namespace xgboost::obj {
namespace {
using Scores = HostDeviceVector<float>;
using Gradients = linalg::Matrix<GradientPair>;
using Labels = linalg::Matrix<float>;
#define SLICE(v) (v).data(), (v).size()

template <typename T>
void Upload(Context const* ctx, HostDeviceVector<T>* out) {
  out->SetDevice(ctx->Device());
  if (out->Size()) out->ConstDevicePointer();
}

void Gradient(Context const* ctx, Scores const& scores, MetaInfo const& info, size_t width,
              Gradients* output, uint32_t kind, float slope = 1,
              std::vector<float> const& levels = {}) {
  CHECK_GT(width, 0);
  CHECK_EQ(scores.Size(), info.num_row_ * width);
  xgblood_Params p{};
  p.objective = kind;
  p.scale = 1;
  p.slope = slope;
  auto const& labels = info.labels.Data()->ConstHostVector();
  auto const& weights = info.weights_.ConstHostVector();
  std::vector<float> pairs(2 * scores.Size());
  CHECK_EQ(xgn_objective(SLICE(scores.ConstHostVector()), SLICE(labels), SLICE(weights), width,
                         &p, SLICE(levels), SLICE(pairs)), 1);
  output->Reshape(info.num_row_, width);
  auto& out = output->Data()->HostVector();
  for (size_t i = 0; i < out.size(); ++i) out[i] = GradientPair{pairs[2 * i], pairs[2 * i + 1]};
  Upload(ctx, output->Data());
}

void Intercept(Context const* ctx, MetaInfo const& info, int64_t classes, linalg::Vector<float>* out) {
  CHECK_GT(classes, 1);
  auto const& labels = info.labels.Data()->ConstHostVector();
  auto const& w = info.weights_.ConstHostVector();
  std::vector<float> counts(classes);
  CHECK(xgn_sycl_histogram(SLICE(labels), SLICE(w), 1, SLICE(counts)));
  double total = w.empty() ? labels.size() : xgn_sum(SLICE(w));
  if (XGCommunicatorGetWorldSize() > 1) {
    CHECK_EQ(XGCommunicatorAllreduce(SLICE(counts), 1, 2), 0) << XGBGetLastError();
    CHECK_EQ(XGCommunicatorAllreduce(&total, 1, 2, 2), 0) << XGBGetLastError();
  }
  out->Reshape(classes);
  CHECK(xgn_sycl_intercept(SLICE(counts), total, SLICE(out->Data()->HostVector())));
  Upload(ctx, out->Data());
}

template <typename Kernel>
void Register(typename Kernel::Signature* fn) {
  common::KernelRegistration<Kernel>{{DeviceOrd::kSyclDefault, DeviceOrd::kSyclCPU, DeviceOrd::kSyclGPU}, fn};
}

auto const registered = [] {
  Register<HingeGradientKernel>([](Context const* ctx, Scores const& pred, MetaInfo const& info,
                                  bst_target_t n, HingeLoss, Gradients* out) {
    Gradient(ctx, pred, info, n, out, 4);
  });
  Register<HingePredTransformKernel>([](Context const* ctx, Scores* pred, HingeLoss) {
    CHECK(xgn_transform(SLICE(pred->HostVector()), 1, 4));
    Upload(ctx, pred);
  });
  Register<HingeValidationKernel>([](Context const*, Labels const& labels, HingeLabelCheck) {
    return xgn_labels(SLICE(labels.Data()->ConstHostVector()), 1, 4, -1, false);
  });
  Register<AbsoluteErrorGradientKernel>([](Context const* ctx, Scores const& pred,
                                          MetaInfo const& info, bst_target_t n, Gradients* out) {
    Gradient(ctx, pred, info, n, out, 10);
  });
  Register<PseudoHuberGradientKernel>([](Context const* ctx, Scores const& pred, MetaInfo const& info,
                                        bst_target_t n, PseudoHuberGradient loss, Gradients* out) {
    Gradient(ctx, pred, info, n, out, 6, loss.slope);
  });
  Register<QuantileGradientKernel>([](Context const* ctx, Scores const& pred, MetaInfo const& info,
                                     bst_target_t n, Scores const& alpha, Gradients* out) {
    Gradient(ctx, pred, info, n, out, 11, 1, alpha.ConstHostVector());
  });
  Register<QuantileTransformKernel>([](Context const* ctx, Scores* pred, size_t n) {
    CHECK(xgn_transform(SLICE(pred->HostVector()), n, 7));
    Upload(ctx, pred);
  });
  Register<MulticlassGradientKernel>([](Context const* ctx, Scores const& pred, MetaInfo const& info,
                                       int64_t n, Gradients* out) {
    CHECK_GT(n, 1);
    Gradient(ctx, pred, info, n, out, 2);
  });
  Register<MulticlassValidationKernel>([](Context const*, Labels const& labels, MulticlassLabelCheck check) {
    return check.n_classes > 1 && xgn_labels(SLICE(labels.Data()->ConstHostVector()),
                                             check.n_classes, 2, -1, false);
  });
  Register<MulticlassTransformKernel>([](Context const* ctx, Scores* pred, int32_t n, bool probability) {
    CHECK_GT(n, 1);
    if (probability) {
      CHECK(xgn_transform(SLICE(pred->HostVector()), n, 2));
    } else {
      CHECK(xgn_class(SLICE(pred->HostVector()), n));
      pred->Resize(pred->Size() / n);
    }
    Upload(ctx, pred);
  });
  Register<MulticlassInitEstimationKernel>(&Intercept);
  Register<MulticlassCenterKernel>([](Context const* ctx, Scores* pred, MulticlassCenter center) {
    xgn_sycl_center(SLICE(pred->HostVector()), center.mean);
    Upload(ctx, pred);
  });
  return true;
}();
#undef SLICE
}  // namespace
}  // namespace xgboost::obj
