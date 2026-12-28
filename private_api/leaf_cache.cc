#include <xgboost/context.h>
#include <xgboost/tree_model.h>

#include "src/common/kernel.h"
#include "src/predictor/prediction_kernel.h"
#include "src/tree/tree_view.h"
#include "xgb.h"
#ifdef XGBOOST_USE_CUDA
#include "../cuda/private.h"
#endif

namespace xgboost::predictor {
namespace {
void PredictFromLeafIds(Context const*, common::Span<HostDeviceVector<bst_node_t> const> positions,
                        common::Span<RegTree const*> trees, linalg::MatrixView<float> output) {

  CHECK_EQ(positions.size(), trees.size());
  auto out = output.Values();
  for (std::size_t t = 0; t < trees.size(); ++t) {
    auto tree = trees[t];
    auto ids = positions[t].ConstHostSpan();
    auto width = output.Shape(1);
    CHECK_EQ(ids.size(), output.Shape(0));
    CHECK_EQ(width, tree->NumTargets());
    std::vector<float> leaves(tree->NumNodes() * width);
    if (tree->IsMultiTarget()) {
      auto view = tree->HostMtView();
      for (bst_node_t i = 0; i < tree->NumNodes(); ++i) {
        if (!view.IsLeaf(i)) continue;
        auto values = view.LeafValue(i);
        for (std::size_t k = 0; k < width; ++k) leaves[i * width + k] = values(k);
      }
    } else {
      auto view = tree->HostScView();
      for (bst_node_t i = 0; i < tree->NumNodes(); ++i)
        if (view.IsLeaf(i)) leaves[i] = view.LeafValue(i);
    }
#ifdef XGBOOST_USE_CUDA
    if (output.Device().IsCUDA()) {
      CHECK_EQ(xgblood_cuda_leaf(output.Device().ordinal, ids.data(), ids.size(), leaves.data(),
                                 leaves.size(), width, output.Stride(0), output.Stride(1),
                                 out.data(), out.size()), 0) << XGBGetLastError();
      continue;
    }
#endif
    CHECK(xgn_leaf_cache(ids.data(), ids.size(), leaves.data(), leaves.size(), width,
                         output.Stride(0), output.Stride(1), out.data(), out.size()));
  }
}

common::KernelRegistration<PredictFromLeafIdsKernel> const kLeafCache{DeviceOrd::kCPU,
                                                                     &PredictFromLeafIds};
#ifdef XGBOOST_USE_CUDA
common::KernelRegistration<PredictFromLeafIdsKernel> const kGpuLeafCache{DeviceOrd::kCUDA,
                                                                        &PredictFromLeafIds};
#endif
}  // namespace
}  // namespace xgboost::predictor
