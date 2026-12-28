#include "src/common/io.h"
#include "src/data/ellpack_page.h"
#include "src/data/gradient_index.h"
#include "src/data/quantile_dmatrix.h"

namespace xgboost::common {
void HistogramCuts::Save(AlignedFileWriteStream* out) const {
  CHECK(WriteVec(out, Ptrs()));
  CHECK(WriteVec(out, Values()));
  CHECK(out->Write(has_categorical_));
  CHECK(out->Write(max_cat_));
}

HistogramCuts* HistogramCuts::Load(AlignedResourceReadStream* in) {
  auto cuts = std::make_unique<HistogramCuts>(0);
  CHECK(ReadVec(in, &cuts->cut_ptrs_.HostVector()));
  CHECK(ReadVec(in, &cuts->cut_values_.HostVector()));
  CHECK(in->Read(&cuts->has_categorical_));
  CHECK(in->Read(&cuts->max_cat_));
  CHECK_EQ(cuts->Ptrs().back(), cuts->Values().size());
  return cuts.release();
}
}  // namespace xgboost::common

namespace xgboost::data {
bool BatchCatsIsRef(DMatrixProxy const* proxy) {
  if (proxy->Device().IsCUDA()) return cuda_impl::BatchCatsIsRef(proxy);
  auto adapter = proxy->Adapter();
  auto columns = std::any_cast<std::shared_ptr<ColumnarAdapter>>(&adapter);
  return columns && (*columns)->HasRefCategorical();
}

void GetCutsFromRef(Context const* ctx, std::shared_ptr<DMatrix> ref, bst_feature_t columns,
                    BatchParam options, common::HistogramCuts* result) {
  CHECK(ref && result);
  CHECK_EQ(columns, ref->Info().num_col_);
  options.forbid_regen = true;
  auto hist = ref->PageExists<GHistIndexMatrix>();
  auto ellpack = ref->PageExists<EllpackPage>();
  if (ellpack != hist ? ellpack : ctx->IsCUDA()) {
    *result = (*ref->GetBatches<EllpackPage>(ctx, options).begin()).Cuts();
  } else {
    *result = (*ref->GetBatches<GHistIndexMatrix>(ctx, options).begin()).Cuts();
  }
}
}  // namespace xgboost::data
