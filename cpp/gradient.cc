#include "gradient.h"

#include "bridge.h"
#include "src/common/column_matrix.h"
#include "src/data/array_interface.h"
#include "xgb.h"

namespace xgboost {
namespace blood {
common::HistogramCuts Cuts(DMatrix const& matrix, bst_bin_t bins, common::Span<float const> hess,
                           bool quantile) {
  auto const& info = matrix.Info();
  auto cols = info.num_col_, rows = info.num_row_;
  common::HistogramCuts out{static_cast<bst_feature_t>(cols)};
  auto& cuts = out.cut_values_.HostVector();
  auto& ptr = out.cut_ptrs_.HostVector();
  auto ft = info.feature_types.ConstHostSpan();
  std::vector<uint32_t> categorical(cols);
  for (size_t f = 0; f < cols; ++f) categorical[f] = common::IsCat(ft, f);
  auto append = [&](uint64_t const* offsets, float const* values, size_t size) {
    cuts.resize(size);
    auto max_category = xgn_compact_cuts(offsets, cols + 1, values, size, categorical.data(), cols,
                                         ptr.data(), ptr.size(), cuts.data(), cuts.size());
    CHECK_GE(max_category, -1);
    cuts.resize(ptr.back());
    out.SetCategorical(max_category >= 0, max_category);
  };
  if (quantile) {
    char const *index, *values;
    Check(__real_XGDMatrixGetQuantileCut(Native(&matrix), "{}", &index, &values));
    ArrayInterface<1> p{StringView{index}}, v{StringView{values}};
    CHECK_EQ(p.Shape<0>(), cols + 1);
    append(static_cast<uint64_t const*>(p.data), static_cast<float const*>(v.data), v.Shape<0>());
    return out;
  }
  CHECK_GE(bins, 2);
  CHECK(!cols || rows <= SIZE_MAX / cols);
  float const* data;
  Check(xgblood_batch_data(Native(&matrix), rows, cols, &data));
  if (std::any_of(categorical.begin(), categorical.end(),
                  [](uint32_t value) { return value != 0; })) {
    CHECK(xgn_category_sizes(data, rows * cols, categorical.data(), cols))
        << "Invalid categorical values";
  }
  auto const& w = info.weights_.ConstHostVector();
  std::vector<float> weights;
  if (!w.empty() || !hess.empty()) {
    weights.resize(rows);
    auto const& groups = info.group_ptr_;
    CHECK(xgn_page_weights(groups.data(), groups.size(), w.data(), w.size(), hess.data(),
                           hess.size(), weights.data(), weights.size()));
  }
  size_t capacity = 0;
  for (auto n : categorical) {
    capacity += n ? n : std::min<size_t>(bins, std::max<size_t>(1, rows)) + 1;
  }
  std::vector<uint64_t> offsets(cols + 1);
  std::vector<float> values(capacity);
  auto n = xgn_public_cuts(data, rows * cols, bins, weights.data(), weights.size(),
                           categorical.data(), categorical.size(), offsets.data(), offsets.size(),
                           values.data(), values.size());
  CHECK_GT(n, 0);
  append(offsets.data(), values.data(), n);
  return out;
}
}  // namespace blood

void common::ColumnMatrix::InitStorage(GHistIndexMatrix const& page, double threshold) {
  auto n = page.Features();
  feature_offsets_ = MakeFixedVecWithMalloc(n + 1, size_t{});
  type_ = MakeFixedVecWithMalloc(n, kDenseColumn);
  static_assert(sizeof(ColumnType) == 1 && kSparseColumn == 1 && kDenseColumn == 0);
  auto const& cuts = page.cut.Ptrs();
  auto sparse =
      xgn_column_layout(page.hit_count.data(), page.hit_count.size(), cuts.data(), cuts.size(),
                        page.Size(), threshold, reinterpret_cast<uint8_t*>(type_.data()),
                        type_.size(), feature_offsets_.data(), feature_offsets_.size());
  CHECK_GE(sparse, 0);
  SetTypeSize(page.MaxNumBinPerFeat());
  auto size = feature_offsets_.back();
  index_ = MakeFixedVecWithMalloc(size * bins_type_size_, uint8_t{});
  if (sparse) row_ind_ = MakeFixedVecWithMalloc(size, size_t{});
  index_base_ = page.cut.Ptrs().data();
  any_missing_ = !page.IsDense();
  missing_ = MissingIndicator{any_missing_ ? size : 0, any_missing_};
  if (!sparse) row_ind_ = {};
  auto& flags = missing_.storage;
  CHECK(xgn_column_fill(page.row_ptr.data(), page.row_ptr.size(), page.data.data(),
                        page.data.size(), page.index.GetBinTypeSize(), page.IsDense(), cuts.data(),
                        cuts.size(), feature_offsets_.data(), feature_offsets_.size(),
                        reinterpret_cast<uint8_t const*>(type_.data()), type_.size(),
                        bins_type_size_, index_.data(), index_.size(), row_ind_.data(),
                        row_ind_.size(), flags.data(), flags.size()));
  num_nonzeros_ = {};
}

GHistIndexMatrix::GHistIndexMatrix(Context const* ctx, DMatrix* matrix, bst_bin_t bins,
                                   double threshold, bool sorted, common::Span<float const> hess)
    : GHistIndexMatrix(ctx, *blood::Rows(*matrix), matrix->Info().feature_types.ConstHostSpan(),
                       sorted ? common::SketchOnDMatrix(ctx, matrix, bins, true, hess)
                              : blood::Cuts(*matrix, bins, hess, false),
                       bins, matrix->IsDense(), threshold) {}

GHistIndexMatrix::GHistIndexMatrix(bst_idx_t samples, bst_idx_t start, common::HistogramCuts&& cuts,
                                   bst_bin_t bins, bool dense)
    : row_ptr{common::MakeFixedVecWithMalloc(samples + 1, size_t{})},
      hit_count{common::MakeFixedVecWithMalloc(cuts.TotalBins(), size_t{})},
      cut{std::move(cuts)},
      max_numeric_bins_per_feat{bins},
      base_rowid{start},
      columns_{std::make_unique<common::ColumnMatrix>()},
      isDense_{dense} {}

GHistIndexMatrix::GHistIndexMatrix(MetaInfo const& info, common::HistogramCuts&& cuts,
                                   bst_bin_t bins)
    : GHistIndexMatrix(info.num_row_, 0, std::move(cuts), bins, info.IsDense()) {}

GHistIndexMatrix::GHistIndexMatrix(Context const* ctx, SparsePage const& page,
                                   common::Span<FeatureType const> types,
                                   common::HistogramCuts cuts, bst_bin_t bins, bool dense,
                                   double threshold)
    : GHistIndexMatrix(page.Size(), page.base_rowid, std::move(cuts), bins, dense) {
  auto v = page.GetView();
  std::copy(v.offset.begin(), v.offset.end(), row_ptr.begin());
  ResizeIndex(ctx, v.data.size(), dense);
  if (dense) index.SetBinOffset(cut.Ptrs());
  std::vector<uint8_t> categorical;
  for (auto type : types) categorical.push_back(type == FeatureType::kCategorical);
  static_assert(sizeof(Entry) == sizeof(xgblood_PageEntry));
  CHECK(xgn_page_bins(reinterpret_cast<xgblood_PageEntry const*>(v.data.data()), v.data.size(),
                      cut.Ptrs().data(), cut.Ptrs().size(), cut.Values().data(),
                      cut.Values().size(), categorical.data(), categorical.size(), dense,
                      index.GetBinTypeSize(), data.data(), data.size(), hit_count.data(),
                      hit_count.size()));
  ResizeColumns(threshold);
}

void GHistIndexMatrix::ResizeIndex(Context const*, size_t n, bool dense) {
  auto bins = MaxNumBinPerFeat();
  auto width = !dense || bins > 65536 ? common::kUint32BinsTypeSize
               : bins > 256           ? common::kUint16BinsTypeSize
                                      : common::kUint8BinsTypeSize;
  auto bytes = common::MakeFixedVecWithMalloc(n * width, uint8_t{});
  if (data.size()) std::copy_n(data.begin(), std::min(bytes.size(), data.size()), bytes.begin());
  data = std::move(bytes);
  index = common::Index{data.ToSpan(), width};
}

void GHistIndexMatrix::ResizeColumns(double threshold) {
  columns_ = std::make_unique<common::ColumnMatrix>(*this, threshold);
}

template <typename Batch>
void GHistIndexMatrix::PushAdapterBatchColumns(Context const* ctx, Batch const& batch,
                                               float missing, size_t begin) {
  columns_->PushBatch(ctx->Threads(), batch, missing, *this, begin);
}

template void GHistIndexMatrix::PushAdapterBatchColumns(Context const*,
                                                        data::SparsePageAdapterBatch const&, float,
                                                        size_t);

common::ColumnMatrix const& GHistIndexMatrix::Transpose() const { return *columns_; }

bst_bin_t GHistIndexMatrix::GetGindex(size_t row, size_t col) const {
  CHECK_GE(row, base_rowid);
  CHECK_LT(row - base_rowid, Size());
  CHECK_LT(col, Features());
  return xgn_page_lookup(data.data(), data.size(), index.GetBinTypeSize(), RowIdx(row),
                         RowIdx(row + 1), IsDense(), col, cut.Ptrs()[col], cut.Ptrs()[col + 1]);
}

float GHistIndexMatrix::GetFvalue(size_t row, size_t col, bool categorical) const {
  auto bin = GetGindex(row, col);
  if (bin < 0) return NAN;
  if (categorical) return cut.Values().at(bin);
  return common::HistogramCuts::NumericBinValue(cut.Ptrs(), cut.Values(), col, bin);
}
}  // namespace xgboost
