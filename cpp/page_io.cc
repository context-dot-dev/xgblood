#include "gradient.h"
#include "src/common/column_matrix.h"
#include "src/data/gradient_index_format.h"
#include "src/data/gradient_index_page_source.h"

namespace dmlc {
DMLC_REGISTRY_ENABLE(::xgboost::data::SparsePageFormatReg<::xgboost::SparsePage>);
DMLC_REGISTRY_ENABLE(::xgboost::data::SparsePageFormatReg<::xgboost::CSCPage>);
DMLC_REGISTRY_ENABLE(::xgboost::data::SparsePageFormatReg<::xgboost::SortedCSCPage>);

}  // namespace dmlc

namespace xgboost {
namespace common {
size_t ColumnMatrix::Write(AlignedFileWriteStream* stream) const {
  size_t bytes = 0;
  auto put = [&](auto const& field) { bytes += WriteVec(stream, field); };
  put(index_);
  put(type_);
  put(row_ind_);
  put(feature_offsets_);
  put(missing_.storage);
  bytes += stream->Write(bins_type_size_);
  bytes += stream->Write(any_missing_);
  return bytes;
}

bool ColumnMatrix::Read(AlignedResourceReadStream* stream, uint32_t const* base) {
  if (!ReadVec(stream, &index_) || !ReadVec(stream, &type_) || !ReadVec(stream, &row_ind_) ||
      !ReadVec(stream, &feature_offsets_) || !ReadVec(stream, &missing_.storage) ||
      !stream->Read(&bins_type_size_) || !stream->Read(&any_missing_))
    return false;
  index_base_ = base;
  missing_.InitView();
  return feature_offsets_.size() == type_.size() + 1;
}
}  // namespace common

size_t GHistIndexMatrix::WriteColumnPage(common::AlignedFileWriteStream* out) const {
  return columns_->Write(out);
}
bool GHistIndexMatrix::ReadColumnPage(common::AlignedResourceReadStream* in) {
  return columns_->Read(in, cut.Ptrs().data());
}

namespace data {
template <class Page>
class AlignedPage : public SparsePageFormat<Page> {
 public:
  bool Read(Page* page, common::AlignedResourceReadStream* in) override {
    auto& ptr = page->offset.HostVector();
    auto& data = page->data.HostVector();
    data.clear();
    return common::ReadVec(in, &ptr) && !ptr.empty() && ptr[0] == 0 &&
           std::is_sorted(ptr.begin(), ptr.end()) && (!ptr.back() || common::ReadVec(in, &data)) &&
           data.size() == ptr.back() && in->Read(&page->base_rowid);
  }
  size_t Write(Page const& page, common::AlignedFileWriteStream* out) override {
    auto const& ptr = page.offset.ConstHostVector();
    auto const& data = page.data.ConstHostVector();
    CHECK(!ptr.empty() && ptr[0] == 0 && ptr.back() == data.size());
    auto bytes = common::WriteVec(out, ptr);
    if (!data.empty()) bytes += common::WriteVec(out, data);
    return bytes + out->Write(page.base_rowid);
  }
};

#define BLOOD_PAGE_FORMAT(T)                                           \
  DMLC_REGISTRY_REGISTER(SparsePageFormatReg<T>, T, raw).set_body([] { \
    return new AlignedPage<T>();                                       \
  })
BLOOD_PAGE_FORMAT(SparsePage);
BLOOD_PAGE_FORMAT(CSCPage);
BLOOD_PAGE_FORMAT(SortedCSCPage);
#undef BLOOD_PAGE_FORMAT

size_t GHistIndexRawFormat::Write(GHistIndexMatrix const& page,
                                  common::AlignedFileWriteStream* out) {
  auto bytes = common::WriteVec(out, page.row_ptr);
  bytes += out->Write(
      static_cast<std::underlying_type_t<common::BinTypeSize>>(page.index.GetBinTypeSize()));
  bytes += common::WriteVec(out, page.data);
  bytes += common::WriteVec(out, page.hit_count);
  bytes += out->Write(page.max_numeric_bins_per_feat);
  bytes += out->Write(page.base_rowid);
  bytes += out->Write(page.IsDense());
  return bytes + page.WriteColumnPage(out);
}

bool GHistIndexRawFormat::Read(GHistIndexMatrix* page, common::AlignedResourceReadStream* in) {
  std::underlying_type_t<common::BinTypeSize> width;
  bool dense;
  if (!common::ReadVec(in, &page->row_ptr) || !in->Read(&width) ||
      (width != 1 && width != 2 && width != 4) || !common::ReadVec(in, &page->data) ||
      !common::ReadVec(in, &page->hit_count) || !in->Read(&page->max_numeric_bins_per_feat) ||
      !in->Read(&page->base_rowid) || !in->Read(&dense))
    return false;
  if (!page->row_ptr.size() ||
      page->row_ptr[page->row_ptr.size() - 1] != page->data.size() / width ||
      page->hit_count.size() != cuts_.TotalBins())
    return false;
  page->cut = cuts_;
  page->SetDense(dense);
  page->index = common::Index{page->data.ToSpan(), static_cast<common::BinTypeSize>(width)};
  if (dense) page->index.SetBinOffset(page->cut.Ptrs());
  return page->ReadColumnPage(in);
}

void Cache::Commit() {
  if (written) return;
  for (size_t i = 1; i < offset.size(); ++i) offset[i] += offset[i - 1];
  written = true;
}

void GradientIndexPageSource::Fetch() {
  if (ReadCache()) return;
  if (!sync_ && count_) ++*source_;
  Context ctx;
  ctx.nthread = nthreads_;
  page_ = std::make_shared<GHistIndexMatrix>(&ctx, **source_, feature_types_, cuts_,
                                             max_bin_per_feat_, is_dense_,
                                             std::isnan(sparse_thresh_) ? 0.2 : sparse_thresh_);
  WriteCache();
}
}  // namespace data
}  // namespace xgboost
