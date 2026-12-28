#include "plugin/sycl/data/gradient_index.h"
#include "plugin/sycl/device_manager.h"
#include "src/common/optional_weight.h"
#include "xgb.h"

namespace xgboost::sycl::common {
void GHistIndexMatrix::ResizeIndex(::sycl::queue* queue, size_t n) {
  auto width = static_cast<BinTypeSize>(xgn_sycl_index_width(isDense_, max_num_bins));
  index.SetBinTypeSize(width);
  index.Resize(queue, n * width);
}

void GHistIndexMatrix::Init(::sycl::queue* queue, Context const* ctx, DMatrix* matrix, int limit) {
  CHECK_GT(limit, 1);
  auto const& info = matrix->Info();
  nfeatures = info.num_col_;
  isDense_ = matrix->IsDense();
  max_num_bins = limit;
  cut = xgboost::common::SketchOnDMatrix(ctx, matrix, limit);
  cut.SetDevice(ctx->Device());
  auto const& ptr = cut.Ptrs();
  auto const& values = cut.Values();
  nbins = values.size();
  min_num_bins = xgn_sycl_min_bins(ptr.data(), ptr.size());
  std::vector<uint8_t> categories;
  for (auto type : info.feature_types.ConstHostVector()) categories.push_back(type == FeatureType::kCategorical);
  row_stride = isDense_ ? nfeatures : 0;
  if (!isDense_) {
    for (auto const& page : matrix->GetBatches<SparsePage>()) {
      auto const& offsets = page.offset.ConstHostVector();
      row_stride = xgn_sycl_page_stride(offsets.data(), offsets.size(), row_stride);
    }
  }
  ResizeIndex(queue, info.num_row_ * row_stride);
  auto width = index.GetBinTypeSize();
  hit_count.SetDevice(ctx->Device());
  auto& hits = hit_count.HostVector();
  hits.assign(nbins, 0);
  for (auto const& page : matrix->GetBatches<SparsePage>()) {
    auto view = page.GetView();
    if (!page.Size() || !row_stride) continue;
    static_assert(sizeof(Entry) == sizeof(xgblood_PageEntry));
    auto bytes = view.data.size() * width;
    std::vector<uint32_t> codes((bytes + 3) / 4);
    CHECK(xgn_page_bins(reinterpret_cast<xgblood_PageEntry const*>(view.data.data()), view.data.size(),
                        ptr.data(), ptr.size(), values.data(), values.size(), categories.data(),
                        categories.size(), isDense_, width, reinterpret_cast<uint8_t*>(codes.data()),
                        bytes, hits.data(), hits.size()));
    if (isDense_) {
      CHECK_EQ(view.data.size(), page.Size() * row_stride);
    } else {
      std::vector<uint32_t> padded(page.Size() * row_stride);
      CHECK(xgn_sycl_pad(view.offset.data(), view.offset.size(), codes.data(), codes.size(),
                         nbins, padded.data(), padded.size()));
      codes.swap(padded);
    }
    queue->memcpy(index.data<uint8_t>() + page.base_rowid * row_stride * width, codes.data(),
                  page.Size() * row_stride * width).wait_and_throw();
  }
}
}  // namespace xgboost::sycl::common

namespace xgboost {
namespace {
std::vector<float> ReadFloat(::sycl::queue* queue, float const* data, size_t n) {
  std::vector<float> host(n);
  if (n) queue->memcpy(host.data(), data, n * sizeof(float)).wait_and_throw();
  return host;
}
}  // namespace

namespace sycl::linalg {
void SmallHistogram(Context const* ctx, xgboost::linalg::MatrixView<float const> ids,
                    xgboost::common::OptionalWeights const& weights,
                    xgboost::linalg::VectorView<float> bins) {
  DeviceManager manager;
  auto queue = manager.GetQueue(ctx->Device());
  auto values = ReadFloat(queue, ids.Values().data(), ids.Size());
  auto w = ReadFloat(queue, weights.Data(), weights.Size());
  auto counts = ReadFloat(queue, bins.Values().data(), bins.Size());
  CHECK(xgn_sycl_histogram(values.data(), values.size(), w.data(), w.size(), weights.dft,
                           counts.data(), counts.size()));
  if (!counts.empty())
    queue->memcpy(bins.Values().data(), counts.data(), counts.size() * sizeof(float)).wait_and_throw();
}
}  // namespace sycl::linalg

namespace common::sycl_impl {
double SumOptionalWeights(Context const* ctx, OptionalWeights const& weights) {
  sycl::DeviceManager manager;
  auto values = ReadFloat(manager.GetQueue(ctx->Device()), weights.Data(), weights.Size());
  return xgn_sum(values.data(), values.size());
}
}  // namespace common::sycl_impl
}  // namespace xgboost
