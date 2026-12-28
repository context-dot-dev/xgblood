#include "kernels.cuh"
#include "private-kernels.h"
#include "src/collective/aggregator.h"
#include "src/tree/gpu_hist/histogram.cuh"

namespace xgboost::tree {
std::size_t HistShmemBytes(std::int32_t device) {
  return std::min<std::size_t>(96 * 1024, dh::MaxSharedMemoryOptin(device));
}

bst_idx_t cuda_impl::SliceSegment(bst_idx_t total, size_t tile, size_t blocks, bst_target_t width,
                                  size_t bytes, uint32_t bits) {
  auto n = xgn_segment_size(total, tile, blocks, width, bytes, bits);
  CHECK_GT(n, 0);
  return n;
}

template <typename Page>
void GatherBins(cudaStream_t stream, Page page, common::Span<uint32_t const> rows, size_t start,
                size_t n, bst_bin_t* data) {
  dh::LaunchN(n, stream, [=] __device__(size_t j) {
    auto row = rows[(start + j) / page.row_stride] - page.base_rowid;
    data[j] = page.GetEntryBin(row, (start + j) % page.row_stride);
  });
}

struct HistKernel {
  dh::DeviceUVector<bst_bin_t> entries;
};

DeviceHistogramBuilder::DeviceHistogramBuilder() : p_impl_{std::make_unique<HistKernel>()} {
  monitor_.Init("DeviceHistogramBuilder");
}
DeviceHistogramBuilder::~DeviceHistogramBuilder() = default;

void DeviceHistogramBuilder::Reset(Context const*, size_t max_cached, bst_bin_t bins, bool) {
  hist_.Reset(bins, max_cached);
}

void DeviceHistogramBuilder::BuildHistogram(
    Context const* ctx, EllpackAccessor const& matrix, FeatureGroups const& groups,
    common::Span<GradientPairInt64 const> pairs, common::Span<uint32_t const> rows,
    common::Span<GradientPairInt64> bins) {
  BuildHistogram(ctx, matrix, groups, linalg::MakeTensorView(ctx, linalg::kF, pairs, pairs.size(), 1),
                 {rows}, {bins});
}

void DeviceHistogramBuilder::BuildHistogram(
    Context const* ctx, EllpackAccessor const& matrix, FeatureGroups const&,
    linalg::MatrixView<GradientPairInt64 const> pairs,
    std::vector<common::Span<uint32_t const>> const& subsets,
    std::vector<common::Span<GradientPairInt64>> const& hists) {
  CHECK(pairs.FContiguous());
  CHECK_EQ(subsets.size(), hists.size());
  auto stream = ctx->CUDACtx()->Stream();
  std::visit([&](auto page) {
    auto& entries = p_impl_->entries;
    for (size_t i = 0; i < subsets.size(); ++i) {
      auto rows = subsets[i];
      auto dst = hists[i];
      auto total = rows.size() * page.row_stride;
      if (!total) continue;
      CHECK_EQ(dst.size(), page.gidx_fvalue_map.size() * pairs.Shape(1));
      // ELLPACK's public storage accessor handles page boundaries and variable-width
      // fields. Stage only a bounded tile before the Blood histogram kernel.
      entries.resize(std::min<size_t>(total, 1 << 22));
      auto data = entries.data();
      for (size_t start = 0; start < total; start += entries.size()) {
        auto n = std::min<size_t>(entries.size(), total - start);
        GatherBins(stream, page, rows, start, n, data);
        blood::Launch(ctx, "build_bins", n, data, n, start, size_t(page.row_stride), rows.data(),
                      rows.size(), pairs.Values().data(), 2 * pairs.Size(), pairs.Shape(0),
                      pairs.Shape(1), dst.data(), 2 * dst.size());
      }
    }
  }, matrix);
}

void DeviceHistogramBuilder::AllReduceHist(Context const* ctx, bst_node_t index, size_t count) {
  auto hist = hist_.GetNodeHistogram(index);
  auto scalars = linalg::MakeVec(reinterpret_cast<int64_t*>(hist.data()), 2 * hist.size() * count,
                                  ctx->Device());
  collective::SafeColl(collective::GlobalSum(ctx, scalars));
}

void DeviceHistogramStorage::AllocateChildren(Context const* ctx,
                                              common::Span<bst_node_t const> parents,
                                              std::vector<bst_node_t> const& build,
                                              common::Span<bst_node_t const> siblings) {
  CHECK_EQ(build.size(), parents.size());
  CHECK_EQ(siblings.size(), parents.size());
  auto order = build;
  std::vector<bst_node_t> overflow;
  for (size_t i = 0; i < parents.size(); ++i) {
    if (!HistogramExists(parents[i]))
      order.push_back(siblings[i]);
    else if (overflow_nidx_map_.count(parents[i]))
      overflow.push_back(siblings[i]);
  }
  if (!FitsInCache(order.size())) order.insert(order.end(), overflow.begin(), overflow.end());
  AllocateHistograms(ctx, order);
}

std::vector<bst_node_t> DeviceHistogramBuilder::SubtractHist(
    Context const* ctx, common::Span<bst_node_t const> parents, common::Span<bst_node_t const> build,
    common::Span<bst_node_t const> siblings) {
  CHECK_EQ(build.size(), parents.size());
  CHECK_EQ(siblings.size(), parents.size());
  std::vector<bst_node_t> pending;
  for (size_t i = 0; i < parents.size(); ++i) {
    auto dst = hist_.ReuseParent(parents[i], siblings[i]);
    if (dst.empty()) {
      pending.push_back(siblings[i]);
      continue;
    }
    auto child = GetNodeHistogram(build[i]);
    blood::Launch(ctx, "subtract_bins", 2 * dst.size(), child.data(), 2 * child.size(), dst.data(),
                  2 * dst.size());
  }
  return pending;
}
}  // namespace xgboost::tree
