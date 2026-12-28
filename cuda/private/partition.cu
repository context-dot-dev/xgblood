#include "kernels.cuh"
#include "private-kernels.h"
#include "src/common/hist_util.h"
#include "src/tree/gpu_hist/feature_groups.cuh"
#include "src/tree/gpu_hist/row_partitioner.cuh"

namespace xgboost::tree {
FeatureGroups::FeatureGroups(common::HistogramCuts const& cuts, bool dense, std::size_t bytes) {
  auto const& ptr = cuts.Ptrs();
  auto& features = feature_segments.HostVector();
  auto& bins = bin_segments.HostVector();
  features.resize(ptr.size() + 1);
  bins.resize(ptr.size() + 1);
  auto count = xgn_feature_groups(ptr.data(), ptr.size(),
                                  dense ? bytes / sizeof(GradientPairInt64) : UINT64_MAX,
                                  features.data(), features.size(), bins.data(), bins.size());
  CHECK_GE(count, 2);
  features.resize(count);
  bins.resize(count);
  max_group_bins = 0;
  for (size_t i = 1; i < count; ++i)
    max_group_bins = std::max(max_group_bins, bins[i] - bins[i - 1]);
}

void FeatureGroups::InitSingle(common::HistogramCuts const& cuts) {
  max_group_bins = cuts.TotalBins();
  feature_segments.HostVector() = {0, static_cast<bst_feature_t>(cuts.Ptrs().size() - 1)};
  bin_segments.HostVector() = {0, max_group_bins};
}

void RowPartitioner::Reset(Context const* ctx, bst_idx_t rows, bst_idx_t offset) {
  CHECK_LE(rows, UINT32_MAX);
  CHECK_LE(offset, UINT32_MAX - rows + (rows != 0));
  for (auto& buf : ridx_) buf.resize(rows);
  n_nodes_ = 1;
  ridx_segments_.assign(1, NodePositionInfo{Segment{0, static_cast<RowIndexT>(rows)}});
  blood::Launch(ctx, "row_ids", rows, uint64_t{offset}, Buffers()[0].data(), size_t{rows});
}

RowPartitioner::~RowPartitioner() = default;

common::Span<RowPartitioner::RowIndexT const> RowPartitioner::GetRows(bst_node_t index) {
  auto const& entry = ridx_segments_.at(index);
  return Buffers()[entry.buffer].subspan(entry.segment.begin, entry.segment.Size());
}

std::vector<RowPartitioner::RowIndexT> RowPartitioner::GetRowsHost(bst_node_t index) {
  auto rows = GetRows(index);
  std::vector<RowIndexT> host(rows.size());
  dh::CopyDeviceSpanToVector(&host, rows);
  return host;
}
}  // namespace xgboost::tree
