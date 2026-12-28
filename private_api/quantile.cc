#include <xgboost/c_api.h>
#include <xgboost/context.h>
#include <xgboost/data.h>

#include "src/common/hist_util.h"
#include "src/common/quantile.h"
#include "xgb.h"

namespace xgboost::common {
namespace {
float Weight(MetaInfo const& info, bool grouped, Span<float const> hess, size_t row) {
  CHECK_LT(row, info.num_row_);
  auto idx = row;
  if (grouped && info.weights_.Size()) {
    auto const& groups = info.group_ptr_;
    CHECK(!groups.empty() && groups.front() == 0 && groups.back() == info.num_row_);
    idx = std::upper_bound(groups.begin(), groups.end(), row) - groups.begin() - 1;
  }
  if (!hess.empty()) CHECK_LT(row, hess.size());
  return info.GetWeight(idx) * (hess.empty() ? 1.0f : hess[row]);
}

void Share(std::vector<float> const& local, std::vector<float>* all, std::vector<uint64_t>* offsets) {
  offsets->push_back(0);
  int world = XGCommunicatorGetWorldSize();
  for (int root = 0; root < world; ++root) {
    uint64_t n = local.size();
    if (world > 1) CHECK_EQ(XGCommunicatorBroadcast(&n, sizeof(n), root), 0) << XGBGetLastError();
    auto start = all->size();
    CHECK_LE(n, all->max_size() - start);
    all->resize(start + n);
    if (root == XGCommunicatorGetRank()) std::copy(local.begin(), local.end(), all->begin() + start);
    if (world > 1 && n)
      CHECK_EQ(XGCommunicatorBroadcast(all->data() + start, n * sizeof(float), root), 0)
          << XGBGetLastError();
    offsets->push_back(all->size());
  }
}
}  // namespace

HostSketchContainer::HostSketchContainer(Context const* ctx, bst_bin_t bins,
                                         Span<FeatureType const> types,
                                         std::vector<bst_idx_t> sizes, bool grouped)
    : feature_types_(types.begin(), types.end()), columns_size_{std::move(sizes)},
      max_bins_{bins}, use_group_ind_{grouped}, n_threads_{ctx->Threads()} {
  CHECK_GE(bins, 2);
  CHECK(types.empty() || types.size() == columns_size_.size());
  categories_.resize(columns_size_.size());
  for (size_t j = 0; j < columns_size_.size(); ++j) {
    auto size = std::max<size_t>(1, columns_size_[j]);
    has_categorical_ |= IsCat(feature_types_, j);
    sketches_.emplace_back(size, SketchEpsilon(bins, size));
  }
}

void HostSketchContainer::PushRowPage(SparsePage const& page, MetaInfo const& info,
                                      Span<float const> hess) {
  auto rows = page.GetView();
  for (size_t r = 0; r < page.Size(); ++r) {
    float w = Weight(info, use_group_ind_, hess, r + page.base_rowid);
    for (auto const& e : rows[r]) {
      auto col = e.index;
      CHECK_LT(col, sketches_.size());
      if (IsCat(feature_types_, col))
        categories_[col].insert(e.fvalue);
      else
        sketches_[col].Push(e.fvalue, w);
    }
  }
}

void HostSketchContainer::PushColPage(SparsePage const& page, MetaInfo const& info,
                                      Span<float const> hess) {
  auto columns = page.GetView();
  CHECK_EQ(page.Size(), sketches_.size());
  for (size_t col = 0; col < page.Size(); ++col) {
    for (auto const& e : columns[col]) {
      if (IsCat(feature_types_, col))
        categories_[col].insert(e.fvalue);
      else
        sketches_[col].Push(e.fvalue, Weight(info, use_group_ind_, hess, e.index));
    }
  }
}

HistogramCuts HostSketchContainer::MakeCuts(Context const*, MetaInfo const&) {
  HistogramCuts out(sketches_.size());
  auto& values = out.cut_values_.HostVector();
  auto& ptr = out.cut_ptrs_.HostVector();
  float highest = -1;
  for (size_t col = 0; col < sketches_.size(); ++col) {
    std::vector<uint64_t> offsets;
    std::vector<float> local, all;
    if (IsCat(feature_types_, col)) {
      local.assign(categories_[col].begin(), categories_[col].end());
      Share(local, &all, &offsets);
      std::sort(all.begin(), all.end());
      all.erase(std::unique(all.begin(), all.end()), all.end());
      if (all.empty()) all.push_back(0);
      values.insert(values.end(), all.begin(), all.end());
      highest = std::max(highest, all.back());
    } else {
      auto summary = sketches_[col].GetSummary(max_bins_ * 8ul);
      for (auto const& e : summary.Entries())
        local.insert(local.end(), {e.value, e.wmin, e.rmin, e.rmax});
      Share(local, &all, &offsets);
      auto start = values.size();
      values.resize(start + max_bins_);
      auto count = xgn_merge_cuts(all.data(), all.size(), offsets.data(), offsets.size(), max_bins_,
                                  values.data() + start, max_bins_);
      CHECK_GT(count, 0);
      values.resize(start + count);
    }
    CHECK_LE(values.size(), UINT32_MAX);
    ptr[col + 1] = values.size();
  }
  out.SetCategorical(has_categorical_, highest);
  return out;
}

HistogramCuts SketchOnDMatrix(Context const* ctx, DMatrix* matrix, bst_bin_t bins, bool sorted,
                              Span<float const> hess) {
  auto const& info = matrix->Info();
  std::vector<bst_idx_t> sizes(info.num_col_, info.num_row_);
  HostSketchContainer sketch(ctx, bins, info.feature_types.ConstHostSpan(), std::move(sizes),
                             HostSketchContainer::UseGroup(info));
  if (sorted) {
    for (auto const& page : matrix->GetBatches<SortedCSCPage>(ctx))
      sketch.PushColPage(page, info, hess);
  } else {
    for (auto const& page : matrix->GetBatches<SparsePage>(ctx))
      sketch.PushRowPage(page, info, hess);
  }
  return sketch.MakeCuts(ctx, info);
}
}  // namespace xgboost::common
