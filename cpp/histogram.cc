#include "gradient.h"
#include "xgb.h"

namespace xgboost::common {
static_assert(sizeof(GradientPair) == 2 * sizeof(float));
static_assert(sizeof(GradientPairPrecise) == 2 * sizeof(double));

void IncrementHist(GHistRow dst, ConstGHistRow add, size_t begin, size_t end) {
  CHECK_LE(begin, end);
  CHECK_LE(end, std::min(dst.size(), add.size()));
  if (begin == end) return;
  auto n = 2 * (end - begin);
  CHECK(xgn_hist_reduce(reinterpret_cast<double*>(dst.data() + begin), n,
                        reinterpret_cast<const double*>(add.data() + begin), n, nullptr, 0));
}

void SubtractionHist(GHistRow dst, GHistRow a, GHistRow b, size_t begin, size_t end) {
  CHECK_LE(begin, end);
  CHECK_LE(end, std::min(dst.size(), std::min(a.size(), b.size())));
  if (begin == end) return;
  auto n = 2 * (end - begin);
  CHECK(xgn_hist_reduce(reinterpret_cast<double*>(dst.data() + begin), n,
                        reinterpret_cast<const double*>(a.data() + begin), n,
                        reinterpret_cast<const double*>(b.data() + begin), n));
}

template <bool missing>
void BuildHist(Span<GradientPair const> grad, Span<bst_idx_t const> rows,
               GHistIndexMatrix const& page, GHistRow out, bool, int32_t) {
  auto offsets = page.IsDense() ? page.Features() : 0;
  CHECK(xgn_hist_build(reinterpret_cast<float const*>(grad.data()), 2 * grad.size(), rows.data(),
                       rows.size(), page.base_rowid, page.row_ptr.data(), page.row_ptr.size(),
                       page.data.data(), page.data.size(), page.index.GetBinTypeSize(),
                       page.index.Offset(), offsets, reinterpret_cast<double*>(out.data()),
                       2 * out.size()));
}
template void BuildHist<true>(Span<GradientPair const>, Span<bst_idx_t const>,
                              GHistIndexMatrix const&, GHistRow, bool, int32_t);
template void BuildHist<false>(Span<GradientPair const>, Span<bst_idx_t const>,
                               GHistIndexMatrix const&, GHistRow, bool, int32_t);
}  // namespace xgboost::common

#include "src/tree/hist/expand_entry.h"
#include "src/tree/hist/histogram.h"
#include "src/tree/tree_view.h"

namespace xgboost::tree {
DMLC_REGISTER_PARAMETER(HistMakerTrainParam);

template <class Tree>
void AssignChildren(Tree const& tree, std::vector<CPUExpandEntry> const& candidates,
                    common::Span<bst_node_t> build, common::Span<bst_node_t> subtract) {
  CHECK_EQ(build.size(), candidates.size());
  CHECK_EQ(subtract.size(), candidates.size());
  std::vector<double> left, right;
  for (size_t i = 0; i < candidates.size(); ++i) {
    auto const& c = candidates[i];
    left.clear();
    right.clear();
    for (size_t j = 0; j < c.split.left_sum.size(); ++j)
      left.push_back(c.split.left_sum[j].GetHess());
    for (size_t j = 0; j < c.split.right_sum.size(); ++j)
      right.push_back(c.split.right_sum[j].GetHess());
    build[i] = tree.LeftChild(c.nid);
    subtract[i] = tree.RightChild(c.nid);
    if (xgn_hist_build_right(left.data(), left.size(), right.data(), right.size()))
      std::swap(build[i], subtract[i]);
  }
}
void AssignNodes(ScalarTreeView const& tree, std::vector<CPUExpandEntry> const& candidates,
                 common::Span<bst_node_t> build, common::Span<bst_node_t> subtract) {
  AssignChildren(tree, candidates, build, subtract);
}
void AssignNodes(MultiTargetTreeView const& tree, std::vector<CPUExpandEntry> const& candidates,
                 common::Span<bst_node_t> build, common::Span<bst_node_t> subtract) {
  AssignChildren(tree, candidates, build, subtract);
}
}  // namespace xgboost::tree
