#include "plugin/sycl/tree/hist_updater.h"
#include "xgb.h"

namespace xgboost::sycl::tree {
namespace {
template <typename T>
std::vector<uint32_t> ReadBins(::sycl::queue* queue, common::Index const& index) {
  std::vector<T> data(index.Size());
  if (!data.empty()) {
    queue->memcpy(data.data(), index.data<T>(), data.size() * sizeof(T)).wait_and_throw();
  }
  return {data.begin(), data.end()};
}

xgblood_Params Options(xgboost::tree::TrainParam const& param) {
  xgblood_Params p{};
  p.depth = param.max_depth ? param.max_depth : 63;
  p.max_bins = param.max_bin;
  p.max_leaves = param.max_leaves;
  p.eta = 1;
  p.parallel = 1;
  p.lambda = param.reg_lambda;
  p.alpha = param.reg_alpha;
  p.gamma = param.min_split_loss;
  p.child = param.min_child_weight;
  p.delta = param.max_delta_step;
  p.subsample = param.subsample;
  p.by_tree = param.colsample_bytree;
  p.by_level = param.colsample_bylevel;
  p.by_node = param.colsample_bynode;
  p.lossguide = param.grow_policy;
  return p;
}

void Expand(::sycl::queue* queue, xgboost::tree::TrainParam const& param,
            common::GHistIndexMatrix const& matrix, RegTree* tree,
            HostDeviceVector<GradientPair> const& gradients) {
  auto const& cuts = matrix.cut.cut_values_.ConstHostVector();
  auto const& offsets = matrix.cut.cut_ptrs_.ConstHostVector();
  auto const& index = matrix.index;
  auto bins = index.GetBinTypeSize() == sizeof(uint8_t) ? ReadBins<uint8_t>(queue, index)
            : index.GetBinTypeSize() == sizeof(uint16_t) ? ReadBins<uint16_t>(queue, index)
                                                         : ReadBins<uint32_t>(queue, index);
  std::vector<float> pairs(2 * gradients.Size());
  static_assert(sizeof(GradientPair) == 2 * sizeof(float));
  queue->memcpy(pairs.data(), gradients.ConstDevicePointer(), pairs.size() * sizeof(float))
      .wait_and_throw();
  auto p = Options(param);
  auto leaves = std::min(gradients.Size(), size_t{1} << std::min(63u, p.depth));
  if (p.max_leaves) leaves = std::min<size_t>(leaves, p.max_leaves);
  CHECK_GT(leaves, 0);
  std::vector<xgblood_Node> nodes(2 * leaves - 1);
  auto count = xgn_sycl_expand(bins.data(), bins.size(), offsets.data(), offsets.size(),
                               cuts.data(), cuts.size(), pairs.data(), pairs.size(),
                               matrix.IsDense(), &p, nodes.data(), nodes.size());
  CHECK_GT(count, 0);
  tree->SetRoot(nodes[0].weight, nodes[0].cover);
  std::vector<bst_node_t> parents(count / 2);
  for (size_t i = 0; i < count; ++i) {
    if (nodes[i].left != -1) parents.at(nodes[i].left / 2) = i;
  }
  for (auto i : parents) {
    auto const& n = nodes[i];
    auto const& l = nodes.at(n.left);
    auto const& r = nodes.at(n.right);
    tree->Expand({{i, static_cast<bst_feature_t>(n.feature), n.value, bool(n.default_left & 1)},
                  {n.weight, n.cover}, {l.weight, l.cover}, {r.weight, r.cover}, n.gain});
  }
}
}  // namespace

using Matrix = common::GHistIndexMatrix;
using Pairs = HostDeviceVector<GradientPair>;

template <typename T>
void HistUpdater<T>::SetHistSynchronizer(HistSynchronizer<T>* sync) {
  hist_synchronizer_.reset(sync);
}

template <typename T>
void HistUpdater<T>::SetHistRowsAdder(HistRowsAdder<T>* adder) {
  hist_rows_adder_.reset(adder);
}

template <typename T>
void HistUpdater<T>::ExpandWithDepthWise(Matrix const& matrix, RegTree* tree, Pairs const& gpair) {
  Expand(qu_, param_, matrix, tree, gpair);
}

template <typename T>
void HistUpdater<T>::ExpandWithLossGuide(Matrix const& matrix, RegTree* tree, Pairs const& gpair) {
  Expand(qu_, param_, matrix, tree, gpair);
}

template <typename T>
void HistUpdater<T>::InitSampling(Pairs const& gradients, USMVector<size_t, MemoryType::on_device>* ids) {
  auto const& pairs = gradients.ConstHostVector();
  std::vector<size_t> rows(pairs.size());
  auto n = xgn_sycl_sample(reinterpret_cast<float const*>(pairs.data()), pairs.size() * 2,
                           seed_, param_.subsample, rows.data(), rows.size());
  seed_ += pairs.size();
  ids->Resize(qu_, n);
  if (n) qu_->memcpy(ids->Data(), rows.data(), n * sizeof(size_t)).wait_and_throw();
}

template <typename T>
void HistUpdater<T>::InitData(Matrix const& matrix, Pairs const& gradients,
                             DMatrix const& data, RegTree const&) {
  CHECK(param_.max_depth || param_.max_leaves);
  CHECK_EQ(gradients.Size(), data.Info().num_row_);
  CHECK(param_.subsample == 1 || param_.sampling_method == xgboost::tree::TrainParam::kUniform);
  row_set_collection_.Clear();
  InitSampling(gradients, &row_set_collection_.Data());
  row_set_collection_.Init();
  hist_.Init(qu_, matrix.nbins);
  hist_builder_ = common::GHistBuilder<T>{qu_, static_cast<uint32_t>(matrix.nbins)};
  data_layout_ = matrix.IsDense() ? kDenseDataZeroBased : kSparseData;
  snode_host_.clear();
}

template <typename T>
void HistUpdater<T>::BuildHistogramsLossGuide(ExpandEntry entry, Matrix const& matrix,
                                              RegTree* tree, Pairs const& gradients) {
  nodes_for_explicit_hist_build_.assign(1, entry);
  nodes_for_subtraction_trick_.clear();
  auto view = tree->HostScView();
  if (!view.IsRoot(entry.nid)) {
    auto sibling = entry.GetSiblingId(view);
    nodes_for_subtraction_trick_.emplace_back(sibling, tree->GetDepth(sibling));
  }
  std::vector<int> sync;
  hist_rows_adder_->AddHistRows(this, &sync, tree);
  qu_->wait_and_throw();
  auto rows = entry.nid == 0 ? common::RowSetCollection::Elem{row_set_collection_.Data().Begin(),
                                                             row_set_collection_.Data().End(), 0}
                            : row_set_collection_[entry.nid];
  common::GHistRow<T, MemoryType::on_device> buffer;
  hist_builder_.BuildHist(gradients, rows, matrix, &hist_[entry.nid], matrix.IsDense(),
                          &buffer, device_properties_, {}).wait_and_throw();
  hist_synchronizer_->SyncHistograms(this, sync, tree);
}

template <typename T>
void HistUpdater<T>::InitNewNode(int nid, Matrix const&, Pairs const& gradients, RegTree const&) {
  auto const& pairs = gradients.ConstHostVector();
  auto rows = row_set_collection_[nid];
  std::vector<size_t> ids(rows.Size());
  if (!ids.empty()) qu_->memcpy(ids.data(), rows.begin, ids.size() * sizeof(size_t)).wait_and_throw();
  auto p = Options(param_);
  double stats[4];
  CHECK(xgn_sycl_stats(reinterpret_cast<float const*>(pairs.data()), pairs.size() * 2,
                       ids.data(), ids.size(), &p, stats, 4));
  while (snode_host_.size() <= static_cast<size_t>(nid)) snode_host_.emplace_back(param_);
  auto& node = snode_host_.at(nid);
  node.stats = GradStats<T>(stats[0], stats[1]);
  node.weight = stats[2];
  node.root_gain = stats[3];
}

template <typename T>
void HistUpdater<T>::EvaluateSplits(std::vector<ExpandEntry> const& nodes, Matrix const& matrix,
                                    RegTree const&) {
  auto const& ptr = matrix.cut.Ptrs();
  auto const& cuts = matrix.cut.Values();
  auto p = Options(param_);
  for (auto const& entry : nodes) {
    std::vector<T> data(matrix.nbins * 2);
    qu_->memcpy(data.data(), hist_[entry.nid].DataConst(), data.size() * sizeof(T)).wait_and_throw();
    std::vector<double> hist(data.begin(), data.end());
    auto& node = snode_host_.at(entry.nid);
    double best[5]{};
    auto index = xgn_sycl_split(hist.data(), hist.size(), ptr.data(), ptr.size(),
                                node.stats.GetGrad(), node.stats.GetHess(), &p, best, 5);
    if (!index) continue;
    auto feature = std::upper_bound(ptr.begin(), ptr.end(), index - 1) - ptr.begin() - 1;
    node.best.Update(best[0], feature, cuts[index - 1], false,
                     GradStats<T>(best[1], best[2]), GradStats<T>(best[3], best[4]));
  }
}

template <typename T>
void HistUpdater<T>::ApplySplit(std::vector<ExpandEntry> nodes, Matrix const& matrix, RegTree* tree) {
  auto const& index = matrix.index;
  auto bins = index.GetBinTypeSize() == sizeof(uint8_t) ? ReadBins<uint8_t>(qu_, index)
            : index.GetBinTypeSize() == sizeof(uint16_t) ? ReadBins<uint16_t>(qu_, index)
                                                         : ReadBins<uint32_t>(qu_, index);
  auto const& ptr = matrix.cut.Ptrs();
  auto const& values = matrix.cut.Values();
  for (auto const& entry : nodes) {
    auto const& node = (*tree)[entry.nid];
    auto f = node.SplitIndex();
    int32_t boundary = -1;
    for (auto i = ptr[f]; i < ptr[f+1]; ++i)
      if (values[i] == node.SplitCond()) boundary = i;
    auto rows = row_set_collection_[entry.nid];
    std::vector<size_t> ids(rows.Size());
    if (rows.Size()) qu_->memcpy(ids.data(), rows.begin, ids.size() * sizeof(size_t)).wait_and_throw();
    auto n = xgn_sycl_partition(bins.data(), bins.size(), matrix.row_stride, matrix.IsDense(),
                                f, ptr[f], ptr[f+1], boundary, node.DefaultLeft(), ids.data(), ids.size());
    CHECK_GT(n, 0);
    auto first = row_set_collection_.Data().Begin();
    if (rows.Size()) qu_->memcpy(first + (rows.begin - first), ids.data(), ids.size()*sizeof(size_t)).wait_and_throw();
    row_set_collection_.AddSplit(entry.nid, node.LeftChild(), node.RightChild(), n - 1, ids.size() - (n - 1));
  }
}

template class HistUpdater<float>;
template class HistUpdater<double>;
}  // namespace xgboost::sycl::tree
