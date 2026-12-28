#include <xgboost/context.h>
#include <xgboost/data.h>

#include <charconv>

#include "src/common/ranking_utils.h"
#include "src/objective/lambdarank_obj.h"
#include "xgb.h"

#define VIEW(v) (v).data(), (v).size()
namespace xgboost::ltr {
DMLC_REGISTER_PARAMETER(LambdaRankParam);

void RankingCache::InitOnCPU(Context const*, MetaInfo const& info) {
  auto& offsets = group_ptr_.HostVector();
  offsets = info.group_ptr_;
  if (offsets.empty()) {
    CHECK_LE(info.num_row_, UINT32_MAX);
    offsets = {0, static_cast<bst_group_t>(info.num_row_)};
  }
  double meta[2];
  CHECK(xgn_rank_layout(VIEW(offsets), VIEW(info.weights_.ConstHostSpan()), meta, 2))
      << "Invalid ranking query boundaries or weights";
  max_group_size_ = static_cast<size_t>(meta[0]);
  weight_norm_ = meta[1];
}

common::Span<std::size_t const> RankingCache::MakeRankOnCPU(Context const* ctx,
                                                          common::Span<float const> scores) {
  auto result = sorted_idx_cache_.HostSpan();
  CHECK(xgn_rank_order(VIEW(DataGroupPtr(ctx)), VIEW(scores), VIEW(result)));
  return result;
}

void NDCGCache::InitOnCPU(Context const* ctx, MetaInfo const& info) {
  discounts_.Resize(MaxGroupSize());
  inv_idcg_.Reshape(Groups());
  auto labels = info.labels.Data()->ConstHostSpan();
  auto inverse = inv_idcg_.HostView().Values();
  CHECK(xgn_rank_ideal(VIEW(DataGroupPtr(ctx)), VIEW(labels), Param().TopK(), Param().ndcg_exp_gain,
                       VIEW(discounts_.HostSpan()), VIEW(inverse)))
      << "Invalid NDCG group or relevance degree";
}

void MAPCache::InitOnCPU(Context const*, MetaInfo const& info) {
  CHECK(xgn_rank_binary(VIEW(info.labels.Data()->ConstHostSpan()))) << "MAP requires binary labels.";
}
void PreCache::InitOnCPU(Context const*, MetaInfo const& info) {
  CHECK(xgn_rank_binary(VIEW(info.labels.Data()->ConstHostSpan()))) << "Precision requires binary labels.";
}

#ifndef XGBOOST_USE_CUDA
void RankingCache::InitOnCUDA(Context const*, MetaInfo const&) { common::AssertGPUSupport(); }
void NDCGCache::InitOnCUDA(Context const*, MetaInfo const&) { common::AssertGPUSupport(); }
void PreCache::InitOnCUDA(Context const*, MetaInfo const&) { common::AssertGPUSupport(); }
void MAPCache::InitOnCUDA(Context const*, MetaInfo const&) { common::AssertGPUSupport(); }
common::Span<std::size_t const> RankingCache::MakeRankOnCUDA(Context const*, common::Span<float const>) {
  common::AssertGPUSupport();
  return {};
}

#endif
std::string MakeMetricName(StringView name, position_t topn, bool minus) {
  std::string result{name.c_str(), name.size()};
  if (topn != LambdaRankParam::NotSet()) result += "@" + std::to_string(topn);
  if (minus) result.push_back('-');
  return result;
}

std::string ParseMetricName(StringView name, StringView param, position_t* topn, bool* minus) {
  if (param.empty()) return MakeMetricName(name, LambdaRankParam::NotSet(), false);
  auto first = param.c_str();
  auto end = first + param.size();
  bool suffix = end[-1] == '-';
  if (suffix) {
    *minus = true;
    --end;
  }
  if (first == end) return MakeMetricName(name, LambdaRankParam::NotSet(), suffix);
  auto result = std::from_chars(first, end, *topn);
  CHECK(result.ec == std::errc{} && result.ptr == end) << "Invalid ranking metric cutoff";
  return MakeMetricName(name, *topn, suffix);
}
}  // namespace xgboost::ltr

namespace xgboost::obj {
void cpu_impl::MAPStat(Context const* ctx, linalg::VectorView<float const> labels,
                       common::Span<std::size_t const> ranks, std::shared_ptr<ltr::MAPCache> cache) {
  CHECK_EQ(labels.Stride(0), 1);
  CHECK(xgn_map_prefix(VIEW(cache->DataGroupPtr(ctx)), labels.Values().data(), labels.Size(), VIEW(ranks),
                       VIEW(cache->NumRelevant(ctx)), VIEW(cache->Acc(ctx))));
}

#ifndef XGBOOST_USE_CUDA
void cuda_impl::MAPStat(Context const*, MetaInfo const&, common::Span<std::size_t const>,
                        std::shared_ptr<ltr::MAPCache>) {
  common::AssertGPUSupport();
}
#endif
}  // namespace xgboost::obj
#undef VIEW
