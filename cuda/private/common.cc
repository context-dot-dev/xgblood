#include <cuda_runtime_api.h>
#include <sstream>

#include "src/c_api/c_api_utils.h"
#include "src/common/random.h"
#include "src/common/ranking_utils.h"
#include "src/objective/lambdarank_obj.h"
#include "xgb.h"

namespace xgboost {
void XGBoostAPIGuard::SetGPUAttribute() { cudaGetDevice(&device_id_); }
void XGBoostAPIGuard::RestoreGPUAttribute() { cudaSetDevice(device_id_); }

void MetaInfo::SynchronizeNumberOfColumns(Context const*) {
  if (XGCommunicatorIsDistributed()) {
    CHECK_EQ(XGCommunicatorAllreduce(&num_col_, 1, 11, 0), 0);
  }
}

namespace common {
void SaveRng(Json* out, RandomEngine const& state) {
  std::ostringstream stream;
  stream << std::hex << state;
  (*out)["rng_state"] = String{stream.str()};
}
void LoadRng(Json const& in, RandomEngine* state) {
  std::istringstream stream{get<String const>(in["rng_state"])};
  stream >> std::hex >> *state;
  CHECK(!stream.fail());
}
}  // namespace common

namespace obj::cuda_impl {
template <class T>
std::vector<T> Read(common::Span<T const> src) {
  std::vector<T> host(src.size());
  CHECK_EQ(cudaMemcpy(host.data(), src.data(), src.size_bytes(), cudaMemcpyDeviceToHost), cudaSuccess);
  return host;
}

template <class T>
void Write(common::Span<T> dst, std::vector<T> const& host) {
  CHECK_EQ(dst.size(), host.size());
  CHECK_EQ(cudaMemcpy(dst.data(), host.data(), dst.size_bytes(), cudaMemcpyHostToDevice), cudaSuccess);
}

common::Span<std::size_t const> SortY(Context const* ctx, MetaInfo const& info,
                                      common::Span<std::size_t const> permutation,
                                      std::shared_ptr<ltr::RankingCache> cache) {
  auto ranks = Read(permutation);
  auto groups = Read<bst_group_t>(cache->DataGroupPtr(ctx));
  auto const& labels = info.labels.Data()->ConstHostVector();
  std::vector<float> y(ranks.size());
  std::vector<size_t> index(ranks.size());
  for (size_t g = 1; g < groups.size(); g++) {
    for (auto i = groups[g-1]; i < groups[g]; ++i) y[i] = labels.at(groups[g-1] + ranks[i]);
  }
  CHECK(xgn_rank_order(groups.data(), groups.size(), y.data(), y.size(), index.data(), index.size()));
  auto sorted = cache->SortedIdxY(ctx, index.size());
  Write(cache->RankedY(ctx, y.size()), y);
  Write(sorted, index);
  return sorted;
}

void MAPStat(Context const* ctx, MetaInfo const& info, common::Span<std::size_t const> permutation,
             std::shared_ptr<ltr::MAPCache> cache) {
  auto ranks = Read(permutation);
  auto groups = Read<bst_group_t>(cache->DataGroupPtr(ctx));
  auto const& labels = info.labels.Data()->ConstHostVector();
  std::vector<double> relevant(ranks.size()), acc(ranks.size());
  CHECK(xgn_map_prefix(groups.data(), groups.size(), labels.data(), labels.size(), ranks.data(),
                       ranks.size(), relevant.data(), relevant.size(), acc.data(), acc.size()));
  Write(cache->NumRelevant(ctx), relevant);
  Write(cache->Acc(ctx), acc);
}
}  // namespace obj::cuda_impl
}  // namespace xgboost
