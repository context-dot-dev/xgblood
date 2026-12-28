#include <xgboost/data.h>

#include <cstddef>
#include <type_traits>
#include <vector>

#include "xgb.h"

namespace xgboost {
namespace {
static_assert(std::is_trivially_copyable_v<Entry> && sizeof(Entry) == sizeof(xgblood_PageEntry));
static_assert(alignof(Entry) == alignof(xgblood_PageEntry));
static_assert(offsetof(Entry, index) == offsetof(xgblood_PageEntry, index));
static_assert(offsetof(Entry, fvalue) == offsetof(xgblood_PageEntry, value));

template <class T>
auto Entries(T* entries) {
  using Target = std::conditional_t<std::is_const_v<T>, const xgblood_PageEntry, xgblood_PageEntry>;
  return reinterpret_cast<Target*>(entries);
}

void Sort(SparsePage* page, bool by_value) {
  auto const& ptr = page->offset.ConstHostVector();
  auto& entries = page->data.HostVector();
  CHECK(xgn_page_sort(ptr.data(), ptr.size(), Entries(entries.data()), entries.size(), by_value));
}
}  // namespace

void SparsePage::SortRows(int32_t) { Sort(this, true); }
void SparsePage::SortIndices(int32_t) { Sort(this, false); }

bool SparsePage::IsIndicesSorted(int32_t) const {
  auto v = GetView();
  return xgn_page_sorted(v.offset.data(), v.offset.size(), Entries(v.data.data()), v.data.size());
}

SparsePage SparsePage::GetTranspose(bst_feature_t ncols, int32_t) const {
  SparsePage result;
  auto& ptr = result.offset.HostVector();
  auto& entries = result.data.HostVector();
  auto v = GetView();
  ptr.resize(size_t{ncols} + 1);
  entries.resize(v.data.size());
  CHECK(xgn_page_transpose(v.offset.data(), v.offset.size(), Entries(v.data.data()), v.data.size(),
                           base_rowid, ptr.data(), ptr.size(), Entries(entries.data()),
                           entries.size()));
  return result;
}

void SparsePage::Push(SparsePage const& batch) {
  CHECK_NE(this, &batch);
  auto v = batch.GetView();
  auto& ptr = offset.HostVector();
  auto& entries = data.HostVector();
  for (size_t i = 1; i < v.offset.size(); ++i) ptr.push_back(entries.size() + v.offset[i]);
  entries.insert(entries.end(), v.data.begin(), v.data.end());
}

void SparsePage::PushCSC(SparsePage const& batch) {
  auto lhs = GetView(), rhs = batch.GetView();
  std::vector<bst_idx_t> ptr(rhs.offset.size());
  std::vector<Entry> entries(lhs.data.size() + rhs.data.size());
  CHECK(xgn_page_merge(lhs.offset.data(), lhs.offset.size(), Entries(lhs.data.data()),
                       lhs.data.size(), rhs.offset.data(), rhs.offset.size(),
                       Entries(rhs.data.data()), rhs.data.size(), ptr.data(), ptr.size(),
                       Entries(entries.data()), entries.size()));
  offset.HostVector() = std::move(ptr);
  data.HostVector() = std::move(entries);
}
}  // namespace xgboost
