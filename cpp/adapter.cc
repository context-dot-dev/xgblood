#include "src/data/adapter.h"

#include <filesystem>

#include "bridge.h"
#include "src/data/columnar.h"
#include "src/data/file_iterator.h"
#include "src/data/proxy_dmatrix.h"
#include "xgb.h"

namespace xgboost::data {
ColumnarAdapter::ColumnarAdapter(StringView desc) {
  auto json = Json::Load(desc);
  if (IsA<Object>(json)) {
    auto* ref = reinterpret_cast<CatContainer const*>(get<Integer const>(json["ref_categories"]));
    CHECK(ref);
    ref_cats_ = ref->HostView();
    auto values = json["columns"];
    json = std::move(values);
  }
  cat_segments_.push_back(0);
  bst_idx_t rows = 0;
  for (auto const& col : get<Array const>(json)) {
    size_t n = 0;
    if (!IsA<Array>(col)) {
      columns_.emplace_back(col);
      cats_.emplace_back();
      n_bytes_ += columns_.back().ElementSize() * columns_.back().shape[0];
    } else {
      CHECK_EQ(get<Array const>(col).size(), 2);
      bool strings = get<Object const>(col[0]).count("offsets");
      n = strings
              ? GetArrowDictionary(col, &cats_, &columns_, &n_bytes_, &rows)
              : GetArrowNumericIndex(DeviceOrd::CPU(), col, &cats_, &columns_, &n_bytes_, &rows);
    }
    CHECK_EQ(columns_.back().shape[0], NumRows()) << "Size of columns should be the same.";
    cat_segments_.push_back(AddCatCount(n, cat_segments_.back()));
  }
  if (HasRefCategorical()) CHECK_EQ(ref_cats_.Size(), NumColumns());
  batch_ = ColumnarAdapterBatch{columns_, NoOpAccessor{}};
}

void Recode(ColumnarAdapter const& adapter, std::vector<float>* values) {
  auto source = adapter.Cats();
  auto target = adapter.HasRefCategorical() ? adapter.RefCats() : source;
  for (size_t i = 0; i < source.columns.size(); ++i) {
    auto const& from = source.columns[i];
    auto const& to = target.columns[i];
    CHECK_EQ(from.index(), to.index()) << "Category types differ";
    std::visit(
        [&](auto const& a) {
          using Column = std::decay_t<decltype(a)>;
          auto const& b = std::get<Column>(to);
          if (a.empty() && b.empty()) return;
          if constexpr (std::is_same_v<Column, enc::CatStrArrayView>) {
            CHECK(xgn_recode(reinterpret_cast<uint8_t const*>(a.values.data()), a.values.size(),
                             a.offsets.data(), a.offsets.size(),
                             reinterpret_cast<uint8_t const*>(b.values.data()), b.values.size(),
                             b.offsets.data(), b.offsets.size(), 0, i, adapter.NumColumns(),
                             values->data(), values->size()));
          } else {
            auto width = sizeof(*a.data());
            CHECK(xgn_recode(reinterpret_cast<uint8_t const*>(a.data()), width * a.size(), nullptr,
                             0, reinterpret_cast<uint8_t const*>(b.data()), width * b.size(),
                             nullptr, 0, width, i, adapter.NumColumns(), values->data(),
                             values->size()));
          }
        },
        from);
  }
}

template <>
bool IteratorAdapter<DataIterHandle, XGBCallbackDataIterNext, XGBoostBatchCSR>::Next() {
  auto accept = [](void* self, XGBoostBatchCSR batch) {
    static_cast<IteratorAdapter*>(self)->SetData(batch);
    return 0;
  };
  int rc = next_callback_(data_handle_, accept, this);
  CHECK_GE(rc, 0);
  if (rc) at_first_ = false;
  return rc != 0;
}

std::string ValidateFileFormat(std::string const& uri) {
  auto query = uri.find('?');
  CHECK_NE(query, std::string::npos) << "URI parameter `format` is required";
  auto args = uri.substr(query + 1);
  CHECK(args.find('?') == std::string::npos && std::count(args.begin(), args.end(), '#') <= 1);
  auto format = args.find("format=");
  CHECK(format != std::string::npos && (!format || args[format - 1] == '&') &&
        format + 7 < args.size())
      << "URI parameter `format` is required";
  return std::filesystem::weakly_canonical(uri.substr(0, query)).string() + uri.substr(query);
}

int FileIterator::Next() {
  CHECK(parser_);
  if (!parser_->Next()) return 0;
  row_block_ = parser_->Value();
  auto const& b = row_block_;
  auto n = b.offset[b.size];
  indptr_ = linalg::Make1dInterface(b.offset, b.size + 1);
  values_ = linalg::Make1dInterface(b.value, n);
  indices_ = linalg::Make1dInterface(b.index, n);
  auto cols = n ? *std::max_element(b.index, b.index + n) + 1 : 0;
  MakeProxy(proxy_)->SetCsr(indptr_.c_str(), indices_.c_str(), values_.c_str(), cols, true);
  auto set = [&](char const* name, auto ptr) {
    if (ptr)
      blood::Check(XGDMatrixSetInfoFromInterface(proxy_, name,
                                                 linalg::Make1dInterface(ptr, b.size).c_str()));
  };
  set("label", b.label);
  set("qid", b.qid);
  set("weight", b.weight);
  return 1;
}
}  // namespace xgboost::data
