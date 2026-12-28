#include "bridge.h"
#include "src/data/cat_container.h"
#include "xgb.h"

namespace xgboost {
namespace {
using Strings = cpu_impl::CatStrArray;
using Storage = cpu_impl::CatContainerImpl;

// Typed arrays use their XGBoost JSON tag on both text and UBJSON paths.
template <class T>
constexpr auto Tag() {
  constexpr int index = sizeof(T) == 1 ? 0 : sizeof(T) == 2 ? 1 : sizeof(T) == 4 ? 2 : 3;
  return static_cast<Value::ValueKind>(9 + 2 * index + int(std::is_unsigned_v<T>));
}

template <class T>
using ArrayOf = JsonTypedArray<T, Tag<T>()>;

template <class T>
Json Encode(std::vector<T> const& v) {
  if constexpr (std::is_same_v<T, uint64_t>) {
    for (auto x : v) CHECK_LE(x, INT64_MAX) << "Category index exceeds signed 64-bit range";
  }
  ArrayOf<T> out;
  out.GetArray() = v;
  return Json{std::move(out)};
}

template <class T>
std::vector<T> Decode(Json const& v) {
  if (IsA<Array>(v)) {
    std::vector<T> values;
    for (auto const& item : get<Array const>(v))
      values.push_back(static_cast<T>(get<Integer const>(item)));
    return values;
  }
  if constexpr (std::is_unsigned_v<T>) {
    // UBJSON has no unsigned marker for 16, 32 or 64 bit values.
    using Signed = ArrayOf<std::make_signed_t<T>>;
    if (IsA<Signed>(v)) {
      auto const& raw = get<Signed const>(v);
      return {raw.begin(), raw.end()};
    }
  }
  return get<ArrayOf<T> const>(v);
}

void Order(Storage const& data, std::vector<int32_t> const& ptr, std::vector<int32_t>* ids) {
  for (size_t i = 0; i < data.columns.size(); ++i) {
    if (ptr[i] == ptr[i + 1]) continue;
    auto out = ids->data() + ptr[i];
    std::visit(
        [&](auto const& v) {
          using Column = std::decay_t<decltype(v)>;
          if constexpr (std::is_same_v<Column, Strings>) {
            CHECK(xgn_category_order(0, v.offsets.data(), v.offsets.size(), v.values.data(),
                                     v.values.size(), out, v.size()));
          } else {
            using T = typename Column::value_type;
            CHECK(xgn_category_order(static_cast<uint8_t>(Tag<T>()), nullptr, 0,
                                     reinterpret_cast<uint8_t const*>(v.data()),
                                     v.size() * sizeof(T), out, v.size()));
          }
        },
        data.columns[i]);
  }
}

void Validate(Storage const& data, std::vector<int32_t> const& ptr) {
  if (data.columns.empty() && ptr.empty()) return;
  CHECK_EQ(ptr.size(), data.columns.size() + 1);
  CHECK_EQ(ptr[0], 0);
  for (size_t i = 0; i < data.columns.size(); ++i) {
    CHECK_GE(ptr[i + 1], ptr[i]);
    std::visit(
        [&](auto const& col) {
          CHECK_EQ(col.size(), ptr[i + 1] - ptr[i]);
          if constexpr (std::is_same_v<std::decay_t<decltype(col)>, Strings>) {
            if (col.offsets.empty())
              CHECK(col.values.empty());
            else {
              CHECK_EQ(col.offsets.front(), 0);
              CHECK_EQ(col.offsets.back(), col.values.size());
              CHECK(std::is_sorted(col.offsets.begin(), col.offsets.end()));
            }
          }
        },
        data.columns[i]);
  }
}
}  // namespace

CatContainer::CatContainer() : cpu_impl_{std::make_unique<Storage>()} {}
CatContainer::~CatContainer() = default;
CatContainer::CatContainer(enc::HostColumnsView const& source, bool ref) : CatContainer{} {
  for (auto const& column : source.columns) {
    std::visit(
        [&](auto const& c) {
          using View = std::decay_t<decltype(c)>;
          if constexpr (std::is_same_v<View, enc::CatStrArrayView>) {
            cpu_impl_->columns.emplace_back(
                Strings{{c.offsets.begin(), c.offsets.end()}, {c.values.begin(), c.values.end()}});
          } else {
            using Vector = typename cpu_impl::ViewToStorageImpl<View>::Type;
            cpu_impl_->columns.emplace_back(Vector(c.begin(), c.end()));
          }
        },
        column);
  }
  auto& ptr = feature_segments_.HostVector();
  ptr.assign(source.feature_segments.begin(), source.feature_segments.end());
  Validate(*cpu_impl_, ptr);
  n_total_cats_ = ptr.empty() ? 0 : ptr.back();
  CHECK_EQ(source.n_total_cats, n_total_cats_);
  is_ref_ = ref;
  cpu_impl_->Finalize();
}

bool CatContainer::Empty() const { return NumFeatures() == 0; }
size_t CatContainer::NumFeatures() const { return cpu_impl_->columns.size(); }
enc::HostColumnsView CatContainer::HostView() const { return HostViewImpl(); }
void CatContainer::Copy(Context const* ctx, CatContainer const& from) {
  if (this == &from) return;
  CopyCommon(ctx, from);
  cpu_impl_->Copy(from.cpu_impl_.get());
}
void CatContainer::Sort(Context const* ctx) {
  CHECK(ctx->IsCPU());
  auto& ids = sorted_idx_.HostVector();
  ids.resize(n_total_cats_);
  Order(*cpu_impl_, feature_segments_.ConstHostVector(), &ids);
}
void CatContainer::Save(Json* out) const {
  std::vector<Json> fields;
  for (auto const& entry : cpu_impl_->columns) {
    Json field{Object{}};
    std::visit(
        [&](auto const& v) {
          using Column = std::decay_t<decltype(v)>;
          if constexpr (std::is_same_v<Column, Strings>) {
            field["offsets"] = Encode(v.offsets);
            field["utf8_bytes"] = Encode(v.values);
          } else {
            field["type"] = static_cast<int64_t>(Tag<typename Column::value_type>());
            field["values"] = Encode(v);
          }
        },
        entry);
    fields.emplace_back(std::move(field));
  }
  *out = Object{};
  (*out)["enc"] = Array{std::move(fields)};
  (*out)["feature_segments"] = Encode(feature_segments_.ConstHostVector());
  (*out)["sorted_idx"] = Encode(sorted_idx_.ConstHostVector());
}

void CatContainer::Load(Json const& in) {
  auto storage = std::make_unique<Storage>();
  bool legacy = false;
  for (auto const& field : get<Array const>(in["enc"])) {
    auto const& obj = get<Object const>(field);
    if (obj.count("offsets")) {
      bool utf8 = obj.count("utf8_bytes");
      legacy |= !utf8;
      storage->columns.emplace_back(
          Strings{Decode<int32_t>(field["offsets"]),
                  Decode<uint8_t>(field[utf8 ? "utf8_bytes" : "values"])});
      continue;
    }
    auto type = get<Integer const>(field["type"]);
    auto const& v = field["values"];
    switch (static_cast<Value::ValueKind>(type)) {
#define READ_COLUMN(T)                           \
  case Tag<T>():                                 \
    storage->columns.emplace_back(Decode<T>(v)); \
    break
      READ_COLUMN(int8_t);
      READ_COLUMN(uint8_t);
      READ_COLUMN(int16_t);
      READ_COLUMN(uint16_t);
      READ_COLUMN(int32_t);
      READ_COLUMN(uint32_t);
      READ_COLUMN(int64_t);
      READ_COLUMN(uint64_t);
#undef READ_COLUMN
      case Value::ValueKind::kF32Array:
      case Value::ValueKind::kF64Array:
        throw dmlc::Error("Category index has floating point dtype");
      default:
        throw dmlc::Error("Invalid category dtype");
    }
  }
  auto ptr = Decode<int32_t>(in["feature_segments"]);
  auto ids = Decode<int32_t>(in["sorted_idx"]);
  Validate(*storage, ptr);
  auto size = ptr.empty() ? 0 : ptr.back();
  if (!ids.empty()) {
    CHECK_EQ(ids.size(), size);
    for (size_t i = 0; i + 1 < ptr.size(); ++i) {
      for (auto j = ptr[i]; j < ptr[i + 1]; ++j) CHECK(ids[j] >= 0 && ids[j] < ptr[i + 1] - ptr[i]);
    }
    if (legacy) Order(*storage, ptr, &ids);
  }
  storage->Finalize();
  cpu_impl_ = std::move(storage);
  n_total_cats_ = size;
  sorted_idx_.HostVector() = std::move(ids);
  feature_segments_.HostVector() = std::move(ptr);
  is_ref_ = false;
}

void SyncCategories(Context const*, CatContainer* cats, bool is_empty) {
  if (!XGCommunicatorIsDistributed()) return;
  uint64_t flags[] = {is_empty, cats->HasCategorical()};
  blood::Check(XGCommunicatorAllreduce(flags, 2, 11, 0));
  CHECK(!flags[0] || !flags[1]) << "Cannot infer categories when a worker has empty data";
}
}  // namespace xgboost
