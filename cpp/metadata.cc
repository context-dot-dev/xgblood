#include "bridge.h"
#include "src/data/array_interface.h"
#include "src/data/cat_container.h"
#include "xgb.h"

namespace xgboost {
using std::vector;

MetaInfo::MetaInfo() : cats_{std::make_shared<CatContainer>()} {}
CatContainer const* MetaInfo::Cats() const { return cats_.get(); }
CatContainer* MetaInfo::Cats() { return cats_.get(); }
std::shared_ptr<CatContainer const> MetaInfo::CatsShared() const { return cats_; }
void MetaInfo::Cats(std::shared_ptr<CatContainer> cats) { cats_ = std::move(cats); }

void MetaInfo::SetInfo(Context const& ctx, StringView key, StringView desc) {
#ifdef XGBOOST_USE_CUDA
  auto interface = Json::Load(desc);
  auto const& first = IsA<Array>(interface) ? get<Array const>(interface).at(0) : interface;
  auto const& object = get<Object const>(first);
  auto pointer = ArrayInterfaceHandler::GetPtrFromArrayData<void*>(object);
  if (object.count("stream") || ArrayInterfaceHandler::IsCudaPtr(pointer)) {
    this->SetInfoFromCUDA(&ctx, key, std::move(interface));
    return;
  }
#endif
  if (key == "group" || key == "qid") {
    ArrayInterface<1> array{desc};
    auto n = array.Shape<0>();
    vector<uint64_t> ids(n);
    for (size_t i = 0; i < n; ++i) {
      auto value = array.operator()<double>(i);
      CHECK(std::isfinite(value) && value >= 0 && value == std::floor(value));
      ids[i] = array.operator()<uint64_t>(i);
    }
    vector<bst_group_t> ptr(n + 1);
    auto size = xgn_group_ptr(ids.data(), ids.size(), key == "qid", ptr.data(), ptr.size());
    CHECK(size) << (key == "qid" ? "Query IDs must be sorted" : "Group size overflow");
    ptr.resize(size);
    group_ptr_ = std::move(ptr);
    return;
  }
  ArrayInterface<2> array{desc};
  auto n = array.Shape<0>(), m = array.Shape<1>();
  vector<float> data;
  data.reserve(n * m);
  for (size_t i = 0; i < n; ++i) {
    for (size_t j = 0; j < m; ++j) data.push_back(array(i, j));
  }
  if (key == "label" || key == "base_margin") {
    if (num_row_ && n && n != num_row_) {
      CHECK_EQ(data.size() % num_row_, 0);
      n = num_row_;
      m = data.size() / num_row_;
    }
    if (key == "label") {
      CHECK(xgn_meta_values(data.data(), data.size(), false)) << "Invalid label";
    }
    auto& dst = key == "label" ? labels : base_margin_;
    dst.Reshape(n, m);
    dst.Data()->HostVector() = std::move(data);
  } else if (key == "weight" || key == "feature_weights") {
    CHECK(xgn_meta_values(data.data(), data.size(), true)) << "Invalid weight";
    (key == "weight" ? weights_ : feature_weights).HostVector() = std::move(data);
  } else if (key == "label_lower_bound") {
    labels_lower_bound_.HostVector() = std::move(data);
  } else if (key == "label_upper_bound") {
    labels_upper_bound_.HostVector() = std::move(data);
  } else {
    throw dmlc::Error("Unsupported matrix metadata");
  }
}

void MetaInfo::Clear() { *this = MetaInfo{}; }

void MetaInfo::SetFeatureInfo(char const* field, char const** strings, bst_ulong n) {
  std::string key{field};
  CHECK(n == 0 || (strings && (!num_col_ || n == num_col_)));
  vector<std::string> names;
  if (n) names.assign(strings, strings + n);
  if (key == "feature_name") {
    feature_names = std::move(names);
  } else if (key == "feature_type") {
    vector<FeatureType> types;
    for (auto const& type : names) {
      CHECK(type == "q" || type == "c" || type == "i" || type == "int" || type == "float");
      types.push_back(type == "c" ? FeatureType::kCategorical : FeatureType::kNumerical);
    }
    has_categorical_ = std::find(names.begin(), names.end(), "c") != names.end();
    feature_type_names = std::move(names);
    feature_types.HostVector() = std::move(types);
  } else {
    throw dmlc::Error("Unknown feature info name " + key);
  }
}

void MetaInfo::GetFeatureInfo(char const* field, vector<std::string>* out) const {
  std::string key{field};
  CHECK(key == "feature_name" || key == "feature_type") << "Unknown feature info name";
  *out = key == "feature_name" ? feature_names : feature_type_names;
}

void MetaInfo::Validate(DeviceOrd expected) const {
#ifdef XGBOOST_USE_CUDA
  if (expected.IsCUDA()) {
    for (auto device : {labels.Device(), base_margin_.Device(), weights_.Device(),
                        labels_lower_bound_.Device(), labels_upper_bound_.Device(),
                        feature_weights.Device()})
      CHECK(device.IsCPU() || device == expected) << "Invalid device ordinal";
  }
#endif
  if (!group_ptr_.empty()) {
    CHECK_EQ(group_ptr_.front(), 0);
    CHECK_EQ(group_ptr_.back(), num_row_);
    CHECK(std::is_sorted(group_ptr_.begin(), group_ptr_.end()));
  }
  if (weights_.Size()) CHECK_EQ(weights_.Size(), IsRanking() ? group_ptr_.size() - 1 : num_row_);
  if (labels.Size()) CHECK_EQ(labels.Shape(0), num_row_);
  if (base_margin_.Size()) CHECK_EQ(base_margin_.Shape(0), num_row_);
  if (feature_weights.Size()) CHECK_EQ(feature_weights.Size(), num_col_);
  if (labels_lower_bound_.Size()) CHECK_EQ(labels_lower_bound_.Size(), num_row_);
  if (labels_upper_bound_.Size()) CHECK_EQ(labels_upper_bound_.Size(), num_row_);
  CHECK_LE(num_nonzero_, num_row_ * num_col_);
}

#ifdef XGBOOST_USE_CUDA
namespace cuda_impl {
void SliceMetaInfo(Context const*, MetaInfo const&, common::Span<bst_idx_t const>, MetaInfo*);
}
#endif

MetaInfo MetaInfo::Slice(Context const* ctx, common::Span<bst_idx_t const> rows, bst_idx_t nnz) const {
  MetaInfo result;
  result.num_row_ = rows.size();
  result.num_col_ = num_col_;
  result.num_nonzero_ = nnz;
  result.feature_names = feature_names;
  result.feature_type_names = feature_type_names;
  result.feature_types.Copy(feature_types);
  result.feature_weights.Copy(feature_weights);
  result.has_categorical_ = has_categorical_;
  result.cats_ = cats_;
#ifdef XGBOOST_USE_CUDA
  if (ctx->IsCUDA()) {
    cuda_impl::SliceMetaInfo(ctx, *this, rows, &result);
    return result;
  }
#endif
  vector<int32_t> ids;
  for (auto idx : rows) {
    CHECK_LT(idx, num_row_);
    CHECK_LE(idx, INT32_MAX);
    ids.push_back(idx);
  }
  auto gather = [&](HostDeviceVector<float> const& src, HostDeviceVector<float>* dst) {
    if (!src.Size()) return;
    CHECK(num_row_ && src.Size() % num_row_ == 0);
    auto width = src.Size() / num_row_;
    dst->Resize(ids.size() * width);
    CHECK(xgn_slice(src.ConstHostPointer(), src.Size(), width, ids.data(), ids.size(),
                    dst->HostPointer(), dst->Size()));
  };
  if (labels.Size()) result.labels.Reshape(ids.size(), labels.Shape(1));
  if (base_margin_.Size()) result.base_margin_.Reshape(ids.size(), base_margin_.Shape(1));
  gather(*labels.Data(), result.labels.Data());
  gather(*base_margin_.Data(), result.base_margin_.Data());
  if (!IsRanking()) gather(weights_, &result.weights_);
  gather(labels_lower_bound_, &result.labels_lower_bound_);
  gather(labels_upper_bound_, &result.labels_upper_bound_);
  return result;
}

void MetaInfo::Extend(MetaInfo const& src, bool accumulate, bool check_columns) {
  if (check_columns && num_col_) CHECK_EQ(num_col_, src.num_col_);
  num_col_ = std::max(num_col_, src.num_col_);
  num_nonzero_ += src.num_nonzero_;
  if (accumulate) num_row_ += src.num_row_;
  auto extend = [](auto& dst, auto const& values) {
#ifdef XGBOOST_USE_CUDA
    if (values.Device().IsCUDA()) {
      dst.SetDevice(values.Device());
      dst.Extend(values);
      return;
    }
#endif
    auto& out = dst.HostVector();
    auto const& in = values.ConstHostVector();
    out.insert(out.end(), in.begin(), in.end());
  };
  auto append = [&](auto& dst, auto const& values) {
    if (!values.Size()) return;
    if (dst.Size()) CHECK_EQ(dst.Shape(1), values.Shape(1));
    auto rows = dst.Shape(0) + values.Shape(0);
    extend(*dst.Data(), *values.Data());
    dst.Reshape(rows, values.Shape(1));
  };
  append(labels, src.labels);
  append(base_margin_, src.base_margin_);
  extend(weights_, src.weights_);
  extend(labels_lower_bound_, src.labels_lower_bound_);
  extend(labels_upper_bound_, src.labels_upper_bound_);
  if (src.IsRanking()) {
    if (group_ptr_.empty()) group_ptr_.push_back(0);
    auto start = group_ptr_.back();
    for (size_t i = 1; i < src.group_ptr_.size(); ++i) {
      CHECK_LE(src.group_ptr_[i], UINT32_MAX - start);
      group_ptr_.push_back(start + src.group_ptr_[i]);
    }
  }
  if (feature_names.empty()) feature_names = src.feature_names;
  if (feature_type_names.empty()) {
    feature_type_names = src.feature_type_names;
    feature_types.Copy(src.feature_types);
    has_categorical_ = src.has_categorical_;
  }
  if (!feature_weights.Size()) feature_weights.Copy(src.feature_weights);
}

void MetaInfo::SaveBinary(dmlc::Stream* stream) const {
  Json features{Object{}};
  auto encode = [](vector<std::string> const& strings) {
    vector<Json> values;
    for (auto const& s : strings) values.emplace_back(String{s});
    return Array{std::move(values)};
  };
  features["feature_names"] = encode(feature_names);
  features["feature_types"] = encode(feature_type_names);
  auto meta = Json::Dump(features);
  vector<uint8_t> bytes;
  auto write = [&] {
    return xgn_meta_write(
        num_row_, num_col_, num_nonzero_, labels.Data()->ConstHostPointer(), labels.Size(),
        weights_.ConstHostPointer(), weights_.Size(), base_margin_.Data()->ConstHostPointer(),
        base_margin_.Size(), bytes.data(), bytes.size(), reinterpret_cast<uint8_t*>(meta.data()),
        meta.size(), group_ptr_.data(), group_ptr_.size(), labels_lower_bound_.ConstHostPointer(),
        labels_lower_bound_.Size(), labels_upper_bound_.ConstHostPointer(),
        labels_upper_bound_.Size(), feature_weights.ConstHostPointer(), feature_weights.Size());
  };
  bytes.resize(write());
  CHECK(!bytes.empty());
  CHECK_EQ(write(), bytes.size());
  stream->Write(bytes.data(), bytes.size());
}

void MetaInfo::LoadBinary(dmlc::Stream* stream) {
  vector<uint8_t> bytes, features;
  uint8_t chunk[8192];
  while (size_t n = stream->Read(chunk, sizeof(chunk))) bytes.insert(bytes.end(), chunk, chunk + n);
  uint64_t dims[11]{};
  MetaInfo result;
  auto read = [&] {
    auto& m = result;
    return xgn_meta_read(bytes.data(), bytes.size(), dims, 11, m.labels.Data()->HostPointer(),
                         m.labels.Size(), m.weights_.HostPointer(), m.weights_.Size(),
                         m.base_margin_.Data()->HostPointer(), m.base_margin_.Size(),
                         features.data(), features.size(), m.group_ptr_.data(), m.group_ptr_.size(),
                         m.labels_lower_bound_.HostPointer(), m.labels_lower_bound_.Size(),
                         m.labels_upper_bound_.HostPointer(), m.labels_upper_bound_.Size(),
                         m.feature_weights.HostPointer(), m.feature_weights.Size());
  };
  CHECK(read());
  result.num_row_ = dims[0];
  result.num_col_ = dims[1];
  result.num_nonzero_ = dims[10];
  if (dims[2]) result.labels.Reshape(dims[0], dims[2] / dims[0]);
  result.weights_.Resize(dims[3]);
  if (dims[4]) result.base_margin_.Reshape(dims[0], dims[4] / dims[0]);
  features.resize(dims[5]);
  result.group_ptr_.resize(dims[6]);
  result.labels_lower_bound_.Resize(dims[7]);
  result.labels_upper_bound_.Resize(dims[8]);
  result.feature_weights.Resize(dims[9]);
  CHECK(read());
  auto doc = Json::Load({reinterpret_cast<char const*>(features.data()), features.size()});
  for (auto key : {"feature_name", "feature_type"}) {
    vector<char const*> strings;
    for (auto const& item : get<Array const>(doc[std::string(key) + "s"])) {
      strings.push_back(get<String const>(item).c_str());
    }
    result.SetFeatureInfo(key, strings.data(), strings.size());
  }
  *this = std::move(result);
}
}  // namespace xgboost
