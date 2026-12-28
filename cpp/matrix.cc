#include <filesystem>
#include <mutex>
#include <numeric>
#include <unordered_map>

#include "bridge.h"
#include "gradient.h"
#include "src/common/column_matrix.h"
#include "src/data/adapter.h"
#include "src/data/batch_utils.h"
#include "src/data/cat_container.h"
#include "src/data/ellpack_page.h"
#include "src/data/extmem_quantile_dmatrix.h"
#include "src/data/gradient_index.h"
#include "src/data/iterative_dmatrix.h"
#include "src/data/simple_dmatrix.h"
#include "src/data/sparse_page_dmatrix.h"
#include "xgb.h"

namespace xgboost {
#if defined(XGBOOST_USE_CUDA)
namespace data::cuda_impl {
std::shared_ptr<DMatrix> CreateDMatrixFromProxy(Context const*, std::shared_ptr<DMatrixProxy>,
                                                float);
}
#endif
common::HistogramCuts::HistogramCuts(bst_feature_t n) : cut_ptrs_(n + 1, 0) {}
GHistIndexMatrix::GHistIndexMatrix() : columns_{std::make_unique<common::ColumnMatrix>()} {}
GHistIndexMatrix::~GHistIndexMatrix() = default;
#ifndef XGBOOST_USE_CUDA
common::HistogramCuts const& EllpackPage::Cuts() const { throw dmlc::Error("CUDA is unavailable"); }
#endif

namespace blood {
#ifdef XGBOOST_USE_CUDA
std::shared_ptr<EllpackPage> Compress(Context const*, GHistIndexMatrix const&,
                                      HostDeviceVector<FeatureType> const&);
#endif
// The public DMatrix base and both callback classes have fixed upstream layouts.
std::mutex mu;
std::unordered_map<DMatrix const*, DMatrixHandle> handles;

void Bind(DMatrix* matrix, DMatrixHandle handle, bool proxy = false) {
  {
    std::lock_guard lock{mu};
    handles.emplace(matrix, handle);
  }
  if (proxy) return;
  auto& info = matrix->Info();
  Check(__real_XGDMatrixNumRow(handle, &info.num_row_));
  Check(__real_XGDMatrixNumCol(handle, &info.num_col_));
  Check(__real_XGDMatrixNumNonMissing(handle, &info.num_nonzero_));
}

DMatrixHandle Native(DMatrix const* matrix) {
  if (!matrix) return nullptr;
#if defined(XGBOOST_USE_CUDA)
  {
    std::lock_guard lock{mu};
    if (auto i = handles.find(matrix); i != handles.end()) return i->second;
  }
  auto source = const_cast<DMatrix*>(matrix);
  Mat storage;
  if (auto proxy = dynamic_cast<data::DMatrixProxy*>(source)) {
    auto borrowed = std::shared_ptr<data::DMatrixProxy>(proxy, [](auto*) {});
    storage = data::cuda_impl::CreateDMatrixFromProxy(proxy->Ctx(), borrowed, NAN);
    source = storage.get();
  }
  auto rows = source->Info().num_row_, cols = source->Info().num_col_;
  CHECK(!cols || rows <= SIZE_MAX / cols);
  std::vector<float> dense(rows * cols, NAN);
  for (auto const& page : source->GetBatches<SparsePage>()) {
    if (!page.Size()) continue;
    CHECK_LE(page.base_rowid + page.Size(), rows);
    auto const& offsets = page.offset.ConstHostVector();
    auto const& entries = page.data.ConstHostVector();
    CHECK(xgn_tree_page(offsets.data(), offsets.size(),
                        reinterpret_cast<xgblood_PageEntry const*>(entries.data()), entries.size(),
                        dense.data() + page.base_rowid * cols, page.Size() * cols));
  }
  DMatrixHandle handle;
  Check(__real_XGDMatrixCreateFromMat_omp(dense.data(), rows, cols, NAN, &handle, 1));
  std::lock_guard lock{mu};
  auto [it, inserted] = handles.emplace(matrix, handle);
  if (!inserted) __real_XGDMatrixFree(handle);
  return it->second;
#else
  std::lock_guard lock{mu};
  return handles.at(matrix);
#endif
}

void Sync(DMatrix const* matrix) {
  auto handle = Native(matrix);
  auto const& meta = matrix->Info();
  auto copy = [&](char const* key, HostDeviceVector<float> const& values) {
    auto const& v = values.ConstHostVector();
    if (!v.empty()) Check(__real_XGDMatrixSetFloatInfo(handle, key, v.data(), v.size()));
  };
  std::vector<char const*> names, types;
  for (auto const& name : meta.feature_names) names.push_back(name.c_str());
  for (auto const& type : meta.feature_type_names) types.push_back(type.c_str());
  if (types.empty()) {
    for (auto type : meta.feature_types.ConstHostVector()) {
      types.push_back(type == FeatureType::kCategorical ? "c" : "q");
    }
  }
  if (!names.empty()) {
    Check(__real_XGDMatrixSetStrFeatureInfo(handle, "feature_name", names.data(), names.size()));
  }
  if (!types.empty()) {
    Check(__real_XGDMatrixSetStrFeatureInfo(handle, "feature_type", types.data(), types.size()));
  }
  copy("label", *meta.labels.Data());
  if (!meta.group_ptr_.empty()) {
    std::vector<unsigned> sizes;
    for (size_t i = 1; i < meta.group_ptr_.size(); ++i) {
      sizes.push_back(meta.group_ptr_[i] - meta.group_ptr_[i - 1]);
    }
    Check(__real_XGDMatrixSetUIntInfo(handle, "group", sizes.data(), sizes.size()));
  }
  copy("weight", meta.weights_);
  copy("base_margin", *meta.base_margin_.Data());
  copy("label_lower_bound", meta.labels_lower_bound_);
  copy("label_upper_bound", meta.labels_upper_bound_);
  copy("feature_weights", meta.feature_weights);
}

template <class T>
class SinglePage : public BatchIteratorImpl<T> {
  std::shared_ptr<T> page_;

 public:
  explicit SinglePage(std::shared_ptr<T> page) : page_{std::move(page)} {}
  T const& operator*() const override { return *page_; }
  SinglePage& operator++() override {
    page_.reset();
    return *this;
  }
  bool AtEnd() const override { return !page_; }
  std::shared_ptr<T const> Page() const override { return page_; }
};

template <class T>
BatchSet<T> Batch(std::shared_ptr<T> page) {
  return BatchSet<T>{BatchIterator<T>{new SinglePage<T>(std::move(page))}};
}

void ReadPage(DMatrix const& matrix, size_t first, size_t end, float missing, SparsePage* page) {
  auto const& info = matrix.Info();
  CHECK_LE(first, end);
  CHECK_LE(end, info.num_row_);
  float const* values;
  Check(xgblood_batch_data(Native(&matrix), info.num_row_, info.num_col_, &values));
  auto rows = end - first;
  auto cols = info.num_col_;
  if (first && cols) values += first * cols;
  auto& ptr = page->offset.HostVector();
  auto& entries = page->data.HostVector();
  page->base_rowid = first;
  ptr.resize(rows + 1);
  size_t count = rows * cols;
  if (!matrix.IsDense() || !std::isnan(missing)) {
    CHECK(xgn_interleave_page(values, count, cols, missing, ptr.data(), ptr.size(), nullptr, 0));
    count = ptr.back();
  }
  entries.resize(count);
  CHECK(xgn_interleave_page(values, rows * cols, cols, missing, ptr.data(), ptr.size(),
                            reinterpret_cast<xgblood_PageEntry*>(entries.data()), entries.size()));
}

std::shared_ptr<SparsePage> Rows(DMatrix const& matrix) {
  auto page = std::make_shared<SparsePage>();
  auto const& meta = matrix.Info();
  auto& ptr = page->offset.HostVector();
  ptr.resize(meta.num_row_ + 1);
  std::vector<unsigned> indices(meta.num_nonzero_);
  std::vector<float> values(indices.size());
  Check(__real_XGDMatrixGetDataAsCSR(Native(&matrix), "{}", ptr.data(), indices.data(),
                                     values.data()));
  auto& entries = page->data.HostVector();
  entries.reserve(indices.size());
  for (size_t i = 0; i < indices.size(); ++i) entries.emplace_back(indices[i], values[i]);
  return page;
}

std::shared_ptr<GHistIndexMatrix> Index(DMatrix const& matrix, BatchParam const& p,
                                        bool quantile = false) {
  auto cuts = Cuts(matrix, p.max_bin, p.hess, quantile);
  return std::make_shared<GHistIndexMatrix>(
      matrix.Ctx(), *Rows(matrix), matrix.Info().feature_types.ConstHostSpan(), std::move(cuts),
      p.max_bin, matrix.IsDense(), std::isnan(p.sparse_thresh) ? 0.2 : p.sparse_thresh);
}

void ReadMeta(DMatrix* matrix) {
  auto handle = Native(matrix);
  auto& info = matrix->Info();
  auto read = [&](char const* key, HostDeviceVector<float>* values) {
    bst_ulong n;
    float const* data;
    Check(__real_XGDMatrixGetFloatInfo(handle, key, &n, &data));
    if (n) values->HostVector().assign(data, data + n);
  };
  read("label", info.labels.Data());
  read("weight", &info.weights_);
  read("base_margin", info.base_margin_.Data());
  read("feature_weights", &info.feature_weights);
  read("label_lower_bound", &info.labels_lower_bound_);
  read("label_upper_bound", &info.labels_upper_bound_);
  for (auto* field : {&info.labels, &info.base_margin_}) {
    if (info.num_row_ && field->Data()->Size()) {
      field->Reshape(info.num_row_, field->Data()->Size() / info.num_row_);
    }
  }
  bst_ulong n;
  unsigned const* ptr;
  Check(__real_XGDMatrixGetUIntInfo(handle, "group_ptr", &n, &ptr));
  if (n) info.group_ptr_.assign(ptr, ptr + n);
  for (auto key : {"feature_name", "feature_type"}) {
    char const** names;
    Check(__real_XGDMatrixGetStrFeatureInfo(handle, key, &n, &names));
    info.SetFeatureInfo(key, names, n);
  }
}

Mat AdoptMatrix(DMatrixHandle handle, bool proxy) {
  Mat out;
  if (proxy)
    out = std::make_shared<data::DMatrixProxy>();
  else
    out = std::make_shared<data::SimpleDMatrix>();
  Bind(out.get(), handle, proxy);
  if (!proxy) ReadMeta(out.get());
  return out;
}
}  // namespace blood

DMatrix::~DMatrix() {
  std::lock_guard lock{blood::mu};
  auto node = blood::handles.extract(this);
  if (node) __real_XGDMatrixFree(node.mapped());
}

DMatrix* DMatrix::Load(std::string const& uri, bool silent) {
  Json cfg{Object{}};
  cfg["uri"] = String{uri};
  cfg["silent"] = Integer{static_cast<int>(silent)};
  DMatrixHandle out;
  blood::Check(__real_XGDMatrixCreateFromURI(Json::Dump(cfg).c_str(), &out));
  auto matrix = std::make_unique<data::SimpleDMatrix>();
  blood::Bind(matrix.get(), out);
  blood::ReadMeta(matrix.get());
  return matrix.release();
}

namespace data {
namespace {
DMatrixHandle EnsureProxy(DMatrixProxy* proxy) {
  {
    std::lock_guard guard{blood::mu};
    auto it = blood::handles.find(proxy);
    if (it != blood::handles.end()) return it->second;
  }
  DMatrixHandle handle;
  blood::Check(__real_XGProxyDMatrixCreate(&handle));
  blood::Bind(proxy, handle, true);
  return handle;
}
}  // namespace

void DMatrixProxy::SetArray(StringView desc) {
  auto adapter = std::make_shared<ArrayAdapter>(desc);
  std::string json{desc.c_str(), desc.size()};
  blood::Check(__real_XGProxyDMatrixSetDataDense(EnsureProxy(this), json.c_str()));
  info_.num_row_ = adapter->NumRows();
  info_.num_col_ = adapter->NumColumns();
  batch_ = std::move(adapter);
}

void DMatrixProxy::SetCsr(char const* ptr, char const* indices, char const* values,
                          bst_feature_t cols, bool host) {
  CHECK(host) << "CUDA is unavailable";
  auto adapter = std::make_shared<CSRArrayAdapter>(StringView{ptr}, StringView{indices},
                                                   StringView{values}, cols);
  // Callers may report allocated capacity. The last row pointer delimits live entries.
  ArrayInterface<1> offsets{StringView{ptr}};
  CHECK_GT(offsets.Shape<0>(), 0);
  auto used = TypedIndex<size_t, 1>{offsets}(adapter->NumRows());
  auto trim = [used](char const* desc) {
    ArrayInterface<1> array{StringView{desc}};
    CHECK_LE(used, array.Shape<0>());
    auto bounded = Json::Load(StringView{desc});
    bounded["shape"] = Array{std::vector<Json>{Json{Integer{static_cast<int64_t>(used)}}}};
    return Json::Dump(bounded);
  };
  blood::Check(__real_XGProxyDMatrixSetDataCSR(EnsureProxy(this), ptr, trim(indices).c_str(),
                                               trim(values).c_str(), cols));
  info_.num_row_ = adapter->NumRows();
  info_.num_col_ = adapter->NumColumns();
  batch_ = std::move(adapter);
}

void Recode(ColumnarAdapter const&, std::vector<float>*);

template <typename Adapter>
SimpleDMatrix::SimpleDMatrix(Adapter* adapter, float missing, int32_t nthread) {
  fmat_ctx_.nthread = nthread;
  size_t rows = adapter->NumRows(), cols = adapter->NumColumns();
  bool infer_rows = rows == kAdapterUnknownSize;
  bool infer_cols = cols == kAdapterUnknownSize;
  if (infer_rows) rows = 0;
  if (infer_cols) cols = 0;
  std::vector<COOTuple> entries;
  std::vector<float> labels, weights;
  adapter->BeforeFirst();
  while (adapter->Next()) {
    auto const& batch = adapter->Value();
    if (infer_rows && batch.kIsRowMajor) rows += batch.Size();
    if (batch.Labels()) labels.insert(labels.end(), batch.Labels(), batch.Labels() + batch.Size());
    if (batch.Weights()) {
      weights.insert(weights.end(), batch.Weights(), batch.Weights() + batch.Size());
    }
    for (size_t i = 0; i < batch.Size(); ++i) {
      auto line = batch.GetLine(i);
      for (size_t j = 0; j < line.Size(); ++j) {
        auto e = line.GetElement(j);
        if (infer_rows && !batch.kIsRowMajor) rows = std::max<size_t>(rows, e.row_idx + 1);
        if (infer_cols) cols = std::max<size_t>(cols, e.column_idx + 1);
        entries.push_back(e);
      }
    }
  }
  if (infer_cols && adapter->NumColumns() != kAdapterUnknownSize) cols = adapter->NumColumns();
  CHECK(!cols || rows <= SIZE_MAX / cols);
  static_assert(sizeof(COOTuple) == sizeof(xgblood_PageCoordinate));
  static_assert(offsetof(COOTuple, row_idx) == offsetof(xgblood_PageCoordinate, row));
  static_assert(offsetof(COOTuple, column_idx) == offsetof(xgblood_PageCoordinate, col));
  static_assert(offsetof(COOTuple, value) == offsetof(xgblood_PageCoordinate, value));
  std::vector<float> dense(rows * cols);
  CHECK(xgn_coordinate_dense(reinterpret_cast<xgblood_PageCoordinate const*>(entries.data()),
                             entries.size(), rows, cols, missing, dense.data(), dense.size()));
  if constexpr (std::is_same_v<Adapter, ColumnarAdapter>) {
    if (adapter->HasCategorical() || adapter->HasRefCategorical()) {
      Recode(*adapter, &dense);
      auto cats = adapter->HasRefCategorical() ? adapter->RefCats() : adapter->Cats();
      info_.Cats(std::make_shared<CatContainer>(cats, false));
    }
  }
  DMatrixHandle out;
  blood::Check(__real_XGDMatrixCreateFromMat_omp(dense.data(), rows, cols, NAN, &out, nthread));
  blood::Bind(this, out);
  if (!labels.empty()) {
    info_.labels.Reshape(labels.size(), 1);
    info_.labels.Data()->HostVector() = std::move(labels);
  }
  info_.weights_.HostVector() = std::move(weights);
}

MetaInfo& SimpleDMatrix::Info() { return info_; }
MetaInfo const& SimpleDMatrix::Info() const { return info_; }

DMatrix* SimpleDMatrix::Slice(common::Span<int32_t const> ids) {
  blood::Sync(this);
  DMatrixHandle out;
  blood::Check(__real_XGDMatrixSliceDMatrix(blood::Native(this), ids.data(), ids.size(), &out));
  auto matrix = std::make_unique<SimpleDMatrix>();
  blood::Bind(matrix.get(), out);
  blood::ReadMeta(matrix.get());
  matrix->Info().Cats(info_.CatsShared() ? std::const_pointer_cast<CatContainer>(info_.CatsShared())
                                         : nullptr);
  matrix->fmat_ctx_.nthread = fmat_ctx_.nthread;
  return matrix.release();
}

void SimpleDMatrix::SaveToLocalFile(std::string const& path) {
  blood::Sync(this);
  blood::Check(__real_XGDMatrixSaveBinary(blood::Native(this), path.c_str(), 1));
}

BatchSet<SparsePage> SimpleDMatrix::GetRowBatches() {
  if (!sparse_page_->Size()) sparse_page_ = blood::Rows(*this);
  return blood::Batch(sparse_page_);
}

BatchSet<CSCPage> SimpleDMatrix::GetColumnBatches(Context const* ctx) {
  if (!column_page_) {
    auto page = GetRowBatches().begin().Page();
    column_page_ = std::make_shared<CSCPage>(page->GetTranspose(info_.num_col_, ctx->Threads()));
  }
  return blood::Batch(column_page_);
}

BatchSet<SortedCSCPage> SimpleDMatrix::GetSortedColumnBatches(Context const* ctx) {
  if (!sorted_column_page_) {
    auto page = GetRowBatches().begin().Page();
    auto sorted = page->GetTranspose(info_.num_col_, ctx->Threads());
    sorted.SortRows(ctx->Threads());
    sorted_column_page_ = std::make_shared<SortedCSCPage>(std::move(sorted));
  }
  return blood::Batch(sorted_column_page_);
}

BatchSet<GHistIndexMatrix> SimpleDMatrix::GetGradientIndex(Context const*, BatchParam const& p) {
  detail::CheckEmpty(batch_param_, p);
  if (!gradient_index_ || detail::RegenGHist(batch_param_, p)) {
    CHECK(!gradient_index_ || !p.forbid_regen) << "Inconsistent histogram parameters";
    gradient_index_ = blood::Index(*this, p);
    batch_param_ = p.MakeCache();
    batch_param_.hess = {};
  }
  return blood::Batch(gradient_index_);
}

BatchSet<EllpackPage> SimpleDMatrix::GetEllpackBatches(Context const* ctx, BatchParam const& requested) {
#ifdef XGBOOST_USE_CUDA
  auto p = requested.Initialized() ? requested : batch_param_;
  detail::CheckEmpty(batch_param_, p);
  if (!ellpack_page_ || (requested.Initialized() && detail::RegenGHist(batch_param_, p))) {
    CHECK(!ellpack_page_ || !p.forbid_regen);
    CHECK_GE(p.max_bin, 2);
    if (ctx->IsCUDA())
      fmat_ctx_ = *ctx;
    else if (!fmat_ctx_.IsCUDA())
      fmat_ctx_ = ctx->MakeCUDA();
    if (info_.num_col_ == 0) {
      ellpack_page_ = std::make_shared<EllpackPage>(&fmat_ctx_, this, p);
    } else {
      auto index = blood::Index(*this, p);
      ellpack_page_ = blood::Compress(&fmat_ctx_, *index, info_.feature_types);
    }
    batch_param_ = p.MakeCache();
    batch_param_.hess = {};
  }
  return blood::Batch(ellpack_page_);
#else
  throw dmlc::Error("CUDA is unavailable");
#endif
}
BatchSet<ExtSparsePage> SimpleDMatrix::GetExtBatches(Context const*, BatchParam const&) {
  return blood::Batch(std::make_shared<ExtSparsePage>(GetRowBatches().begin().Page()));
}
}  // namespace data

template <class Batch>
bst_idx_t SparsePage::Push(Batch const& batch, float missing, int32_t) {
  auto& rows = offset.HostVector();
  auto& entries = data.HostVector();
  bst_idx_t columns = 0;
  for (size_t i = 0; i < batch.Size(); ++i) {
    auto line = batch.GetLine(i);
    for (size_t j = 0; j < line.Size(); ++j) {
      auto e = line.GetElement(j);
      CHECK_LT(e.column_idx, UINT32_MAX);
      columns = std::max<bst_idx_t>(columns, e.column_idx + 1);
      if (!std::isnan(e.value) && e.value != missing) entries.emplace_back(e.column_idx, e.value);
    }
    rows.push_back(entries.size());
  }
  return columns;
}

template <class Adapter>
DMatrix* DMatrix::Create(Adapter* adapter, float missing, int nthread, std::string const&) {
  return new data::SimpleDMatrix(adapter, missing, nthread);
}

template DMatrix* DMatrix::Create(data::ColumnarAdapter*, float, int, std::string const&);
template DMatrix* DMatrix::Create(data::ArrayAdapter*, float, int, std::string const&);
template DMatrix* DMatrix::Create(data::DenseAdapter*, float, int, std::string const&);
template DMatrix* DMatrix::Create(data::CSRArrayAdapter*, float, int, std::string const&);
template DMatrix* DMatrix::Create(data::CSCArrayAdapter*, float, int, std::string const&);
template DMatrix* DMatrix::Create(data::FileAdapter*, float, int, std::string const&);
using IterAdapter = data::IteratorAdapter<DataIterHandle, XGBCallbackDataIterNext, XGBoostBatchCSR>;
template DMatrix* DMatrix::Create(IterAdapter*, float, int, std::string const&);

template <typename Iter, typename Proxy, typename Reset, typename Next>
DMatrix* DMatrix::Create(Iter iter, Proxy proxy, Reset* reset, Next* next,
                         ExtMemConfig const& config) {
  return new data::SparsePageDMatrix(iter, proxy, reset, next, config);
}
template DMatrix* DMatrix::Create(DataIterHandle, DMatrixHandle, DataIterResetCallback*,
                                  XGDMatrixCallbackNext*, ExtMemConfig const&);

template <typename Iter, typename Proxy, typename Reset, typename Next>
DMatrix* DMatrix::Create(Iter iter, Proxy proxy, std::shared_ptr<DMatrix> ref, Reset* reset,
                         Next* next, bst_bin_t bins, ExtMemConfig const& config) {
  return new data::ExtMemQuantileDMatrix(iter, proxy, std::move(ref), reset, next, bins, config);
}

template DMatrix* DMatrix::Create(DataIterHandle, DMatrixHandle, std::shared_ptr<DMatrix>,
                                  DataIterResetCallback*, XGDMatrixCallbackNext*, bst_bin_t,
                                  ExtMemConfig const&);

namespace data {
std::string MakeCachePrefix(std::string prefix) {
  if (prefix.empty()) prefix = "DMatrix";
  if (std::filesystem::is_directory(prefix)) prefix += "/DMatrix";
  if (XGCommunicatorIsDistributed()) prefix += "-r" + std::to_string(XGCommunicatorGetRank());
  return prefix;
}

namespace {
struct Input {
  DataIterHandle stream;
  DMatrixHandle proxy;
  DataIterResetCallback* reset;
  XGDMatrixCallbackNext* next;
  ExternalDataInfo& meta;
  size_t passes{0};

  static void Reset(void* raw) {
    auto& in = *static_cast<Input*>(raw);
    in.reset(in.stream);
    ++in.passes;
  }
  static int Next(void* raw) {
    auto& in = *static_cast<Input*>(raw);
    int rc = in.next(in.stream);
    if (rc > 0 && in.passes <= 1) {
      bst_ulong n;
      blood::Check(__real_XGDMatrixNumRow(in.proxy, &n));
      in.meta.n_batches++;
      in.meta.accumulated_rows += n;
      in.meta.base_rowids.push_back(in.meta.accumulated_rows);
    }
    return rc;
  }
};

}  // namespace

IterativeDMatrix::IterativeDMatrix(DataIterHandle iter, DMatrixHandle proxy,
                                   std::shared_ptr<DMatrix> ref, DataIterResetCallback* reset,
                                   XGDMatrixCallbackNext* next, float missing, int nthread,
                                   bst_bin_t max_bin)
    : batch_{max_bin, 0.2}, proxy_{proxy} {
  fmat_ctx_.nthread = nthread;
  Json cfg{Object{}};
  cfg["missing"] = Number{missing};
  cfg["max_bin"] = Integer{max_bin};
  DMatrixHandle out;
  if (ref) {
    blood::Sync(ref.get());
    ref->GetBatches<GHistIndexMatrix>(&fmat_ctx_, batch_);
  }
  blood::Check(__real_XGQuantileDMatrixCreateFromCallback(iter, blood::Matrix(proxy),
                                                          blood::Native(ref.get()), reset, next,
                                                          Json::Dump(cfg).c_str(), &out));
  blood::Bind(this, out);
  blood::ReadMeta(this);
  ghist_ = blood::Index(*this, batch_, true);
#ifdef XGBOOST_USE_CUDA
  if (MakeProxy(proxy)->Device().IsCUDA()) {
    fmat_ctx_ = *MakeProxy(proxy)->Ctx();
    if (ref && !ref->PageExists<EllpackPage>()) ref->GetBatches<EllpackPage>(&fmat_ctx_, batch_);
    GetEllpackBatches(&fmat_ctx_, batch_);
  }
#endif
}

BatchSet<GHistIndexMatrix> IterativeDMatrix::GetGradientIndex(Context const*, BatchParam const& p) {
  CHECK(!p.Initialized() || p.max_bin == batch_.max_bin);
  return blood::Batch(ghist_);
}

#ifndef XGBOOST_USE_CUDA
BatchSet<EllpackPage> IterativeDMatrix::GetEllpackBatches(Context const*, BatchParam const&) {
  throw dmlc::Error("CUDA is unavailable");
}

#endif
BatchSet<ExtSparsePage> IterativeDMatrix::GetExtBatches(Context const*, BatchParam const&) {
  return blood::Batch(std::make_shared<ExtSparsePage>(blood::Rows(*this)));
}

ExtMemQuantileDMatrix::ExtMemQuantileDMatrix(DataIterHandle iter, DMatrixHandle proxy,
                                             std::shared_ptr<DMatrix> ref,
                                             DataIterResetCallback* reset,
                                             XGDMatrixCallbackNext* next, bst_bin_t bins,
                                             ExtMemConfig const& config)
    : cache_prefix_{MakeCachePrefix(config.cache)}, on_host_{config.on_host}, batch_{bins, 0.2} {
  fmat_ctx_.nthread = config.n_threads;
  Json options{Object{}};
  options["missing"] = Number{config.missing};
  options["max_bin"] = Integer{bins};
  options["cache_prefix"] = String{cache_prefix_};
  if (ref) blood::Sync(ref.get());
  ExternalDataInfo meta;
  Input input{iter, blood::Matrix(proxy), reset, next, meta};
  DMatrixHandle out;
  blood::Check(__real_XGExtMemQuantileDMatrixCreateFromCallback(
      &input, input.proxy, blood::Native(ref.get()), Input::Reset, Input::Next,
      Json::Dump(options).c_str(), &out));
  blood::Bind(this, out);
  blood::ReadMeta(this);
  CHECK_EQ(meta.accumulated_rows, info_.num_row_);
  n_batches_ = meta.n_batches;
  batch_ptr_ = std::move(meta.base_rowids);
  auto cuts = blood::Cuts(*this, bins, {}, true);
  auto source = std::make_shared<DataIterProxy<DataIterResetCallback, XGDMatrixCallbackNext>>(
      iter, reset, next);
#ifdef XGBOOST_USE_CUDA
  if (MakeProxy(proxy)->Device().IsCUDA()) {
    fmat_ctx_ = *MakeProxy(proxy)->Ctx();
    fmat_ctx_.nthread = config.n_threads;
    batch_.n_prefetch_batches = ::xgboost::cuda_impl::DftPrefetchBatches();
    source->Reset();
    CHECK(source->Next());
    InitFromCUDA(&fmat_ctx_, source, proxy, batch_, ref, config);
    return;
  }
#endif
  auto path = MakeCache(this, ".gradient_index.page", false, cache_prefix_, &cache_info_);
  CHECK(!std::filesystem::exists(path));
  try {
    ghist_index_source_ = std::make_shared<ExtGradientIndexPageSource>(
        &fmat_ctx_, config.missing, &info_, cache_info_.at(path), batch_, std::move(cuts), source,
        MakeProxy(proxy), batch_ptr_);
    while (!ghist_index_source_->AtEnd()) (void)++*ghist_index_source_;
    CHECK_EQ(cache_info_.at(path)->Size(), n_batches_);
  } catch (...) {
    std::remove(path.c_str());
    throw;
  }
}

ExtMemQuantileDMatrix::~ExtMemQuantileDMatrix() {
  ghist_index_source_.reset();
#ifdef XGBOOST_USE_CUDA
  std::visit([](auto& p) { p.reset(); }, ellpack_page_source_);
#endif
  for (auto const& [path, cache] : cache_info_) std::remove(path.c_str());
}

void ExtGradientIndexPageSource::Fetch() {
  if (ReadCache()) return;
  auto& shape = proxy_->Info();
  auto proxy = blood::Native(proxy_);
  blood::Check(__real_XGDMatrixNumRow(proxy, &shape.num_row_));
  blood::Check(__real_XGDMatrixNumCol(proxy, &shape.num_col_));
  blood::Check(__real_XGDMatrixNumNonMissing(proxy, &shape.num_nonzero_));
  CHECK_EQ(shape.num_col_, info_->num_col_);
  CHECK_EQ(shape.num_row_, base_rows_.at(count_ + 1) - base_rows_.at(count_));
  SparsePage batch;
  blood::ReadPage(*proxy_, 0, shape.num_row_, missing_, &batch);
  batch.base_rowid = base_rows_[count_];
  page_ = std::make_shared<GHistIndexMatrix>(ctx_, batch, info_->feature_types.ConstHostSpan(),
                                             cuts_, p_.max_bin, info_->IsDense(), p_.sparse_thresh);
  WriteCache();
}

BatchSet<GHistIndexMatrix> ExtMemQuantileDMatrix::GetGradientIndex(Context const*,
                                                                   BatchParam const& p) {
  CHECK(!p.Initialized() || p.max_bin == batch_.max_bin);
  CHECK(ghist_index_source_) << "Expected a host gradient index";
  ghist_index_source_->Reset(p);
  return BatchSet<GHistIndexMatrix>{BatchIterator<GHistIndexMatrix>{ghist_index_source_}};
}
#ifndef XGBOOST_USE_CUDA
BatchSet<EllpackPage> ExtMemQuantileDMatrix::GetEllpackBatches(Context const*, BatchParam const&) {
  throw dmlc::Error("CUDA is unavailable");
}
#endif
BatchSet<ExtSparsePage> ExtMemQuantileDMatrix::GetExtBatches(Context const*, BatchParam const&) {
  throw dmlc::Error("External memory has no single CSR page");
}

SparsePageDMatrix::SparsePageDMatrix(DataIterHandle iter, DMatrixHandle proxy,
                                     DataIterResetCallback* reset, XGDMatrixCallbackNext* next,
                                     ExtMemConfig const& c)
    : proxy_{proxy},
      iter_{iter},
      reset_{reset},
      next_{next},
      missing_{c.missing},
      cache_prefix_{c.cache},
      on_host_{c.on_host},
      cache_host_ratio_{c.cache_host_ratio},
      min_cache_page_bytes_{c.min_cache_page_bytes} {
  fmat_ctx_.nthread = c.n_threads;
  Json cfg{Object{}};
  cfg["missing"] = Number{missing_};
  cfg["cache_prefix"] = String{cache_prefix_};
  DMatrixHandle out;
  Input input{iter, blood::Matrix(proxy), reset, next, ext_info_};
  blood::Check(__real_XGDMatrixCreateFromCallback(&input, input.proxy, Input::Reset, Input::Next,
                                                  Json::Dump(cfg).c_str(), &out));
  blood::Bind(this, out);
  CHECK_EQ(ext_info_.accumulated_rows, info_.num_row_);
  blood::ReadMeta(this);
  cache_prefix_ = MakeCachePrefix(cache_prefix_);
  auto path = MakeCache(this, ".row.page", false, cache_prefix_, &cache_info_);
  auto cache = cache_info_.at(path);
  CHECK(!std::filesystem::exists(path)) << "Cache already exists: " << path;
  try {
    {
      common::AlignedFileWriteStream writer{StringView{path}, "wb"};
      std::unique_ptr<SparsePageFormat<SparsePage>> format{CreatePageFormat<SparsePage>("raw")};
      for (size_t i = 0; i < ext_info_.n_batches; ++i) {
        auto begin = ext_info_.base_rowids.at(i), end = ext_info_.base_rowids.at(i + 1);
        SparsePage page;
        blood::ReadPage(*this, begin, end, NAN, &page);
        cache->Push(format->Write(page, &writer));
      }
    }
    cache->Commit();
    sparse_page_source_ = std::make_shared<SparsePageSource>(
        DataIterProxy{iter_, reset_, next_}, nullptr, missing_, fmat_ctx_.Threads(), info_.num_col_,
        ext_info_.n_batches, cache);
  } catch (...) {
    std::remove(path.c_str());
    throw;
  }
}

SparsePageDMatrix::~SparsePageDMatrix() {
  ghist_index_source_.reset();
  column_source_.reset();
  sorted_column_source_.reset();
  sparse_page_source_.reset();
#ifdef XGBOOST_USE_CUDA
  std::visit([](auto& p) { p.reset(); }, ellpack_page_source_);
#endif
  for (auto const& [path, cache] : cache_info_) std::remove(path.c_str());
}
MetaInfo& SparsePageDMatrix::Info() { return info_; }
MetaInfo const& SparsePageDMatrix::Info() const { return info_; }

#ifdef XGBOOST_USE_CUDA
void SparsePageDMatrix::InitializeSparsePage(Context const*) {
  CHECK(sparse_page_source_);
  sparse_page_source_->Reset({});
}
#endif
BatchSet<SparsePage> SparsePageDMatrix::GetRowBatches() {
  sparse_page_source_->Reset({});
  return BatchSet<SparsePage>{BatchIterator<SparsePage>{sparse_page_source_}};
}

BatchSet<GHistIndexMatrix> SparsePageDMatrix::GetGradientIndex(Context const* ctx,
                                                               BatchParam const& p) {
  auto param = p.Initialized() ? p : batch_param_;
  CHECK(param.Initialized());
  auto path = MakeCache(this, ".gradient_index.page", false, cache_prefix_, &cache_info_);
  auto& cache = cache_info_.at(path);
  if (ghist_index_source_ && cache->written && !param.regen && !param.ParamNotEqual(batch_param_)) {
    ghist_index_source_->Reset(param);
  } else {
    CHECK(!ghist_index_source_ || !param.forbid_regen);
    ghist_index_source_.reset();
    cache = std::make_shared<Cache>(false, cache->name, cache->format, false);
    auto cuts = blood::Cuts(*this, param.max_bin, param.hess, false);
    sparse_page_source_->Reset(param);
    ghist_index_source_ = std::make_shared<GradientIndexPageSource>(
        ctx, missing_, info_.num_col_, ext_info_.n_batches, cache, param, std::move(cuts),
        IsDense(), info_.feature_types.ConstHostSpan(), sparse_page_source_);
    batch_param_ = param.MakeCache();
    batch_param_.hess = {};
  }
  return BatchSet<GHistIndexMatrix>{BatchIterator<GHistIndexMatrix>{ghist_index_source_}};
}
BatchSet<CSCPage> SparsePageDMatrix::GetColumnBatches(Context const*) {
  if (column_source_)
    column_source_->Reset({});
  else {
    sparse_page_source_->Reset({});
    auto path = MakeCache(this, ".col.page", false, cache_prefix_, &cache_info_);
    column_source_ = std::make_shared<CSCPageSource>(missing_, fmat_ctx_.Threads(), info_.num_col_,
                                                     ext_info_.n_batches, cache_info_.at(path),
                                                     sparse_page_source_);
  }
  return BatchSet<CSCPage>{BatchIterator<CSCPage>{column_source_}};
}
BatchSet<SortedCSCPage> SparsePageDMatrix::GetSortedColumnBatches(Context const*) {
  if (sorted_column_source_)
    sorted_column_source_->Reset({});
  else {
    sparse_page_source_->Reset({});
    auto path = MakeCache(this, ".sorted.col.page", false, cache_prefix_, &cache_info_);
    sorted_column_source_ = std::make_shared<SortedCSCPageSource>(
        missing_, fmat_ctx_.Threads(), info_.num_col_, ext_info_.n_batches, cache_info_.at(path),
        sparse_page_source_);
  }
  return BatchSet<SortedCSCPage>{BatchIterator<SortedCSCPage>{sorted_column_source_}};
}
#ifndef XGBOOST_USE_CUDA
BatchSet<EllpackPage> SparsePageDMatrix::GetEllpackBatches(Context const*, BatchParam const&) {
  throw dmlc::Error("CUDA is unavailable");
}
#endif
}  // namespace data
}  // namespace xgboost
