#include "plugin/sycl/common/hist_util.h"
#include "xgb.h"

namespace xgboost::sycl::common {
namespace {
template <typename T>
using DeviceHist = GHistRow<T, MemoryType::on_device>;

template <typename T>
std::vector<T> Read(::sycl::queue* queue, void const* src, size_t count) {
  std::vector<T> host(count);
  if (count) queue->memcpy(host.data(), src, count * sizeof(T)).wait_and_throw();
  return host;
}

// Finish the upload before releasing its temporary host storage.
template <typename T>
::sycl::event Write(::sycl::queue* queue, DeviceHist<T>* out, std::vector<T> const& values) {
  if (values.empty()) return {};
  auto event = queue->memcpy(out->Data(), values.data(), values.size() * sizeof(T));
  event.wait_and_throw();
  return event;
}
}  // namespace

template <typename T>
void InitHist(::sycl::queue* queue, DeviceHist<T>* out, size_t count, ::sycl::event* event) {
  CHECK_LE(count, out->Size());
  if (count) *event = queue->memset(out->Data(), 0, count * sizeof(*out->Data()), *event);
}

template <typename T>
void CopyHist(::sycl::queue* queue, DeviceHist<T>* out, DeviceHist<T> const& src, size_t count) {
  CHECK_LE(count, out->Size());
  CHECK_LE(count, src.Size());
  if (count && out->Data() != src.DataConst())
    queue->memcpy(out->Data(), src.DataConst(), count * sizeof(*out->Data())).wait_and_throw();
}

template <typename T>
::sycl::event SubtractionHist(::sycl::queue* queue, DeviceHist<T>* out, DeviceHist<T> const& parent,
                              DeviceHist<T> const& sibling, size_t count, ::sycl::event event) {
  CHECK_LE(count, out->Size());
  CHECK_LE(count, parent.Size());
  CHECK_LE(count, sibling.Size());
  event.wait_and_throw();
  auto n = 2 * count;
  auto lhs = Read<T>(queue, parent.DataConst(), n);
  auto rhs = Read<T>(queue, sibling.DataConst(), n);
  std::vector<T> result(n);
  if constexpr (std::is_same_v<T, float>) {
    CHECK(xgn_sycl_subtract(result.data(), n, lhs.data(), n, rhs.data(), n));
  } else {
    CHECK(xgn_hist_reduce(result.data(), n, lhs.data(), n, rhs.data(), n));
  }
  return Write(queue, out, result);
}

template <typename T>
void GHistBuilder<T>::SubtractionTrick(GHistRowT<MemoryType::on_device>* out,
                                      GHistRowT<MemoryType::on_device> const& sibling,
                                      GHistRowT<MemoryType::on_device> const& parent) {
  SubtractionHist(qu_, out, parent, sibling, out->Size(), {});
}

template <typename T>
::sycl::event GHistBuilder<T>::BuildHist(
    HostDeviceVector<GradientPair> const& gradients, RowSetCollection::Elem const& rows,
    GHistIndexMatrix const& matrix, GHistRowT<MemoryType::on_device>* out, bool dense,
    GHistRowT<MemoryType::on_device>*, DeviceProperties const&, ::sycl::event event, bool) {
  static_assert(sizeof(GradientPair) == 2 * sizeof(float));
  static_assert(sizeof(xgboost::detail::GradientPairInternal<T>) == 2 * sizeof(T));
  CHECK_LE(matrix.nbins, out->Size());
  event.wait_and_throw();
  auto width = matrix.index.GetBinTypeSize();
  auto codes = Read<uint8_t>(qu_, matrix.index.data<uint8_t>(), matrix.index.Size() * width);
  auto selected = Read<size_t>(qu_, rows.begin, rows.Size());
  auto pairs = Read<float>(qu_, gradients.ConstDevicePointer(), 2 * gradients.Size());
  auto const& offsets = matrix.cut.cut_ptrs_.ConstHostVector();
  CHECK(!offsets.empty() && offsets.back() == matrix.nbins);
  std::vector<T> result(2 * matrix.nbins);
  auto build = [&](float* single, size_t n, double* precise, size_t m) {
    CHECK(xgn_sycl_build_hist(pairs.data(), pairs.size(), selected.data(), selected.size(),
                              codes.data(), codes.size(), width, dense ? matrix.nfeatures : matrix.row_stride,
                              offsets.data(), offsets.size(), dense, single, n, precise, m));
  };
  if constexpr (std::is_same_v<T, float>) {
    build(result.data(), result.size(), nullptr, 0);
  } else {
    build(nullptr, 0, result.data(), result.size());
  }
  return Write(qu_, out, result);
}

template class GHistBuilder<float>;
template class GHistBuilder<double>;
template void InitHist(::sycl::queue*, DeviceHist<float>*, size_t, ::sycl::event*);
template void InitHist(::sycl::queue*, DeviceHist<double>*, size_t, ::sycl::event*);
template void CopyHist(::sycl::queue*, DeviceHist<float>*, DeviceHist<float> const&, size_t);
template void CopyHist(::sycl::queue*, DeviceHist<double>*, DeviceHist<double> const&, size_t);
template ::sycl::event SubtractionHist(::sycl::queue*, DeviceHist<float>*, DeviceHist<float> const&,
                                        DeviceHist<float> const&, size_t, ::sycl::event);
template ::sycl::event SubtractionHist(::sycl::queue*, DeviceHist<double>*, DeviceHist<double> const&,
                                        DeviceHist<double> const&, size_t, ::sycl::event);
}  // namespace xgboost::sycl::common
