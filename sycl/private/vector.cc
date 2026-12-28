#include "plugin/sycl/context_helper.h"
#include "plugin/sycl/device_manager.h"
#include "src/collective/communicator-inl.h"
#include "xgboost/tree_model.h"
#include "xgb.h"

namespace xgboost::sycl {
::sycl::queue* DeviceManager::GetQueue(DeviceOrd const& spec) const {
  static auto queues = [] {
    std::vector<::sycl::queue> devices;
    for (auto const& device : ::sycl::device::get_devices()) {
      if (device.is_cpu() || device.is_gpu()) devices.emplace_back(device);
    }
    return devices;
  }();
  auto ordinal = collective::IsDistributed() ? collective::GetRank() : spec.ordinal;
  if (ordinal < 0) ordinal = 0;
  for (auto& queue : queues) {
    auto device = queue.get_device();
    if (spec.IsSyclCPU() && !device.is_cpu()) continue;
    if (spec.IsSyclGPU() && !device.is_gpu()) continue;
    if (ordinal-- == 0) return &queue;
  }
  throw dmlc::Error("No SYCL queue for " + spec.Name());
}

DeviceOrd DeviceFP64(DeviceOrd const& spec) {
  DeviceManager manager;
  auto device = manager.GetQueue(spec)->get_device();
  return device.has(::sycl::aspect::fp64) ? spec : DeviceOrd::CPU();
}
}  // namespace xgboost::sycl

namespace xgboost {
template <class T>
class HostDeviceVectorImpl {
 public:
  DeviceOrd device{DeviceOrd::CPU()};
  GPUAccess mode{kNone};
  std::vector<T> host;
  ::sycl::queue* queue{nullptr};
  T* buffer{nullptr};
  size_t capacity{0};

  HostDeviceVectorImpl(std::vector<T> input, DeviceOrd spec) : host{std::move(input)} {
    Set(spec);
    if (queue) Access(true, true);
  }
  ~HostDeviceVectorImpl() { Release(); }
  void Release() {
    if (buffer) ::sycl::free(buffer, *queue);
    buffer = nullptr;
    capacity = 0;
  }
  void Set(DeviceOrd spec) {
    if (device == spec) return;
    auto next = spec.IsSycl() ? sycl::DeviceManager{}.GetQueue(spec) : nullptr;
    Access(false, true);
    Release();
    device = spec;
    queue = next;
  }
  void Access(bool on_device, bool write) {
    auto next = xgn_sycl_access(mode, on_device, write);
    if (on_device && host.size() > capacity) {
      CHECK(queue);
      Release();
      buffer = ::sycl::malloc_device<T>(host.size(), *queue);
      CHECK(buffer);
      capacity = host.size();
    }
    if ((next & 4) && !host.empty()) {
      T* dst = on_device ? buffer : host.data();
      T const* src = on_device ? host.data() : buffer;
      queue->memcpy(dst, src, host.size() * sizeof(T)).wait_and_throw();
    }
    mode = static_cast<GPUAccess>(next & 3);
  }
};

template <class T>
HostDeviceVector<T>::HostDeviceVector(size_t size, T value, DeviceOrd device)
    : impl_{new HostDeviceVectorImpl<T>(std::vector<T>(size, value), device)} {}
template <class T>
HostDeviceVector<T>::HostDeviceVector(std::initializer_list<T> values, DeviceOrd device)
    : impl_{new HostDeviceVectorImpl<T>(values, device)} {}
template <class T>
HostDeviceVector<T>::HostDeviceVector(std::vector<T> const& values, DeviceOrd device)
    : impl_{new HostDeviceVectorImpl<T>(values, device)} {}
template <class T>
HostDeviceVector<T>::~HostDeviceVector() { delete impl_; }
template <class T>
HostDeviceVector<T>::HostDeviceVector(HostDeviceVector&& from) : HostDeviceVector() {
  std::swap(impl_, from.impl_);
}
template <class T>
HostDeviceVector<T>& HostDeviceVector<T>::operator=(HostDeviceVector&& from) {
  if (this != &from) {
    HostDeviceVector tmp{std::move(from)};
    std::swap(tmp.impl_, impl_);
  }
  return *this;
}
template <class T>
size_t HostDeviceVector<T>::Size() const { return impl_->host.size(); }
template <class T>
DeviceOrd HostDeviceVector<T>::Device() const { return impl_->device; }
template <class T>
void HostDeviceVector<T>::SetDevice(DeviceOrd spec) const { impl_->Set(spec); }
template <class T>
GPUAccess HostDeviceVector<T>::DeviceAccess() const { return impl_->mode; }
template <class T>
bool HostDeviceVector<T>::HostCanRead() const { return impl_->mode != kWrite; }
template <class T>
bool HostDeviceVector<T>::HostCanWrite() const { return impl_->mode == kNone; }
template <class T>
bool HostDeviceVector<T>::DeviceCanRead() const { return impl_->mode != kNone; }
template <class T>
bool HostDeviceVector<T>::DeviceCanWrite() const { return impl_->mode == kWrite; }
template <class T>
T* HostDeviceVector<T>::DevicePointer() {
  if (!impl_->queue) return HostPointer();
  impl_->Access(true, true);
  return impl_->buffer;
}
template <class T>
T const* HostDeviceVector<T>::ConstDevicePointer() const {
  if (!impl_->queue) return ConstHostPointer();
  impl_->Access(true, false);
  return impl_->buffer;
}
template <class T>
common::Span<T> HostDeviceVector<T>::DeviceSpan() { return {DevicePointer(), Size()}; }
template <class T>
common::Span<T const> HostDeviceVector<T>::ConstDeviceSpan() const {
  return {ConstDevicePointer(), Size()};
}
template <class T>
std::vector<T>& HostDeviceVector<T>::HostVector() {
  impl_->Access(false, true);
  return impl_->host;
}
template <class T>
std::vector<T> const& HostDeviceVector<T>::ConstHostVector() const {
  impl_->Access(false, false);
  return impl_->host;
}
template <class T>
void HostDeviceVector<T>::Resize(size_t n) { Resize(n, T{}); }
template <class T>
void HostDeviceVector<T>::Resize(size_t n, T value) {
  if (n == Size()) return;
  bool device = impl_->queue && (DeviceCanWrite() || Empty());
  HostVector().resize(n, value);
  if (device) DevicePointer();
}
template <class T>
void HostDeviceVector<T>::Fill(T value) {
  if (DeviceCanWrite() && Size()) {
    impl_->queue->fill(impl_->buffer, value, Size()).wait_and_throw();
  } else {
    auto& data = HostVector();
    std::fill(data.begin(), data.end(), value);
  }
}
template <class T>
void HostDeviceVector<T>::Copy(std::vector<T> const& data) {
  CHECK_EQ(Size(), data.size());
  auto was_device = DeviceCanWrite();
  HostVector() = data;
  if (was_device) DevicePointer();
}
template <class T>
void HostDeviceVector<T>::Copy(std::initializer_list<T> data) { Copy(std::vector<T>(data)); }
template <class T>
void HostDeviceVector<T>::Copy(HostDeviceVector const& other) {
  if (this == &other) return;
  if (!impl_->queue && other.Device().IsSycl()) SetDevice(other.Device());
  Copy(other.ConstHostVector());
}
template <class T>
void HostDeviceVector<T>::Extend(HostDeviceVector const& other) {
  bool device = DeviceCanWrite();
  auto& dst = HostVector();
  if (this == &other) {
    auto copy = dst;
    dst.insert(dst.end(), copy.begin(), copy.end());
  } else {
    auto const& src = other.ConstHostVector();
    dst.insert(dst.end(), src.begin(), src.end());
  }
  if (device) DevicePointer();
}

template class HostDeviceVector<float>;
template class HostDeviceVector<double>;
template class HostDeviceVector<GradientPair>;
template class HostDeviceVector<GradientPairPrecise>;
template class HostDeviceVector<int32_t>;
template class HostDeviceVector<uint32_t>;
template class HostDeviceVector<uint8_t>;
template class HostDeviceVector<int8_t>;
template class HostDeviceVector<FeatureType>;
template class HostDeviceVector<Entry>;
template class HostDeviceVector<bst_idx_t>;
template class HostDeviceVector<RegTree::Node>;
template class HostDeviceVector<RegTree::CategoricalSplitMatrix::Segment>;
template class HostDeviceVector<RTreeNodeStat>;
}  // namespace xgboost
