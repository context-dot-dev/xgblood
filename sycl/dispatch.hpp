#pragma once
#include <sycl/sycl.hpp>

// AdaptiveCpp's omp target can call the native Blood ABI and address the
// matrix's existing storage. Queue completion fences every borrowed pointer.
namespace xgb_sycl {
inline std::atomic<uint64_t> submissions{0};

inline sycl::queue& queue() {
  static sycl::queue q(sycl::cpu_selector_v, [](sycl::exception_list errors) {
    for (auto const& error : errors) std::rethrow_exception(error);
  });
  return q;
}

inline std::string select(std::string const& name) {
  if (name != "sycl" && name != "sycl:cpu" && name != "sycl:cpu:0")
    throw std::invalid_argument("Unavailable SYCL device " + name);
  auto device = queue().get_device();
  if (device.get_backend() != sycl::backend::omp || !device.is_cpu() ||
      !device.has(sycl::aspect::usm_system_allocations))
    throw std::runtime_error("Blood requires the AdaptiveCpp OpenMP CPU device with system USM");
  return "sycl:cpu:0";
}

template <class Kernel>
void parallel(size_t n, Kernel kernel) {
  if (n == 1)
    queue().single_task([=]() { kernel(0); }).wait_and_throw();
  else
    queue()
        .parallel_for(sycl::range<1>(n), [=](sycl::id<1> id) { kernel(id[0]); })
        .wait_and_throw();
  ++submissions;
}

template <class Kernel>
int tiles(size_t rows, Kernel kernel) {
  if (!rows) return 0;
  static auto const units = queue().get_device().get_info<sycl::info::device::max_compute_units>();
  size_t block = std::max<size_t>(256, 1 + (rows - 1) / (2 * units));
  size_t n = 1 + (rows - 1) / block;
  std::vector<int> status(n);
  auto results = status.data();
  parallel(n, [=](size_t i) {
    size_t start = i * block;
    results[i] = kernel(start, std::min(block, rows - start));
  });
  return *std::min_element(status.begin(), status.end());
}

inline uint64_t index(float const* x, size_t len, uint64_t cols, uint64_t limit,
                      float const* weights, size_t nw, uint32_t* bins, size_t nb, uint64_t* offsets,
                      size_t no, float* cuts, size_t cap, uint8_t* bytes, size_t nbytes) {
  if (!cols || !len || len % cols || nb != len || nbytes != len || no != cols + 1) return 0;
  auto stride = cap / cols;
  parallel(cols, [=](size_t col) {
    offsets[col + 1] =
        xgn_sycl_cuts(x, len, cols, col, limit, weights, nw, cuts + col * stride, stride);
  });
  auto size = xgn_sycl_pack(cuts, cap, offsets, no);
  if (!size) return 0;
  auto status = tiles(len / cols, [=](size_t first, size_t n) {
    auto offset = first * cols;
    return xgn_sycl_bins(x + offset, n * cols, cuts, size, offsets, no, bins + offset, n * cols,
                         bytes + offset, n * cols);
  });
  return status ? 2 * size + (status == 2) : 0;
}

inline int predict(float const* x, size_t len, uint64_t cols, xgblood_Node const* nodes, size_t nn,
                   uint32_t const* roots, size_t nt, float const* base, size_t width,
                   float const* initial, size_t ni, uint32_t objective, uint32_t mode, float* out,
                   size_t size, uint32_t const* masks, size_t nm) {
  if (!len || !cols || len % cols || size % (len / cols) || (ni && ni != len / cols * width))
    return 0;
  auto stride = size / (len / cols);
  return tiles(len / cols, [=](size_t first, size_t n) {
    return xgb_predict(x + first * cols, n * cols, cols, nodes, nn, roots, nt, base, width,
                       ni ? initial + first * width : nullptr, ni ? n * width : 0, objective, mode,
                       out + first * stride, n * stride, masks, nm);
  });
}

inline int explain(float const* x, size_t len, uint64_t cols, xgblood_Node const* nodes, size_t nn,
                   uint32_t const* roots, size_t nt, float const* leaves, size_t nl,
                   float const* base, size_t width, float const* initial, size_t ni, float* out,
                   size_t size, uint32_t const* masks, size_t nm, uint32_t mode) {
  if (!len || !cols || len % cols || size % (len / cols) || (ni && ni != len / cols * width))
    return 0;
  auto stride = size / (len / cols);
  return tiles(len / cols, [=](size_t first, size_t n) {
    return xgn_explain(x + first * cols, n * cols, cols, nodes, nn, roots, nt, leaves, nl, base,
                       width, ni ? initial + first * width : nullptr, ni ? n * width : 0,
                       out + first * stride, n * stride, masks, nm, mode);
  });
}

template <auto A, auto B>
constexpr bool same = false;
template <auto A>
constexpr bool same<A, A> = true;

template <auto Fn, class... Args>
auto run(Args... args) {
  if constexpr (same<Fn, xgn_index>) {
    return index(args...);
  } else if constexpr (same<Fn, xgb_predict>) {
    return predict(args...);
  } else if constexpr (same<Fn, xgn_explain>) {
    return explain(args...);
  } else {
    // Keep stateful tree growth and its RNG serial within each boosting round.
    decltype(Fn(args...)) result{};
    auto output = &result;
    queue().single_task([=]() { *output = Fn(args...); }).wait_and_throw();
    ++submissions;
    return result;
  }
}
}  // namespace xgb_sycl

extern "C" __attribute__((visibility("default"))) uint64_t XGBloodSyclSubmissions() {
  return xgb_sycl::submissions.load();
}
