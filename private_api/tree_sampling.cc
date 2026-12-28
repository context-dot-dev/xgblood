#include "src/tree/fit_stump.h"
#include "src/tree/hist/sampler.h"
#include "xgb.h"

namespace xgboost::tree::cpu_impl {
namespace {
std::vector<float> Pairs(linalg::MatrixView<GradientPair const> matrix) {
  std::vector<float> pairs;
  pairs.reserve(2 * matrix.Size());
  for (auto it = linalg::cbegin(matrix); it != linalg::cend(matrix); ++it) {
    pairs.push_back((*it).GetGrad());
    pairs.push_back((*it).GetHess());
  }
  return pairs;
}

void SampleRows(linalg::MatrixView<GradientPair const> split, linalg::MatrixView<GradientPair> out,
                float rate, int method, uint32_t seed) {
  CHECK_EQ(split.Shape(0), out.Shape(0));
  auto input = Pairs(split), values = Pairs(out);
  CHECK(xgn_tree_sample(input.data(), input.size(), values.data(), values.size(), split.Shape(0),
                        rate, method, seed));
  auto it = linalg::begin(out);
  for (std::size_t i = 0; i < values.size(); i += 2)
    *it++ = GradientPair{values[i], values[i + 1]};
}
}  // namespace

void Sampler::Sample(Context const* ctx, linalg::MatrixView<GradientPair> out) {
  is_sampling_ = out.Shape(0) && subsample_ < 1.0f;
  if (!is_sampling_) return;
  initial_seed_ = ctx->Rng()();
  SampleRows(out, out, subsample_, sampling_method_, initial_seed_);
}

void Sampler::ApplySampling(Context const*, linalg::MatrixView<GradientPair const> split,
                            linalg::Matrix<GradientPair>* values) const {
  if (is_sampling_)
    SampleRows(split, values->HostView(), subsample_, sampling_method_, initial_seed_);
}

std::vector<float> CalcRegAbsGrad(Context const*, linalg::MatrixView<GradientPair const> split,
                                  std::vector<float>* thresholds) {
  auto pairs = Pairs(split);
  std::vector<float> result(split.Shape(0));
  thresholds->resize(result.size() + 1);
  CHECK(xgn_tree_magnitudes(pairs.data(), pairs.size(), result.data(), result.size(),
                            thresholds->data(), thresholds->size()));
  return result;
}

float CalculateThreshold(common::Span<float const> ordered, common::Span<float const> prefix,
                         bst_idx_t rows, bst_idx_t budget) {
  CHECK_EQ(rows, prefix.size());
  CHECK_EQ(rows + 1, ordered.size());
  return xgn_tree_threshold(ordered.data(), ordered.size(), prefix.data(), prefix.size(), budget);
}

void SumGradients(Context const*, linalg::MatrixView<GradientPair const> gpair,
                  linalg::VectorView<GradientPairPrecise> out) {
  CHECK_EQ(gpair.Shape(1), out.Size());
  auto pairs = Pairs(gpair);
  std::vector<double> sums(2 * out.Size());
  CHECK(xgn_tree_sum(pairs.data(), pairs.size(), sums.data(), sums.size()));
  for (std::size_t i = 0; i < out.Size(); ++i)
    out(i) = GradientPairPrecise{sums[i * 2], sums[i * 2 + 1]};
}
}  // namespace xgboost::tree::cpu_impl
