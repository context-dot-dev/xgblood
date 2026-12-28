#pragma once

#include "src/common/hist_util.h"
#include "src/data/gradient_index.h"

extern "C" int xgblood_batch_data(void*, uint64_t, uint64_t, float const**);

namespace xgboost::blood {
std::shared_ptr<SparsePage> Rows(DMatrix const& matrix);
common::HistogramCuts Cuts(DMatrix const& matrix, bst_bin_t bins, common::Span<float const> hess,
                           bool quantile);
}  // namespace xgboost::blood
