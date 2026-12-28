#pragma once

#include <xgboost/c_api.h>
#include "xgb.h"

XGB_DLL int xgblood_cuda_predict(int ordinal, float const* data, size_t count, uint64_t columns,
                                xgblood_Node const* nodes, size_t node_count,
                                uint32_t const* roots, size_t tree_count, float const* leaves,
                                size_t leaf_count, float const* base, size_t width,
                                float const* initial, size_t init_len, float* out, size_t size,
                                uint32_t const* masks, size_t mask_len, uint32_t mode);
XGB_DLL int xgblood_cuda_leaf(int ordinal, int32_t const* ids, size_t rows, float const* leaves,
                             size_t count, size_t width, size_t stride, size_t step, float* out,
                             size_t size);
XGB_DLL int xgblood_cuda_update(int ordinal, uint64_t (*fn)(void*), void* args, uint64_t* count);
XGB_DLL int xgblood_cuda_margins(void* booster, void* matrix, float const** data, bst_ulong* size);
