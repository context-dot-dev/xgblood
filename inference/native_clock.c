// Measure only native calls. Setup, conversion and output validation live outside the clock.
#define _GNU_SOURCE
#include <stdint.h>
#include <string.h>
#include <time.h>
#include "inference.h"

typedef int (*Dense)(void *, const char *, const char *, void *, const uint64_t **,
                     uint64_t *, const float **);
typedef int (*Gtil)(void *, const void *, const char *, uint64_t, void *, void *);
typedef int (*Batch)(void *, void *, int, int, void *);

static uint64_t now_ns(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC_RAW, &ts)) return 0;
    return (uint64_t)ts.tv_sec * UINT64_C(1000000000) + ts.tv_nsec;
}

uint64_t dense(Dense predict, void *booster, const char *data, const char *config,
               size_t rows, float *out) {
    const uint64_t *shape = NULL;
    const float *result = NULL;
    uint64_t ndim = 0;
    uint64_t start = now_ns();
    int rc = predict(booster, data, config, NULL, &shape, &ndim, &result);
    uint64_t stop = now_ns();
    if (rc || !shape || !result || ndim != 1 || shape[0] != rows) return 0;
    memcpy(out, result, rows * sizeof(float));
    return start && stop > start ? stop - start : 0;
}

uint64_t gtil(Gtil predict, void *model, void *config, const float *data,
              size_t rows, float *out) {
    uint64_t start = now_ns();
    int rc = predict(model, data, "float32", rows, out, config);
    uint64_t stop = now_ns();
    return !rc && start && stop > start ? stop - start : 0;
}

uint64_t compiled(Batch predict, void *predictor, void *matrix, float *out) {
    uint64_t start = now_ns();
    int rc = predict(predictor, matrix, 0, 0, out);
    uint64_t stop = now_ns();
    return !rc && start && stop > start ? stop - start : 0;
}

uint64_t packed(__typeof__(&xgb_score) predict, const xgblood_Slot *slots, size_t count,
                const float *base, size_t cols, size_t threads, uint32_t objective,
                const float *data, size_t rows, float *out) {
    uint64_t start = now_ns();
    int rc = predict(slots, count, base, 1, cols, threads, objective,
                     data, rows * cols, out, rows, false);
    uint64_t stop = now_ns();
    return rc == 1 && start && stop > start ? stop - start : 0;
}
