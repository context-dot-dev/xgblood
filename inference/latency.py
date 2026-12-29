"""Paired block bootstrap for matched warm prediction calls."""

import numpy as np

BLOCKS = 21
SEED = 893327
RESAMPLES = 4096


def summarize(samples, n, count):
    # Resample whole blocks at the same indices across engines to preserve pairing.
    indices = np.random.default_rng(SEED + n).integers(0, BLOCKS, (RESAMPLES, BLOCKS))
    boot = {}
    stats = {}
    for name, ns in samples.items():
        med, p95, p99 = np.percentile(ns, [50, 95, 99])
        paired = np.array(ns).reshape(BLOCKS, count)[indices]
        boot[name] = np.median(paired, axis=(1, 2))
        stats[name] = {
            "samples_ns": ns,
            "p50_ns": med,
            "p95_ns": p95,
            "p99_ns": p99,
            "p50_ci95_ns": np.percentile(boot[name], [2.5, 97.5]).tolist(),
            "rows_per_second": n * 1e9 / np.mean(ns),
        }
    for name, values in stats.items():
        values["speedup_of_xgblood"] = values["p50_ns"] / stats["xgblood"]["p50_ns"]
        values["speedup_of_xgblood_ci95"] = np.percentile(
            boot[name] / boot["xgblood"], [2.5, 97.5]
        ).tolist()
    return stats
