"""Reproduce the 1,000 deterministic differential fits. Case 41 previously changed a split."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import xgboost as xgb

import xgblood as blood
from benchmark import compare_trees, equal
from reference import fit


def run(seed):
    rng = np.random.default_rng(98761 + seed)
    n = int(rng.choice([7, 50, 127, 128, 400, 1000, 5000, 10000]))
    cols = int(rng.integers(1, 17))
    x = rng.normal(size=(n, cols)).astype("f")
    if seed % 3 == 0:
        x = x.round(1)
    x[rng.uniform(size=x.shape) < rng.choice([0, 0.02, 0.5, 0.9])] = np.nan
    w = None if seed % 2 else rng.uniform(0.2, 4, n).astype("f")
    y = rng.normal(size=n).astype("f")
    test = rng.normal(size=(100, cols)).astype("f")
    p = dict(
        objective=["reg:squarederror", "binary:logistic", "multi:softprob"][seed % 3],
        max_bin=int(rng.choice([4, 16, 32, 256])),
        max_depth=int(rng.integers(1, 7)),
        reg_alpha=0.1 if seed % 5 == 0 else 0.0,
        min_child_weight=1.0,
        learning_rate=0.25,
    )
    if seed % 3 == 1:
        y = (y > 0).astype("f")
    if seed % 3 == 2:
        y = rng.integers(0, 3, n).astype("f")
        p.update(num_class=3)
    oracle = fit(x, y, w, 10, p)
    probe = Path(f"build/probe-{os.getpid()}.json")
    oracle.save_model(probe)
    actual = blood.train(x, y, weight=w, num_boost_round=10, **p)
    info = compare_trees(blood.load_model(probe), actual)
    data = xgb.DMatrix(test, nthread=1)
    info["prediction"] = equal(actual.predict(test), oracle.inplace_predict(test))
    info["margin"] = equal(
        actual.predict(test, output_margin=True), oracle.predict(data, output_margin=True)
    )
    equal(actual.predict(test, pred_leaf=True), oracle.predict(data, pred_leaf=True), True)
    return info


def check(seed):
    try:
        return run(seed)
    except (AssertionError, RuntimeError, ValueError) as exc:
        return f"{type(exc).__name__}: {exc}"[:300]


def summarize(start, count, workers):
    seeds = range(start, start + count)
    if workers == 1:
        results = list(map(check, seeds))
    else:
        import multiprocessing

        with multiprocessing.get_context("spawn").Pool(workers) as pool:
            results = pool.map(check, seeds, chunksize=8)
    failed = {98761 + i: v for i, v in zip(seeds, results, strict=True) if isinstance(v, str)}
    stats = [v for v in results if isinstance(v, dict)]
    return {
        "xgboost": xgb.__version__,
        "seeds": [98761 + start, 98760 + start + count],
        "passed": len(stats),
        "failures": failed,
        "nodes": sum(r["nodes"] for r in stats),
        "splits": sum(r["splits"] for r in stats),
        "max_errors": {
            k: max((r[k] for r in stats), default=None) for k in ["prediction", "margin", "max_leaf_error"]
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", type=int, default=0, help="Offset from seed 98761")
    parser.add_argument("--count", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.count < 1 or args.workers < 1 or args.start < 0:
        parser.error("Use a nonnegative offset and positive count and worker count")
    summary = summarize(args.start, args.count, args.workers)
    Path("evidence/random.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)
    if summary["failures"]:
        raise SystemExit(1)
