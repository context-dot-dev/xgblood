"""Recompute every warm statistic and reconcile the Python and native artifacts."""

import argparse
import json
from pathlib import Path
from statistics import median

import numpy as np

from .latency import BLOCKS, RESAMPLES, SEED, summarize


def verify(directory):
    if not __debug__:
        raise RuntimeError("Run without -O")
    py, native = [
        json.loads((directory / f"{k}.json").read_text()) for k in ("python", "native")
    ]
    meta = py["manifest"]
    assert py["platform"] == native["platform"]
    assert py["affinity"] == native["affinity"]
    assert meta["rows"] == native["rows"]
    for name in ("model.json", "rows.npy", "expected.npy"):
        assert meta["files"][name] == native["data_sha256"][name]
    for name, lib in [
        ("xgboost", "libxgboost.so"),
        ("xgblood", "libxgblood_inference.so"),
    ]:
        assert py["libraries"][lib] == native["libraries_sha256"][name]
    for report in (py, native):
        assert report["threads"] == 1 and report["versions"]["xgboost"] == "3.5.0"
        assert (
            report["seed"],
            report["blocks"],
            report["paired_block_bootstrap_resamples"],
        ) == (SEED, BLOCKS, RESAMPLES)
        assert set(report["batches"]) == {"1", "32", "1024"}
        for n, batch in report["batches"].items():
            stats = batch["timings"]
            engines = {"xgboost", "xgblood"}
            if report is native:
                engines.update(("treelite", "tl2cgen"))
            assert set(stats) == engines
            samples = {key: t["samples_ns"] for key, t in stats.items()}
            for series in samples.values():
                assert (
                    min(series) > 0 and len(series) == BLOCKS * batch["calls_per_block"]
                )
            for engine, computed in summarize(
                samples, int(n), batch["calls_per_block"]
            ).items():
                for field, value in computed.items():
                    np.testing.assert_allclose(
                        stats[engine][field], value, rtol=1e-12, atol=0
                    )
    for trials in py["cold"].values():
        assert len(trials) == 7 and all(min(s.values()) > 0 for s in trials)
    return py, native


def print_case(directory):
    py, native = verify(directory)
    print(py["manifest"]["name"], py["cpu"], py["manifest"]["files"]["model.json"])
    print(
        "API       rows engine       p50_us   p95_us   p99_us    rows/s   vs Blood (95% CI)"
    )
    for api, report in [("Python", py), ("Native", native)]:
        for rows, batch in report["batches"].items():
            for name, item in batch["timings"].items():
                times = " ".join(
                    f"{item[k + '_ns'] / 1000:8.2f}" for k in ("p50", "p95", "p99")
                )
                lo, hi = item["speedup_of_xgblood_ci95"]
                print(
                    f"{api:8} {rows:>5} {name:9} {times} {item['rows_per_second']:9.0f} "
                    f"{item['speedup_of_xgblood']:.2f}x [{lo:.2f}, {hi:.2f}]"
                )
    for name, trials in py["cold"].items():
        print(
            name, "cold medians", {k: median(s[k] for s in trials) for k in trials[0]}
        )
    print("Live prepare median ns", median(py["prepare_live_ns"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "directories",
        nargs="+",
        type=Path,
        help="Each contains python.json and native.json",
    )
    for path in parser.parse_args().directories:
        print_case(path)
