"""Matched one-thread Python scoring and independent cold starts on one saved model."""

import argparse
import hashlib
import json
import os
import platform
import resource
import subprocess
import sys
from pathlib import Path
from time import perf_counter_ns as now


def peak_bytes():
    if sys.platform == "linux":
        # Linux ru_maxrss can retain a fork parent's high water mark after exec.
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) * 1024
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
        1 if sys.platform == "darwin" else 1024
    )


def cold(data, engine, started):
    # Keep the other runtime out of this interpreter until after measurement.
    import numpy as np

    row = np.load(data / "rows.npy")[:1].copy()
    path = data / "model.json"
    before = now()
    if engine == "xgblood":
        import xgblood.inference as xi

        imported = now()
        predict = xi.load_model(path, threads=1).predict
    else:
        import xgboost as xgb

        imported = now()
        predict = xgb.Booster(params={"nthread": 1}, model_file=path).inplace_predict
    loaded = now()
    value = predict(row)
    after = now()
    peak = peak_bytes()
    np.testing.assert_allclose(
        value, np.load(data / "expected.npy")[:1], rtol=1e-6, atol=1e-6
    )
    return {
        "startup_to_result_ns": after - started,
        "engine_import_ns": imported - before,
        "load_ns": loaded - imported,
        "first_call_ns": after - loaded,
        "peak_bytes": peak,
    }


def bench(data):
    import numpy as np

    from .latency import BLOCKS, RESAMPLES, SEED, summarize

    if not __debug__:
        raise RuntimeError("Run without -O")
    meta = json.loads((data / "manifest.json").read_text())
    for file, sha in meta["files"].items():
        assert hashlib.sha256((data / file).read_bytes()).hexdigest() == sha
    engines = ("xgboost", "xgblood")
    starts = {name: [] for name in engines}
    rng = np.random.default_rng(SEED)
    for _ in range(7):
        for engine in rng.permutation(engines):
            args = [
                sys.executable,
                "-m",
                "inference.serving",
                str(data),
                "--cold",
                engine,
            ]
            result = subprocess.check_output([*args, str(now())], text=True)
            starts[engine].append(json.loads(result))

    import xgboost as xgb

    import xgblood.inference as xi

    assert xgb.__version__ == "3.5.0" and not xgb.build_info().get("BLOOD")
    rows, truth, margins = [
        np.load(data / f) for f in ("rows.npy", "expected.npy", "margins.npy")
    ]
    path = data / "model.json"
    booster = xgb.Booster(params={"nthread": 1}, model_file=path)
    assert booster.num_boosted_rounds() == meta["trees"] and len(rows) == meta["rows"]
    plan = xi.load_model(path, threads=1)
    assert plan.packed_bytes and rows.dtype == np.float32 and rows.flags.c_contiguous
    assert np.isfinite(truth).all() and np.isfinite(margins).all()
    errors = {}
    for key, value, expected in [
        ("prediction", plan.predict(rows), truth),
        ("margin", plan.predict(rows, output_margin=True), margins),
        ("upstream", booster.inplace_predict(rows), truth),
        ("live", xi.prepare(booster).predict(rows), truth),
    ]:
        assert value.shape == expected.shape and np.isfinite(value).all()
        np.testing.assert_allclose(value, expected, atol=1e-6, rtol=1e-6)
        errors[key] = float(np.max(np.abs(value - expected)))

    export = []
    for _ in range(7):
        start = now()
        prepared = xi.prepare(booster)
        export.append(now() - start)
        del prepared

    calls = {"xgboost": booster.inplace_predict, "xgblood": plan.predict}
    batches = {}
    for n, count in [(1, 101), (32, 43), (1024, 25)]:
        samples = {name: [] for name in calls}
        for block in range(BLOCKS + 1):
            offsets = rng.integers(0, len(rows) - n + 1, size=count)
            arrays = [rows[i : i + n] for i in offsets]
            expected = np.stack([truth[i : i + n] for i in offsets])
            for engine in rng.permutation(engines):
                predict = calls[engine]
                elapsed = []
                outputs = []
                for array in arrays:
                    start = now()
                    value = predict(array)
                    elapsed.append(now() - start)
                    outputs.append(value)
                assert min(elapsed) > 0
                np.testing.assert_allclose(
                    np.stack(outputs), expected, rtol=1e-6, atol=1e-6
                )
                if block:
                    samples[engine].extend(elapsed)
        batches[str(n)] = {
            "calls_per_block": count,
            "timings": summarize(samples, n, count),
        }
    np.testing.assert_array_equal(rows, np.load(data / "rows.npy"))
    cpu = platform.processor()
    if sys.platform == "linux":
        cpu = next(
            (
                line.split(":", 1)[1].strip()
                for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")
            ),
            cpu,
        )
    libs = [xgb.core._LIB._name, xi._lib._name, xi.xb._lib._name, xi._arrays.__file__]
    return {
        "manifest": meta,
        "platform": platform.platform(),
        "cpu": cpu,
        "threads": 1,
        "affinity": sorted(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else None,
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "xgboost": xgb.__version__,
        },
        "libraries": {
            Path(p).name: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in libs
        },
        "seed": SEED,
        "blocks": BLOCKS,
        "paired_block_bootstrap_resamples": RESAMPLES,
        "max_abs_error": errors,
        "cold": starts,
        "prepare_live_ns": export,
        "packed_bytes": plan.packed_bytes,
        "batches": batches,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--cold", nargs=2)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.cold:
        print(json.dumps(cold(args.data, args.cold[0], int(args.cold[1]))))
    elif args.output:
        args.output.write_text(json.dumps(bench(args.data), allow_nan=False) + "\n")
    else:
        parser.error("Specify --output")
