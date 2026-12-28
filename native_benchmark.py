"""Matched xgboost.train and predict benchmarks against the native Blood C ABI.

Run with .venv/bin/python native_benchmark.py after make native. A fresh DMatrix
is constructed outside the first-use prediction timer. Reused DMatrix timings
allow the backend's normal prediction cache. Training includes DMatrix creation.
Pass --sycl after make -f sycl/Makefile verify-sycl for four-thread CPU comparison.
"""

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from functools import partial
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import upstream

BASELINE = "before-linux.json" if sys.platform == "linux" else "before.json"


HOLDOUT = {
    "wide_binary": (20000, 96, 7, 128, "binary:logistic"),
    "tall_regression": (150000, 12, 5, 64, "reg:squarederror"),
    "missing_multiclass": (40000, 40, 4, 128, "multi:softprob"),
}


def holdout_datasets():
    import numpy as np

    rng = np.random.default_rng(63912827)
    for name, (n, columns, depth, bins, obj) in HOLDOUT.items():
        x = (
            rng.integers(-4096, 4096, (n + n // 4, columns), dtype=np.int32).astype(
                np.float32
            )
            / 1024
        )
        y = x[:, 0] * x[:, 1] - x[:, 2] + x[:, 3]
        params = {
            "objective": obj,
            "max_depth": depth,
            "max_bin": bins,
            "base_score": 0.5,
        }
        if obj == "multi:softprob":
            params["num_class"] = 3
            y = np.digitize(y, [-0.75, 0.75]).astype(np.float32)
            x[rng.integers(0, 100, x.shape, dtype=np.int32) < 35] = np.nan
        elif obj == "binary:logistic":
            y = (y > 0).astype(np.float32)
        yield name, x[:n], y[:n], None, x[n:], y[n:], 24, params


def worker(path, engine, sycl, holdout):
    import numpy as np
    import xgboost as xgb

    from fixtures import datasets
    from reference import digest, fit

    native = engine != "upstream"
    threads = int(os.environ["OMP_NUM_THREADS"])
    device = {"device": "sycl:cpu:0"} if native and sycl else {}
    binary = Path(xgb.core._LIB._name).resolve()
    assert bool(xgb.build_info().get("BLOOD")) == native
    if native:
        assert bool(xgb.build_info().get("USE_SYCL")) == sycl
        assert binary.parent == path / engine / "xgboost" / "lib"
        assert "xgblood.bridge" not in sys.modules
    before = json.loads((upstream.ROOT / "evidence" / BASELINE).read_text())
    assert xgb.__version__ == before["xgboost"]

    def send(data):
        print(json.dumps(data, allow_nan=False), flush=True)

    send(
        {
            "version": xgb.__version__,
            "numpy": np.__version__,
            "library_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
        }
    )
    for name, x, y, w, z, t, rounds, params in (
        holdout_datasets() if holdout else datasets()
    ):
        send(name)
        command = sys.stdin.readline().strip()
        if command == "skip":
            continue
        assert command == name
        input_hash = digest(x, y, w, z, t)
        if not holdout:
            assert input_hash == before["cases"][name]["input_sha256"]

        train = partial(fit, x, y, w, rounds, params | device, nthread=threads)

        fitted = train()
        assert fitted.num_boosted_rounds() == rounds
        checkpoint = path / (name + ".ubj")
        truth = path / (name + ".npz")
        if not native:
            fitted.save_model(checkpoint)
        fixed = xgb.Booster(
            params={"nthread": threads, **device}, model_file=checkpoint
        )
        test = xgb.DMatrix(z, nthread=threads)
        if device:
            for model in (fixed, fitted):
                config = json.loads(model.save_config())["learner"]["generic_param"]
                assert config["device"] == device["device"]
        errors = {}
        for source, model in [("fit", fitted), ("fixed", fixed)]:
            out = {
                "prediction": model.inplace_predict(z),
                "matrix": model.predict(test),
                "margin": model.predict(test, output_margin=True),
                "leaf": model.predict(test, pred_leaf=True),
            }
            if not native and source == "fit":
                if not holdout:
                    assert (
                        digest(out["prediction"])
                        == before["cases"][name]["output_sha256"]
                    )
                np.savez(truth, **out)
            with np.load(truth) as expected:
                for key, value in out.items():
                    ref = expected[key]
                    assert ref.shape == value.shape and np.isfinite(value).all()
                    if key == "leaf":
                        np.testing.assert_array_equal(value, ref)
                    else:
                        np.testing.assert_allclose(value, ref, atol=1e-5, rtol=1e-5)
                    errors[source + "_" + key] = float(np.max(np.abs(value - ref)))
        send(
            {
                "input_sha256": input_hash,
                "model_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                "train_shape": x.shape,
                "prediction_shape": z.shape,
                "rounds": rounds,
                "params": params,
                "max_errors": errors,
            }
        )
        queries = {"one": z[:1], "batch": z}
        warm = {k: xgb.DMatrix(q, nthread=threads) for k, q in queries.items()}
        for key, matrix in warm.items():
            np.testing.assert_allclose(
                fixed.predict(matrix),
                fixed.inplace_predict(queries[key]),
                rtol=1e-5,
                atol=1e-5,
            )
        for request in sys.stdin:
            if request.strip() == "next":
                break
            elapsed = {}
            start = perf_counter_ns()
            train()
            elapsed["fit"] = perf_counter_ns() - start
            for label, query in queries.items():
                inner = 40 if label == "one" else 3
                # Keep each new handle alive throughout the timed first pass.
                fresh = [xgb.DMatrix(query, nthread=threads) for _ in range(inner)]
                start = perf_counter_ns()
                for matrix in fresh:
                    fixed.predict(matrix)
                elapsed[label + "_fresh"] = (perf_counter_ns() - start) / inner
                start = perf_counter_ns()
                for _ in range(inner):
                    fixed.predict(warm[label])
                elapsed[label + "_warm"] = (perf_counter_ns() - start) / inner
                start = perf_counter_ns()
                for _ in range(inner):
                    fixed.inplace_predict(query)
                elapsed[label + "_inplace"] = (perf_counter_ns() - start) / inner
            send(elapsed)


def benchmark(
    path, repeats, large, sycl=False, threads=1, previous=None, holdout=False
):
    if sycl:
        threads = 4
    upstream.prepare()
    root = upstream.ROOT
    source = upstream.REPO / "python-package/xgboost"
    binary = "libxgboost." + ("dylib" if sys.platform == "darwin" else "so")
    libraries = {"blood": root / ("build/sycl" if sycl else "build/native") / binary}
    if previous is not None:
        libraries["previous"] = previous
    for engine, library in libraries.items():
        package = path / engine / "xgboost"
        shutil.copytree(
            source, package, ignore=shutil.ignore_patterns("lib", "__pycache__")
        )
        for src in source.rglob("*.py"):
            assert (package / src.relative_to(source)).read_bytes() == src.read_bytes()
        (package / "lib").mkdir()
        shutil.copyfile(library, package / "lib" / binary)
    workers = {}
    results = {}
    engines = {}

    def call(engine, command=None, reply=True):
        proc = workers[engine]
        if command:
            print(command, file=proc.stdin, flush=True)
        if reply:
            line = proc.stdout.readline()
            if not line:
                raise RuntimeError(f"{engine} worker exited at {command}")
            return json.loads(line)

    try:
        for engine in ("upstream", *libraries):
            env = dict(
                os.environ,
                OMP_NUM_THREADS=str(threads),
                OPENBLAS_NUM_THREADS="1",
                MKL_NUM_THREADS="1",
                PYTHONPATH=str(path / engine) if engine in libraries else "",
            )
            workers[engine] = subprocess.Popen(
                [
                    sys.executable,
                    __file__,
                    "--worker",
                    engine,
                    str(path),
                    *(["--sycl"] if sycl else []),
                    *(["--holdout"] if holdout else []),
                ],
                env=env,
                text=True,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
            )
        for engine in workers:
            engines[engine] = call(engine)
        validate_engines(engines)
        cases = (
            HOLDOUT
            if holdout
            else json.loads((root / "evidence" / BASELINE).read_text())["cases"]
        )
        for _ in cases:
            name = call("upstream")
            assert name in cases
            for engine in libraries:
                other = call(engine)
                assert other == name
            if name == "large_continuous" and not large:
                for engine in workers:
                    call(engine, "skip", False)
                continue
            baseline = call("upstream", name)
            candidate = call("blood", name)
            errors = candidate.pop("max_errors")
            baseline.pop("max_errors")
            assert candidate == baseline
            if previous is not None:
                older = call("previous", name)
                prior_errors = older.pop("max_errors")
                assert older == baseline
            samples = {}
            for i in range(repeats):
                order = list(workers)
                offset = i % len(order)
                order = order[offset:] + order[:offset]
                if previous is not None and (i // len(order)) % 2:
                    order.reverse()
                for engine in order:
                    for key, ns in call(engine, "sample").items():
                        samples.setdefault(key, {}).setdefault(engine, []).append(ns)
            for engine in workers:
                call(engine, "next", False)
            summary = {}
            for key, raw in samples.items():
                times = {k: median(v) for k, v in raw.items()}
                summary[key] = {
                    "samples_ns": raw,
                    "median_ns": times,
                    "speedup": times["upstream"] / times["blood"],
                }
                if previous is not None:
                    summary[key]["speedup_over_previous"] = (
                        times["previous"] / times["blood"]
                    )
            results[name] = {**candidate, "max_errors": errors, "timings": summary}
            if previous is not None:
                results[name]["previous_max_errors"] = prior_errors
            print(
                name,
                {k: round(v["speedup"], 3) for k, v in summary.items()},
                flush=True,
            )
        for proc in workers.values():
            status = proc.wait(timeout=15)
            assert status == 0
    finally:
        for proc in workers.values():
            if proc.poll() is None:
                proc.terminate()
            proc.wait()
    return {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "threads": threads,
        **({"blood_device": "sycl:cpu:0"} if sycl else {}),
        "upstream_commit": upstream.REV,
        "engines": engines,
        "repeats": repeats,
        "excluded": [] if large else ["large_continuous"],
        "method": {
            "fit": "DMatrix construction and hist training",
            "prediction": "same upstream UBJ model",
            "fresh": "first prediction on newly prepared DMatrix, excluding setup",
            "warm": "reused DMatrix, backend prediction cache permitted",
            "inplace": "inplace_predict on contiguous float32 input",
            "inner": {"one": 40, "batch": 3, "fit": 1},
        },
        "cases": results,
    }


def validate_engines(engines):
    if len({v["library_sha256"] for v in engines.values()}) != len(engines):
        raise ValueError(
            "Two benchmark roles loaded the same binary. Rebuild before timing."
        )


def summarize(paths):
    runs = [json.loads(path.read_text()) for path in paths]
    reference = runs[0]
    engines = reference["engines"]
    validate_engines(engines)
    if set(engines) != {"upstream", "previous", "blood"}:
        raise ValueError("Expected a three-engine comparison")
    for run in runs:
        assert run["upstream_commit"] == upstream.REV
        assert not run["excluded"]
        for field in ["engines", "method", "threads", "repeats"]:
            assert run[field] == reference[field], field
        assert run["cases"].keys() == reference["cases"].keys()
    by_metric = {}
    for name, case in reference["cases"].items():
        cases = [run["cases"][name] for run in runs]
        for item in cases:
            for key in ["input_sha256", "model_sha256", "rounds", "params"]:
                assert item[key] == case[key], (name, key)
            assert item["timings"].keys() == case["timings"].keys()
        for metric in case["timings"]:
            samples = [item["timings"][metric]["samples_ns"] for item in cases]
            assert all(s.keys() == engines.keys() for s in samples)
            for sample in samples:
                for times in sample.values():
                    assert len(times) == reference["repeats"] and min(times) > 0
            ratios = {
                base: [median(s[base]) / median(s["blood"]) for s in samples]
                for base in ["upstream", "previous"]
            }
            by_metric.setdefault(metric, {})[name] = {
                "median_ms": {
                    k: median(median(s[k]) for s in samples) / 1e6 for k in engines
                },
                "speedup": {k: median(v) for k, v in ratios.items()},
                "run_range": {k: [min(v), max(v)] for k, v in ratios.items()},
            }
    summary = {}
    for metric, cases in by_metric.items():
        summary[metric] = {}
        for base in ["upstream", "previous"]:
            ratios = {k: v["speedup"][base] for k, v in cases.items()}
            summary[metric][base] = {
                "median": median(ratios.values()),
                "wins": sum(r > 1 for r in ratios.values()),
                "slowest": min(ratios, key=ratios.get),
                "fastest": max(ratios, key=ratios.get),
            }
    return {"reports": [p.name for p in paths], "summary": summary, "cases": by_metric}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sycl", action="store_true")
    parser.add_argument(
        "--threads", type=int, default=1, help="CPU threads for both engines"
    )
    parser.add_argument(
        "--previous",
        type=Path,
        help="also time an earlier Blood library with the same frontend",
    )
    parser.add_argument(
        "--holdout", action="store_true", help="use the three post-tuning datasets"
    )
    parser.add_argument("--output", type=Path, help="write a new benchmark report here")
    parser.add_argument("--worker", nargs=2, help=argparse.SUPPRESS)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--large",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="fit 100k rows for 50 rounds",
    )
    parser.add_argument(
        "--summarize", type=Path, nargs="+", help="aggregate paired reports"
    )
    args = parser.parse_args()
    if args.summarize:
        print(json.dumps(summarize(args.summarize), indent=2, allow_nan=False))
        sys.exit(0)
    if args.threads < 1 or (args.sycl and args.threads != 1):
        parser.error("Use a positive thread count with the CPU build only")
    if args.holdout and not args.large:
        parser.error("--no-large only applies to the original workloads")
    if args.worker:
        worker(Path(args.worker[1]), args.worker[0], args.sycl, args.holdout)
    else:
        assert args.repeats > 0
        with tempfile.TemporaryDirectory(dir=upstream.ROOT / "build") as work:
            result = benchmark(
                Path(work),
                args.repeats,
                args.large,
                args.sycl,
                args.threads,
                args.previous,
                args.holdout,
            )
        target = (
            upstream.ROOT
            / "evidence"
            / (
                "native-benchmark-linux.json"
                if sys.platform == "linux"
                else "native-benchmark.json"
            )
        )
        if args.sycl:
            target = target.with_name("sycl-benchmark-linux.json")
        elif args.threads > 1:
            target = target.with_stem(target.stem + f"-threads{args.threads}")
        if args.holdout:
            target = target.with_stem(target.stem + "-holdout")
        if args.previous:
            target = target.with_stem(target.stem + "-comparison")
        target = args.output or target
        target.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
