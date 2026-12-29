"""Time the same serialized upstream trees on rotating held-out dense inputs."""

import argparse
import hashlib
import json
import platform
import random
import sys
import tempfile
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import xgboost as xgb

from xgblood import _model as xgblood
from xgblood.inference import prepare

ROOT = Path(__file__).resolve().parents[1]
SEED = 473901
# (features, depth, rounds, objective)
MODELS = {
    "binary": (24, 5, 64, "binary:logistic"),
    "deep": (32, 10, 48, "reg:squarederror"),
    "missing": (48, 6, 64, "reg:squarederror"),
    "multiclass": (16, 5, 32, "multi:softprob"),
}
# Rows -> (individual calls per engine, distinct input arrays).
SAMPLES = {1: (257, 257), 32: (129, 129), 4096: (61, 13), 65536: (41, 3)}
TOLERANCE = 1e-6


def digest(*arrays):
    h = hashlib.sha256()
    for arr in arrays:
        h.update(memoryview(arr).cast("B"))
    return h.hexdigest()


def library_hashes():
    suffix = "dylib" if sys.platform == "darwin" else "so"
    paths = {
        "upstream": Path(xgb.core._LIB._name),
        "direct": Path(xgblood._lib._name),
        "buffers": ROOT / "xgblood/inference/_arrays.so",
        "prepared": ROOT / "build" / f"libxgblood_inference.{suffix}",
    }
    return {
        name: hashlib.sha256(path.read_bytes()).hexdigest()
        for name, path in paths.items()
    }


def inputs(rng, name, rows, columns):
    x = rng.standard_normal((rows, columns), dtype=np.float32)
    if name == "missing":
        x[rng.random(x.shape, dtype=np.float32) < 0.25] = np.nan
    return x


def train(name, seed, path):
    columns, depth, rounds, objective = MODELS[name]
    rng = np.random.default_rng(seed)
    x = inputs(rng, name, 24576, columns)
    v = np.nan_to_num(x)
    y = v[:, 0] * v[:, 1] + np.sin(v[:, 2]) - v[:, 3] + v[:, 4:12].mean(axis=1)
    y += rng.standard_normal(len(x), dtype=np.float32) * 0.25
    params = {
        "objective": objective,
        "max_depth": depth,
        "tree_method": "hist",
        "nthread": 1,
        "seed": seed,
        "learning_rate": 0.15,
    }
    if name == "binary":
        y = (y > 0).astype(np.float32)
    elif name == "multiclass":
        params["num_class"] = 3
        y = np.digitize(y, [-0.65, 0.65]).astype(np.float32)
    elif name == "missing":
        y += 2 * np.isnan(x[:, 0])
    booster = xgb.train(params, xgb.DMatrix(x, label=y, nthread=1), rounds)
    booster.save_model(path)
    return {
        "params": params,
        "rounds": rounds,
        "shape": list(x.shape),
        "train_sha256": digest(x, y),
        "model_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def compare(actual, expected):
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        raise ValueError(
            f"Expected {expected.shape} {expected.dtype}, got {actual.shape} {actual.dtype}"
        )
    np.testing.assert_allclose(
        actual, expected, atol=TOLERANCE, rtol=TOLERANCE, equal_nan=False
    )
    return float(np.max(np.abs(actual - expected)))


def measure(upstream, direct, prepared, ring, repeats, seed):
    predict = {
        "upstream": upstream.inplace_predict,
        "direct": direct.predict,
        "prepared": prepared.predict,
        "preallocated": prepared.predict,
    }
    samples = {name: [] for name in predict}
    before = digest(*ring)
    errors = {}
    oracle = []
    for x in ring:
        for margin in (True, False):
            mode = "margin" if margin else "value"
            expected = upstream.inplace_predict(x, predict_type=mode)
            if not np.isfinite(expected).all():
                raise ValueError("Upstream returned a non-finite prediction")
            for name in ("direct", "prepared", "preallocated"):
                out = np.full_like(expected, np.nan) if name == "preallocated" else None
                options = {} if out is None else {"out": out}
                result = predict[name](x, output_margin=margin, **options)
                if out is not None and result is not out:
                    raise ValueError(
                        "Expected predict to return the supplied output array"
                    )
                error = compare(result, expected)
                key = f"{name}_{mode}"
                errors[key] = max(errors.get(key, 0.0), error)
            if not margin:
                oracle.append(expected)

    order = list(predict)
    rng = random.Random(seed)
    out = np.empty_like(oracle[0])
    for i in range(repeats):
        slot = i % len(ring)
        x = ring[slot]
        rng.shuffle(order)
        for name in order:
            fn = predict[name]
            if name == "preallocated":
                out.fill(np.nan)
                start = perf_counter_ns()
                value = fn(x, out=out)
                elapsed = perf_counter_ns() - start
            else:
                start = perf_counter_ns()
                value = fn(x)
                elapsed = perf_counter_ns() - start
            samples[name].append(elapsed)
            error = compare(value, oracle[slot])
            if name != "upstream":
                key = f"{name}_value"
                errors[key] = max(errors[key], error)
            del value
    if digest(*ring) != before:
        raise ValueError("An engine mutated the shared prediction inputs")
    times = {}
    for name, series in samples.items():
        median, p95 = np.percentile(series, [50, 95])
        times[name] = {
            "p50_ns": float(median),
            "p95_ns": float(p95),
            "samples_ns": series,
        }
    for timing in times.values():
        timing["speedup_vs_upstream"] = times["upstream"]["p50_ns"] / timing["p50_ns"]
    return {
        "input_sha256": before,
        "oracle_sha256": digest(*oracle),
        "ring_size": len(ring),
        "max_abs_error": errors,
        "timings": times,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, choices=(1, 4), default=1)
    args = parser.parse_args()
    if xgb.__version__ != "3.5.0" or xgb.build_info().get("BLOOD"):
        raise RuntimeError("Install the upstream XGBoost 3.5.0 wheel for the reference")
    threads = args.threads
    report = {
        "seed": SEED,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "xgboost": xgb.__version__,
        "atol": TOLERANCE,
        "rtol": TOLERANCE,
        "libraries_sha256": library_hashes(),
        "threads": {
            "upstream": threads,
            "direct": 1,
            "prepared": threads,
            "preallocated": threads,
        },
        "method": "Warm prediction calls on rotating float32 arrays. Random engine order per call group. "
        "Allocation included except preallocated. Input generation, output checks, model loading "
        "and preparation excluded from prediction latency. The direct engine is always serial.",
        "cases": {},
    }
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "model.json"
        for i, name in enumerate(MODELS):
            seed = SEED + i * 100
            case = train(name, seed, path)
            upstream = xgb.Booster(params={"nthread": threads}, model_file=path)
            start = perf_counter_ns()
            direct = xgblood.load_model(path)
            case["load_ns"] = perf_counter_ns() - start
            start = perf_counter_ns()
            prepared = prepare(direct, threads=threads)
            case["prepare_ns"] = perf_counter_ns() - start
            case["packed_bytes"] = prepared.packed_bytes
            case["nodes"] = len(direct.nodes)
            case["trees"] = len(direct.roots)
            case["batches"] = {}
            for rows, (repeats, count) in SAMPLES.items():
                rng = np.random.default_rng(seed + rows)
                ring = [
                    inputs(rng, name, rows, direct.n_features) for _ in range(count)
                ]
                result = measure(upstream, direct, prepared, ring, repeats, seed + rows)
                case["batches"][str(rows)] = result
                speed = result["timings"]["prepared"]["speedup_vs_upstream"]
                print(f"{name} {rows} rows {speed:.3f}x", flush=True)
                del ring
            report["cases"][name] = case
            del upstream, direct, prepared
    if library_hashes() != report["libraries_sha256"]:
        raise RuntimeError("Shared libraries changed during measurement")
    suffix = "" if threads == 1 else f"-threads{threads}"
    output = ROOT / "evidence" / f"inference-benchmark{suffix}.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(output)


if __name__ == "__main__":
    main()
