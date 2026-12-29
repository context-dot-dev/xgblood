"""Compare a local model against XGBoost before timing warm prediction calls."""

import argparse
from functools import partial
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from zipfile import BadZipFile

import numpy as np

from .inference import load_model


def _load_rows(path):
    if path.suffix.lower() == ".npy":
        rows = np.load(path, allow_pickle=False, mmap_mode="r")
        if not isinstance(rows, np.ndarray):
            raise ValueError("Expected a NumPy .npy array")
    elif path.suffix.lower() == ".npz":
        from scipy.sparse import load_npz

        rows = load_npz(path)
        if rows.format != "csr":
            raise ValueError("Save a SciPy CSR matrix with scipy.sparse.save_npz")
        rows.check_format(full_check=True)
        if not rows.has_canonical_format:
            raise ValueError("CSR indices must be sorted and unique in each row")
    else:
        raise ValueError("Use a NumPy .npy array or a SciPy CSR .npz matrix")
    if rows.ndim != 2 or not all(rows.shape) or rows.dtype.kind not in "buif":
        raise ValueError(
            "Expected a nonempty 2D numeric matrix in training column order"
        )
    if isinstance(rows, np.ndarray):
        return np.ascontiguousarray(rows, dtype=np.float32)
    return rows.astype(np.float32, copy=False)


def _compare(expected, actual, name, start):
    if actual.shape != expected.shape:
        raise ValueError(f"{name} shape mismatch: {expected.shape} vs {actual.shape}")
    valid = np.isfinite(expected) & np.isclose(actual, expected, rtol=1e-6, atol=1e-6)
    if not valid.all():
        index = np.unravel_index(valid.argmin(), valid.shape)
        raise ValueError(
            f"{name} mismatch at row {start + index[0]} (zero-based). "
            f"XGBoost {expected[index]:.9g}, XGBlood {actual[index]:.9g}"
        )
    return float(np.max(np.abs(actual - expected)))


def _time_calls(rows, size, reference, predict):
    calls = (reference, predict)
    times = ([], [])
    rng = np.random.default_rng(317)
    for trial in range(41):
        start = rng.integers(rows.shape[0] - size + 1)
        batch = rows[start : start + size]
        outputs = [None, None]
        for i in (0, 1) if trial % 2 else (1, 0):
            before = perf_counter_ns()
            outputs[i] = calls[i](batch)
            elapsed = perf_counter_ns() - before
            if trial:
                times[i].append(elapsed)
        _compare(*outputs, "Prediction", start)
    return median(times[0]) / 1000, median(times[1]) / 1000


def _run(args):
    import xgboost as xgb

    plan = load_model(
        args.model, threads=args.threads, early_stopping=not args.all_trees
    )
    model = xgb.Booster(
        {"device": "cpu", "nthread": args.threads}, model_file=args.model
    )
    rows = _load_rows(args.data)
    count, cols = rows.shape
    if cols != model.num_features():
        raise ValueError(f"Model expects {model.num_features()} columns, got {cols}")
    total = model.num_boosted_rounds()
    rounds = total
    if not args.all_trees and model.attr("best_iteration") is not None:
        rounds = model.best_iteration + 1
    reference = partial(model.inplace_predict, iteration_range=(0, rounds))
    predict = plan.predict
    if args.missing is not None:
        if not np.isfinite(np.float32(args.missing)):
            raise ValueError("Use a finite missing sentinel. NaN is always missing.")
        reference = partial(reference, missing=args.missing)
        predict = partial(predict, missing=args.missing)

    print(
        f"XGBoost {xgb.__version__} vs XGBlood on CPU  |  threads per engine {args.threads}"
    )
    print(f"{count:,} rows, {cols:,} features (float32)  |  {rounds}/{total} rounds")
    if rounds < total:
        print(
            f"Using best_iteration={rounds - 1}. Pass --all-trees for the full booster."
        )

    worst = 0.0
    for start in range(0, count, 1024):
        batch = rows[start : start + 1024]
        worst = max(
            worst,
            _compare(reference(batch), predict(batch), "Prediction", start),
            _compare(
                reference(batch, predict_type="margin"),
                predict(batch, output_margin=True),
                "Raw margin",
                start,
            ),
        )
    timings = {}
    if args.command == "bench":
        for size in sorted({1, min(count, 32), min(count, 1024)}):
            timings[size] = _time_calls(rows, size, reference, predict)
    match = (
        "exact match"
        if worst == 0
        else f"max absolute error {worst:.3g} (rtol=atol=1e-6)"
    )
    print(f"Verified predictions and raw margins on {count:,} rows, {match}.")
    if timings:
        print("\nWarm median latency, 40 paired calls per batch size")
        print(f"{'Batch':>6}  {'XGBoost':>14}  {'XGBlood':>14}  {'Speedup':>9}")
        for size, (old, new) in timings.items():
            print(f"{size:6d}  {old:11.2f} µs  {new:11.2f} µs  {old / new:8.2f}×")


def main():
    parser = argparse.ArgumentParser(
        prog="xgblood",
        description="Compare local predictions against XGBoost. No files are uploaded.",
    )
    parser.add_argument(
        "command",
        choices=["verify", "bench"],
        help="verify predictions and raw margins, or also benchmark warm calls",
    )
    parser.add_argument("model", type=Path, help="XGBoost JSON or UBJSON file")
    parser.add_argument(
        "--data",
        required=True,
        type=Path,
        help="NumPy .npy or SciPy CSR .npz in training column order",
    )
    parser.add_argument(
        "--threads", type=int, default=1, help="CPU threads per engine (default 1)"
    )
    parser.add_argument(
        "--all-trees", action="store_true", help="ignore saved best_iteration"
    )
    parser.add_argument(
        "--missing", type=float, help="additional missing value besides NaN"
    )
    args = parser.parse_args()
    try:
        _run(args)
    except ImportError as error:
        parser.exit(
            2,
            f"xgblood: Install the comparison dependencies with 'python -m pip install xgboost scipy'. {error}\n",
        )
    except (
        ValueError,
        TypeError,
        OSError,
        OverflowError,
        RuntimeError,
        EOFError,
        BadZipFile,
    ) as error:
        parser.exit(1, f"xgblood: {error}\n")


if __name__ == "__main__":
    main()
