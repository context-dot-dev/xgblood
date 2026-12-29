"""Alternate two built checkouts on the same held-out slices."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np

from .extra_workloads import generate
from .latency import BLOCKS, SEED
from .replicate import SIZES, machine
from .workloads import digest


def synthetic(data):
    """Wide one-hot regression problem used to develop the packing rule."""
    import xgboost as xgb

    rng = np.random.default_rng(5841)
    n = 20_000
    d = rng.normal(size=(n, 16)).astype("f")
    y = (
        np.sin(d[:, 0]) * 3
        + d[:, 1] ** 2
        + 2 * d[:, 2] * (d[:, 3] > 0)
        + d[:, 4]
        + rng.normal(size=n)
    )
    features = [d]
    for categories in (192, 96, 64, 48, 8):
        ids = rng.integers(categories, size=n)
        features.append(np.eye(categories, dtype="f")[ids])
        y += rng.normal(size=categories)[ids]
    rows = np.ascontiguousarray(np.column_stack(features), dtype="f")
    train = xgb.DMatrix(rows[:15_000], label=y[:15_000], nthread=1)
    params = {
        "nthread": 1,
        "tree_method": "hist",
        "max_depth": 9,
        "eta": 0.09,
        "seed": 5841,
    }
    xgb.train(params, train, 384).save_model(data / "model.json")
    np.save(data / "features.npy", rows[15_000:])
    files = {key: digest(data / key) for key in ("model.json", "features.npy")}
    (data / "metadata.json").write_text(
        json.dumps({"name": "synthetic", "files": files})
    )


def worker(data, upstream):
    import xgboost as xgb

    from xgblood.inference import load_model

    model = data / "model.json"
    rows = np.load(data / "features.npy")
    reference = xgb.Booster(params={"nthread": 1}, model_file=model).inplace_predict(
        rows
    )
    plans = {t: load_model(model, threads=t) for t in (1, 4)}
    for plan in plans.values():
        np.testing.assert_array_equal(plan.predict(rows), reference)
    print(
        json.dumps({"machine": machine(), "packed_bytes": plans[1].packed_bytes}),
        flush=True,
    )
    if upstream:
        plans = {
            t: xgb.Booster(params={"nthread": t}, model_file=model) for t in (1, 4)
        }
    for request in sys.stdin:
        threads, size, seed = json.loads(request)
        starts = np.random.default_rng(seed).integers(
            0, len(rows) - size + 1, SIZES[size]
        )
        predict = plans[threads].inplace_predict if upstream else plans[threads].predict
        elapsed = []
        for i in starts:
            batch = rows[i : i + size]
            start = perf_counter_ns()
            result = predict(batch)
            elapsed.append(perf_counter_ns() - start)
            np.testing.assert_array_equal(result, reference[i : i + size])
        print(json.dumps(elapsed), flush=True)


def compare(baseline, data, repeat):
    report = {
        "repeat": repeat,
        "manifest": json.loads((data / "metadata.json").read_text()),
    }
    results = report["samples_ns"] = {}
    jobs = {}
    try:
        for label, folder in (
            ("baseline", baseline),
            ("candidate", Path.cwd()),
            ("xgboost", Path.cwd()),
        ):
            cmd = [
                sys.executable,
                "-m",
                "inference.compare_revisions",
                "--worker",
                str(data),
            ]
            if label == "xgboost":
                cmd.append("--upstream")
            jobs[label] = subprocess.Popen(
                cmd,
                cwd=folder,
                text=True,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                env=dict(
                    os.environ,
                    PYTHONPATH=os.pathsep.join([str(folder), str(Path.cwd())]),
                ),
            )
            report[label] = json.loads(jobs[label].stdout.readline())
        for t in (1, 4):
            for size in SIZES:
                times = results[f"{t}/{size}"] = {label: [] for label in jobs}
                for block in range(BLOCKS + 1):
                    order = list(jobs)
                    offset = (block + repeat) % 3
                    order = order[offset:] + order[:offset]
                    if block % 2:
                        order.reverse()
                    for label in order:
                        job = jobs[label]
                        print(
                            json.dumps([t, size, SEED + repeat * 100 + block + size]),
                            file=job.stdin,
                            flush=True,
                        )
                        ns = json.loads(job.stdout.readline())
                        if block:
                            times[label].extend(ns)
                old, new, ref = (median(times[label]) / 1000 for label in jobs)
                print(
                    t,
                    size,
                    f"{old:.2f} → {new:.2f} µs ({old / new:.2f}x vs baseline, {ref / new:.2f}x vs XGBoost)",
                )
    finally:
        for job in jobs.values():
            job.stdin.close()
            job.wait()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--repeat", type=int, default=0, choices=range(3))
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--upstream", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument(
        "--case", choices=("hotel", "births", "movielens", "synthetic"), default="hotel"
    )
    args = parser.parse_args()
    if args.worker:
        worker(args.worker, args.upstream)
        return
    if not args.baseline:
        parser.error("Specify a built baseline checkout with --baseline")
    root = Path.cwd()
    if not (args.baseline / "xgblood/inference/_arrays.so").is_file():
        parser.error("Run make inference in the baseline checkout first")
    if root.resolve() == args.baseline.resolve():
        parser.error("Select a separate baseline checkout")
    with tempfile.TemporaryDirectory() as tmp:
        data = Path(tmp)
        if args.case == "synthetic":
            synthetic(data)
        elif args.case == "hotel":
            sys.path.insert(0, str(root / "evidence/unseen"))
            import blind

            try:
                os.chdir(root / "evidence/unseen")
                blind.build("hotel", data)
            finally:
                os.chdir(root)
        else:
            generate(args.case, data)
        report = compare(args.baseline.resolve(), data, args.repeat)
    output = root / f"build/{args.case}-{args.repeat}.json"
    output.write_text(json.dumps(report, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
