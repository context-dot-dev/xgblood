"""Regenerate the held-out models and compare matched warm CPU calls."""

import argparse
import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import scipy.sparse as sp
import xgboost as xgb

from xgblood import inference
from . import extra_workloads, workloads
from .latency import BLOCKS, SEED, summarize

CASES = [*workloads.CASES, *extra_workloads.CASES]
SIZES = {1: 31, 32: 11, 1024: 5}


def check(actual, expected):
    if actual.shape != expected.shape or not np.isfinite(actual).all():
        raise ValueError("Invalid prediction shape or nonfinite value")
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6, equal_nan=False)
    return float(np.max(np.abs(actual - expected)))


def measure(calls, rows, expected, size, count, seed):
    rng = np.random.default_rng(seed)
    samples = {name: [] for name in calls}
    for block in range(BLOCKS + 1):
        starts = rng.integers(0, rows.shape[0] - size + 1, size=count)
        batches = [rows[i : i + size] for i in starts]
        targets = np.stack([expected[i : i + size] for i in starts])
        for name in rng.permutation(list(calls)):
            predict = calls[name]
            outputs, elapsed = [], []
            for batch in batches:
                start = perf_counter_ns()
                value = predict(batch)
                elapsed.append(perf_counter_ns() - start)
                outputs.append(value)
            check(np.stack(outputs), targets)
            if block:
                samples[name].extend(elapsed)
    return summarize(samples, size, count)


def compare(case, folder, threads, seed):
    original = case in workloads.CASES
    meta = json.loads((folder / ("manifest.json" if original else "metadata.json")).read_text())
    for name, digest in meta["files"].items():
        if workloads.digest(folder / name) != digest:
            raise ValueError(f"{case}: checksum mismatch for {name}")
    sparse = "features.npz" in meta["files"]
    if sparse:
        rows = sp.load_npz(folder / "features.npz")
    else:
        rows = np.load(folder / ("rows.npy" if original else "features.npy"))
    model = folder / "model.json"
    booster = xgb.Booster(params={"nthread": threads}, model_file=model)
    plan = inference.load_model(model, threads=threads)
    if rows.shape[0] != meta["rows"] or rows.dtype != np.float32 or not plan.packed_bytes:
        raise ValueError(f"{case}: expected a packed model and float32 test rows")
    errors = {}
    predictions = booster.inplace_predict(rows)
    for key, margin, reference in (
        ("margin", True, booster.inplace_predict(rows, predict_type="margin")),
        ("prediction", False, predictions),
    ):
        # Bound transient dense memory when checking a wide sparse test set.
        errors[key] = max(
            check(plan.predict(rows[i:i + 1024], output_margin=margin), reference[i:i + 1024])
            for i in range(0, rows.shape[0], 1024)
        )
    calls = {"xgboost": booster.inplace_predict, "xgblood": plan.predict}
    batches = {
        size: measure(calls, rows, predictions, size, count, seed + size)
        for size, count in SIZES.items() if size <= rows.shape[0]
    }
    for size, result in batches.items():
        print(case, threads, size, "%.3fx" % result["xgboost"]["speedup_of_xgblood"], flush=True)
    return {"manifest": meta, "max_abs_error": errors, "batches": batches}


def machine():
    info = {"system": platform.system(), "release": platform.release(),
            "arch": platform.machine(), "logical_cpus": os.cpu_count(),
            "python": platform.python_version(), "numpy": np.__version__,
            "xgboost": xgb.__version__}
    if sys.platform == "darwin":
        for key in ("machdep.cpu.brand_string", "hw.physicalcpu", "kern.hv_vmm_present"):
            info[key] = subprocess.check_output(["sysctl", "-n", key], text=True).strip()
    elif sys.platform == "linux":
        info["cpu"] = next((line.split(":", 1)[1].strip() for line in
                            Path("/proc/cpuinfo").read_text().splitlines()
                            if line.startswith("model name")), platform.machine())
        info["affinity"] = sorted(os.sched_getaffinity(0))
    libs = [xgb.core._LIB._name, inference._lib._name, inference.xb._lib._name, inference._arrays.__file__]
    info["binaries"] = {Path(f).name: workloads.digest(Path(f)) for f in libs}
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=CASES)
    parser.add_argument("--data", type=Path, default=Path("build/replication/data"))
    parser.add_argument("--out", type=Path, default=Path("build/replication"))
    parser.add_argument("--reuse", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--repeat", type=int, choices=range(1, 11), default=1)
    args = parser.parse_args()
    if xgb.__version__ != "3.5.0" or xgb.build_info().get("BLOOD"):
        raise ValueError("Requires upstream XGBoost 3.5.0")
    args.out.mkdir(parents=True, exist_ok=True)
    if not args.reuse:
        for case in args.cases:
            build = workloads.build if case in workloads.CASES else extra_workloads.generate
            build(case, args.data / case)
    if args.prepare_only:
        return
    for run in range(args.repeat):
        seed = SEED + run
        report = {"machine": machine(), "seed": seed, "blocks": BLOCKS,
                  "calls_per_block": SIZES, "load_start": os.getloadavg(), "results": {}}
        for case in np.random.default_rng(seed).permutation(args.cases):
            report["results"][case] = {
                threads: compare(case, args.data / case, threads, seed)
                for threads in ((1, 4) if run % 2 == 0 else (4, 1))
            }
        report["load_end"] = os.getloadavg()
        (args.out / f"run{run + 1}.json").write_text(json.dumps(report, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
