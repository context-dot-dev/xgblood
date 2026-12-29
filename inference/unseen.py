"""Replay the frozen ten-workload protocol or audit the archived timing samples."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from statistics import geometric_mean, median

from .latency import BLOCKS, SEED, summarize

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "evidence/unseen"
OUTPUT = ROOT / "build/unseen"
NAMES = list(json.loads((EVIDENCE / "notes.json").read_text()))
OFFSETS = (0, 3, 7)
CALLS = {"1": 31, "32": 11, "1024": 5}


def run_slot(slot):
    # The original script skips existing files. Start with an empty directory on every run.
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=OUTPUT) as tmp:
        shutil.copy(EVIDENCE / "data_sha.json", tmp)
        subprocess.run(
            [sys.executable, EVIDENCE / "blind.py", str(slot)],
            cwd=tmp,
            env=dict(os.environ, PYTHONPATH=str(ROOT)),
            check=True,
        )
        for repeat, offset in enumerate(OFFSETS):
            name = NAMES[(slot + offset) % len(NAMES)]
            filename = f"{name}-{repeat}.json"
            (Path(tmp) / filename).replace(OUTPUT / filename)


def audit(folder, manifests):
    sources = json.loads((EVIDENCE / "data_sha.json").read_text())
    ratios = {}
    bounds = []
    errors = []
    slots = {}
    assert len(list(folder.glob("*.json"))) == 30, folder
    for i, name in enumerate(NAMES):
        for repeat, offset in enumerate(OFFSETS):
            path = folder / f"{name}-{repeat}.json"
            run = json.loads(path.read_text())
            slot = (i - offset) % len(NAMES)
            assert (run["slot"], run["repeat"], run["seed"]) == (
                slot,
                repeat,
                SEED + repeat,
            ), path
            assert run["blocks"] == BLOCKS and run["calls_per_block"] == CALLS, path
            machine = run["machine"]
            assert machine == slots.setdefault(slot, machine), path
            assert machine["xgboost"] == "3.5.0", path
            assert list(run["results"]) == [name], path
            results = run["results"][name]
            assert list(results) == (["4", "1"] if repeat == 1 else ["1", "4"]), path
            for threads, result in results.items():
                meta = result["manifest"]
                assert meta["name"] == name and meta["rows"] >= 1024, path
                assert meta["source_sha256"] == sources[meta["source"]], path
                assert meta == manifests.setdefault(name, meta), (
                    f"Model or data changed in {path}"
                )
                assert set(result["max_abs_error"]) == {"prediction", "margin"}, path
                errors.extend(result["max_abs_error"].values())
                assert result["batches"].keys() == CALLS.keys(), path
                for size, count in CALLS.items():
                    batch = result["batches"][size]
                    samples = {
                        k: batch[k]["samples_ns"] for k in ("xgboost", "xgblood")
                    }
                    for values in samples.values():
                        assert len(values) == BLOCKS * count and min(values) > 0, path
                    assert summarize(samples, int(size), count) == batch, (
                        path,
                        threads,
                        size,
                    )
                    ref = batch["xgboost"]
                    ratios.setdefault((name, threads, size), []).append(
                        ref["speedup_of_xgblood"]
                    )
                    bounds.append(ref["speedup_of_xgblood_ci95"])
    assert len(ratios) == 60 and len(bounds) == 180
    assert all(0 <= e < float("inf") for e in errors)
    if folder != OUTPUT:
        assert max(errors) == 0, f"Nonzero prediction or margin error in {folder}"
    rows = sum(m["rows"] for m in manifests.values())
    print(
        f"\n{folder.relative_to(ROOT)} | {rows} test rows | max absolute error {max(errors):g}"
    )
    report(ratios, bounds)


def report(ratios, bounds):
    print("Model           1 thread (1 / 32 / 1024)   4 threads (1 / 32 / 1024)")
    medians = {k: median(v) for k, v in ratios.items()}
    for name in NAMES:
        groups = [
            " / ".join(f"{medians[name, t, n]:5.2f}" for n in CALLS) for t in ("1", "4")
        ]
        print(f"{name:15} " + "      ".join(groups))
    for size in (*CALLS, "all"):
        values = [v for (_, _, n), v in medians.items() if size == "all" or size == n]
        print(
            f"batch {size:>4} | {sum(v > 1 for v in values)}/{len(values)} faster"
            f" | geometric mean {geometric_mean(values):.2f}x"
        )
    print(
        f"{sum(x > 1 for v in ratios.values() for x in v)}/180 individual wins"
        f" | 95% intervals above 1x {sum(lo > 1 for lo, _ in bounds)}"
        f" | below 1x {sum(hi < 1 for _, hi in bounds)}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run", nargs="?", const="all", choices=["all", *map(str, range(10))]
    )
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError(
            "Run without Python optimization so the frozen checks are enabled"
        )
    freeze = json.loads((EVIDENCE / "freeze.json").read_text())
    for filename in ("data_sha.json", "protocol.txt", "blind.py", "run.sh"):
        digest = hashlib.sha256((EVIDENCE / filename).read_bytes()).hexdigest()
        assert digest == freeze["sha256"][filename], f"Frozen file changed: {filename}"
    if args.run is None:
        manifests = {}
        audit(EVIDENCE / "original", manifests)
        audit(EVIDENCE / "pilot", manifests)
        audit(EVIDENCE / "followup", manifests)
        audit(EVIDENCE / "release", manifests)
        audit(EVIDENCE / "final", manifests)
    elif args.run == "all":
        for slot in range(10):
            run_slot(slot)
        audit(OUTPUT, {})
    else:
        run_slot(int(args.run))


if __name__ == "__main__":
    main()
