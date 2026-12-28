"""Compare single-thread QuantileDMatrix construction with and without reference cuts.

Run after make native, passing --previous with a separately built Blood library.
The reference matrix is constructed before timing on the same weighted input.
"""

import argparse
import hashlib
import itertools
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BINARY = "libxgboost." + ("dylib" if sys.platform == "darwin" else "so")
ROWS, COLS, SEED, BINS, GROUP = 65536, 16, 131990, 128, 64


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def worker(engine):
    import numpy as np
    import xgboost as xgb

    assert bool(xgb.build_info().get("BLOOD")) == (engine != "upstream")
    assert "xgblood.bridge" not in sys.modules
    rng = np.random.default_rng(SEED)
    x = rng.normal(size=(ROWS, COLS)).astype(np.float32)
    x[::13, ::3] = np.nan
    y = rng.integers(0, 4, size=ROWS, dtype=np.int32).astype(np.float32)
    qid = np.arange(ROWS, dtype=np.uint32) // GROUP
    weights = rng.random((ROWS // GROUP,), dtype=np.float32)
    args = {
        "data": x,
        "label": y,
        "weight": weights,
        "qid": qid,
        "nthread": 1,
        "max_bin": BINS,
    }
    reference = xgb.QuantileDMatrix(**args)
    cuts = reference.get_quantile_cut()
    info = {
        "library_sha256": digest(Path(xgb.core._LIB._name)),
        "version": xgb.__version__,
        "numpy": np.__version__,
        "input_sha256": hashlib.sha256(
            x.tobytes() + y.tobytes() + qid.tobytes() + weights.tobytes()
        ).hexdigest(),
        "cuts_sha256": hashlib.sha256(
            cuts[0].tobytes() + cuts[1].tobytes()
        ).hexdigest(),
    }
    print(json.dumps(info), flush=True)
    for command in sys.stdin:
        ref = reference if command.strip() == "reuse" else None
        start = time.perf_counter_ns()
        matrix = xgb.QuantileDMatrix(ref=ref, **args)
        duration = time.perf_counter_ns() - start
        ptr, data = matrix.get_quantile_cut()
        np.testing.assert_array_equal(ptr, cuts[0])
        np.testing.assert_array_equal(data, cuts[1])
        np.testing.assert_array_equal(matrix.get_label(), y)
        np.testing.assert_array_equal(matrix.get_weight(), weights)
        np.testing.assert_array_equal(matrix.get_group(), np.full(ROWS // GROUP, GROUP))
        del matrix
        print(duration, flush=True)


def compare(previous, candidate, cycles):
    sys.path.insert(0, str(ROOT))
    import upstream

    upstream.prepare()
    engines = {"upstream": None, "previous": previous, "blood": candidate}
    workers, records, timings = {}, {}, {}
    with tempfile.TemporaryDirectory() as temp, ExitStack() as stack:
        for name, library in engines.items():
            stage = Path(temp) / name
            if library:
                pkg = stage / "xgboost"
                shutil.copytree(
                    upstream.REPO / "python-package/xgboost",
                    pkg,
                    ignore=shutil.ignore_patterns("lib", "__pycache__"),
                )
                (pkg / "lib").mkdir()
                shutil.copyfile(library, pkg / "lib" / BINARY)
            env = dict(
                os.environ,
                PYTHONPATH=str(stage),
                OMP_NUM_THREADS="1",
                OPENBLAS_NUM_THREADS="1",
                MKL_NUM_THREADS="1",
            )
            workers[name] = stack.enter_context(
                subprocess.Popen(
                    [sys.executable, __file__, "--worker", name],
                    env=env,
                    text=True,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                )
            )
        for name, proc in workers.items():
            records[name] = json.loads(proc.stdout.readline())
            if engines[name]:
                assert records[name]["library_sha256"] == digest(engines[name])
        for key in ("input_sha256", "cuts_sha256", "version"):
            assert len({info[key] for info in records.values()}) == 1, key
        assert len({info["library_sha256"] for info in records.values()}) == 3

        def measure(name, mode):
            proc = workers[name]
            print(mode, file=proc.stdin, flush=True)
            return int(proc.stdout.readline())

        for mode in ("build", "reuse"):
            samples = {name: [] for name in engines}
            for name in engines:
                measure(name, mode)
            for _ in range(cycles):
                for order in itertools.permutations(engines):
                    for name in order:
                        samples[name].append(measure(name, mode))
            medians = {
                name: statistics.median(times) for name, times in samples.items()
            }
            timings[mode] = {
                "samples_ns": samples,
                "median_ns": medians,
                "speedup_vs_upstream": medians["upstream"] / medians["blood"],
                "speedup_vs_previous": medians["previous"] / medians["blood"],
            }
    return {
        "platform": platform.platform(),
        "threads": 1,
        "cycles": cycles,
        "python": platform.python_version(),
        "upstream_commit": upstream.REV,
        "engines": records,
        "shape": [ROWS, COLS],
        "seed": SEED,
        "max_bin": BINS,
        "query_size": GROUP,
        "method": "One thread, grouped float32 data with missing values. Time construction only, with fresh cuts or a prebuilt reference on the same rows. One warm-up per mode, then all six engine orders per cycle. Cut and metadata checks are outside timing.",
        "timings": timings,
    }


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        worker(sys.argv[2])
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--previous", required=True, type=Path)
        parser.add_argument(
            "--candidate", type=Path, default=ROOT / "build/native" / BINARY
        )
        parser.add_argument("--cycles", type=int, default=2)
        args = parser.parse_args()
        if args.cycles < 1:
            parser.error("--cycles must be positive")
        result = compare(args.previous, args.candidate, args.cycles)
        dest = ROOT / "evidence/native-quantile-comparison.json"
        dest.write_text(json.dumps(result, indent=2) + "\n")
        print(dest)
