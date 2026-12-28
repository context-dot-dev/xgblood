"""Time the pinned two-GPU Dask sklearn example against the 3.5.0 GPU wheel."""

import hashlib
import json
import os
import runpy
import statistics
import subprocess
import sys
import time
from pathlib import Path

import native_python
import upstream

STAGE = upstream.ROOT / "build/cuda-dask-timing"
DEMO = upstream.REPO / "demo/dask/sklearn_gpu_training.py"


def checksum(data):
    return hashlib.sha256(data).hexdigest()


def trial(backend, output):
    import cupy as cp
    import dask
    import dask.array as da
    import numpy as np
    import xgboost as xgb
    from dask.distributed import Client
    from dask_cuda import LocalCUDACluster

    assert xgb.__version__ == "3.5.0"
    assert bool(xgb.build_info().get("BLOOD")) == (backend == "blood")
    assert xgb.build_info()["USE_CUDA"] and xgb.build_info()["USE_NCCL"]
    assert cp.cuda.runtime.getDeviceCount() == 2
    demo = runpy.run_path(str(DEMO))["main"]
    with LocalCUDACluster() as cluster, Client(cluster) as client, dask.config.set(
        {"array.backend": "cupy"}
    ):
        client.wait_for_workers(2)
        assert len(client.scheduler_info()["workers"]) == 2
        # Verify the demo's deterministic inputs separately. The timed call
        # creates its own graph and computes its data again on the workers.
        rng = da.random.default_rng(1)
        features = rng.uniform(size=(2**18, 100), chunks=(128**2, -1))
        x, y = dask.compute(features, features.sum(axis=1))
        inputs = [checksum(cp.asnumpy(t)) for t in (x, y)]
        del x, y, features
        start = time.perf_counter()
        booster = demo(client)
        elapsed = time.perf_counter() - start
        assert booster.num_boosted_rounds() == 100
        assert booster.num_features() == 100
        holdout = np.random.default_rng(31337).uniform(size=(16384, 100))
        predicted = cp.asnumpy(booster.inplace_predict(cp.asarray(holdout)))
        rmse = float(np.sqrt(np.mean((predicted - holdout.sum(axis=1)) ** 2)))
        assert np.isfinite(rmse)
    Path(output).write_text(json.dumps({
        "backend": backend, "seconds": elapsed, "heldout_rmse": rmse,
        "train_features_labels_sha256": inputs, "heldout_features_sha256": checksum(holdout),
        "library_sha256": checksum(Path(xgb.core._LIB._name).read_bytes()),
        "dask": dask.__version__, "cupy": cp.__version__,
        "gpus": [cp.cuda.runtime.getDeviceProperties(i)["name"].decode() for i in range(2)],
    }))


def main():
    STAGE.mkdir(parents=True, exist_ok=True)
    native_python.stage = STAGE
    native_python.pkg = STAGE / "xgboost"
    native_python.lib = upstream.ROOT / "build/cuda/libxgboost.so"
    native_python.prepare()
    demo_hash = checksum(DEMO.read_bytes())
    assert demo_hash == checksum(subprocess.check_output(
        ["git", "show", upstream.REV + ":" + str(DEMO.relative_to(upstream.REPO))],
        cwd=upstream.REPO,
    ))
    runs = []
    for backend in ("wheel", "blood", "blood", "wheel", "wheel", "blood"):
        output = STAGE / f"{len(runs)}-{backend}.json"
        env = dict(os.environ)
        if backend == "wheel":
            env["PYTHONPATH"] = os.environ.get("XGBLOOD_REFERENCE", "")
        else:
            trace = output.with_suffix(".log")
            trace.unlink(missing_ok=True)
            env["XGBLOOD_CUDA_TRACE"] = str(trace)
        subprocess.run([sys.executable, __file__, backend, str(output)], env=env, check=True)
        run = json.loads(output.read_text())
        if backend == "blood":
            launches = [list(map(int, row.split())) for row in trace.read_text().splitlines()]
            assert len({pid for pid, _, kind in launches if kind == 1}) >= 2
            run["worker_launches_pid_device_kind"] = launches
        runs.append(run)
        print(backend, run["seconds"], run["heldout_rmse"], flush=True)
        for key in ("train_features_labels_sha256", "heldout_features_sha256", "gpus", "dask", "cupy"):
            assert run[key] == runs[0][key], key
    medians = {
        backend: statistics.median(r["seconds"] for r in runs if r["backend"] == backend)
        for backend in ("wheel", "blood")
    }
    result = {
        "revision": upstream.REV, "demo_sha256": demo_hash, "trials": runs,
        "scope": "Fresh two-worker cluster per trial. Time demo main(client) after input checksum. "
                 "Includes training and construction of the lazy prediction graph.",
        "median_seconds": medians, "speedup": medians["wheel"] / medians["blood"],
    }
    evidence = upstream.ROOT / "evidence/cuda-dask-benchmark.json"
    evidence.parent.mkdir(exist_ok=True)
    evidence.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    if len(sys.argv) == 1:
        main()
    else:
        trial(*sys.argv[1:])
