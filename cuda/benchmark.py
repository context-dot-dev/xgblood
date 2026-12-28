"""Benchmark a fixed upstream model and equal training workloads in isolated processes."""

import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time


def run(engine, directory):
    import cupy as cp
    import numpy as np
    import xgboost as xgb

    info = xgb.build_info()
    assert xgb.__version__ == "3.5.0" and info["USE_CUDA"]
    assert bool(info.get("BLOOD")) == (engine == "blood")
    rng = np.random.default_rng(99)
    x = rng.standard_normal((262144, 24), dtype=np.float32)
    x[::19, 0] = np.nan
    y = (x[:, 1] + x[:, 2] * x[:, 4]).astype(np.float32)
    features = cp.asarray(x)
    train = xgb.DMatrix(features[:16384], label=cp.asarray(y[:16384]))
    params = dict(max_depth=5, max_bin=64, tree_method="hist", device="cuda",
                  objective="reg:squarederror", nthread=1, seed=99)

    def bench(call, repeats):
        result = call()
        cp.cuda.runtime.deviceSynchronize()
        samples = []
        for _ in range(repeats):
            start = time.perf_counter_ns()
            result = call()
            cp.cuda.runtime.deviceSynchronize()
            samples.append((time.perf_counter_ns() - start) / 1e6)
        return result, samples

    model, training = bench(lambda: xgb.train(params, train, 16), 5)
    rmse = float(np.mean(np.square(model.predict(train) - y[:16384])) ** 0.5)
    path = directory / "model.json"
    if engine == "upstream":
        model.save_model(path)
    model = xgb.Booster()
    model.load_model(path)
    model.set_param({"device": "cuda", "nthread": 1})
    pred, inference = bench(lambda: model.inplace_predict(features), 21)
    assert isinstance(pred, cp.ndarray)
    np.save(directory / f"{engine}.npy", pred.get())
    data = {
        "library": hashlib.sha256(Path(xgb.core._LIB._name).read_bytes()).hexdigest(),
        "gpu": cp.cuda.runtime.getDeviceProperties(0)["name"].decode(),
        "model_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "training_rmse": rmse, "training_ms": training, "gpu_inplace_ms": inference,
    }
    (directory / f"{engine}.json").write_text(json.dumps(data))


def compare():
    import numpy as np
    directory = Path("build/cuda-benchmark").resolve()
    directory.mkdir(exist_ok=True, parents=True)
    report = {
        "version": "3.5.0", "training": "16384x24 depth 5 hist max_bin 64 16 rounds, prebuilt DMatrix",
        "prediction": "262144x24 CuPy float32, same model serialized by upstream, device sync per call",
        "warmups_per_operation": 1,
    }
    for engine, location in (("upstream", ".work/wheel"), ("blood", "build/cuda-python")):
        env = dict(os.environ, PYTHONPATH=str(Path(location).resolve()), OMP_NUM_THREADS="1",
                   OPENBLAS_NUM_THREADS="1")
        subprocess.run([sys.executable, __file__, engine, str(directory)], env=env, check=True)
        report[engine] = json.loads((directory / f"{engine}.json").read_text())
    reference = np.load(directory / "upstream.npy")
    prediction = np.load(directory / "blood.npy")
    np.testing.assert_allclose(prediction, reference, rtol=1e-5, atol=1e-5)
    report["max_abs_prediction_error"] = float(np.max(np.abs(reference - prediction)))
    assert report["blood"]["model_sha256"] == report["upstream"]["model_sha256"]
    for key in ("training_ms", "gpu_inplace_ms"):
        report[key + "_speedup"] = (statistics.median(report["upstream"][key]) /
                                     statistics.median(report["blood"][key]))
    path = Path("evidence/cuda-benchmark.json")
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(path.read_text())


if __name__ == "__main__":
    if len(sys.argv) == 1:
        compare()
    else:
        run(sys.argv[1], Path(sys.argv[2]))
