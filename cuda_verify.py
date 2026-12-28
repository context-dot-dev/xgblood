"""Exercise Blood CUDA compilation, training and inference with the pinned Python API."""

import ctypes
import hashlib
import json
import os
import pathlib
import shutil
import subprocess
import sys
import time

import native_python
import upstream


GPU_COHORTS = {
    "cudf": (150, "from_cudf gpu_ordinal"),
    "estimators": (180, "gpu_with_sklearn gpu_demos"),
    "large": (620, "large_input"),
    "matrix": (120, "device_quantile_dmatrix from_cupy gpu_data_iterator"),
    "models": (120, "gpu_basic_models gpu_eval_metrics gpu_callbacks gpu_intercept "
                    "gpu_interaction_constraints gpu_training_continuation gpu_parse_tree "
                    "gpu_pickling gpu_plotting"),
    "multi": (180, "gpu_multi_target gpu_linear monotonic_constraints"),
    "prediction": (180, "gpu_prediction"),
    "ranking": (180, "gpu_ranking"),
    "updaters": (120, "gpu_updaters"),
}


def inventory(binary, cases):
    return {
        "revision": upstream.REV,
        "library": binary,
        "collected": len(cases),
        "sorted_nodeids_sha256": hashlib.sha256("\n".join(sorted(cases)).encode()).hexdigest(),
    }


def full_suite(*, reports_only=False):
    upstream.prepare()
    tests = upstream.REPO / "tests/python-gpu"
    paths = {
        name: [f"tests/python-gpu/test_{stem}.py" for stem in stems.split()]
        for name, (_, stems) in GPU_COHORTS.items()
    }
    planned = sorted(path for cohort in paths.values() for path in cohort)
    assert planned == sorted(str(p.relative_to(upstream.REPO)) for p in tests.glob("test_*.py"))
    if reports_only:
        return check_reports(paths)
    binary = hashlib.sha256(native_python.lib.read_bytes()).hexdigest()
    native_python.prepare()
    output = subprocess.check_output(
        [sys.executable, "-m", "pytest", "--collect-only", "-q", "tests/python-gpu",
         "--hypothesis-seed=2026"], cwd=upstream.REPO, text=True
    )
    collected = [line for line in output.splitlines() if line.startswith("python-gpu/") and "::" in line]
    assert collected and len(set(collected)) == len(collected)
    record = upstream.ROOT / "evidence/cuda-collection.json"
    record.parent.mkdir(exist_ok=True)
    record.write_text(json.dumps(inventory(binary, collected), indent=2) + "\n")
    for name, files in paths.items():
        subprocess.run([
            sys.executable, __file__, name, *files, f"--timeout={GPU_COHORTS[name][0]}",
            "--hypothesis-seed=2026",
        ], check=True)
    check_reports(paths, binary)


def check_reports(paths, binary=None):
    seen = set()
    for name, files in paths.items():
        path = upstream.ROOT / "evidence" / f"cuda-{name}.json"
        report = json.loads(path.read_text())
        if binary is None:
            binary = report["library"]
        assert report["revision"] == upstream.REV and report["library"] == binary
        assert report["returncode"] == 0 and "--hypothesis-seed=2026" in report["pytest"]
        passed = report["cases"]["passed"]
        assert not any(v for k, v in report["cases"].items() if k != "passed")
        launches = report["launches_prediction_histogram_explanation_reduction"]
        assert len(passed) == len(set(passed)) and set(passed) == launches.keys()
        assert seen.isdisjoint(passed)
        assert {"tests/" + node.split("::")[0] for node in passed} == set(files)
        seen.update(passed)
    collection = json.loads((upstream.ROOT / "evidence/cuda-collection.json").read_text())
    assert inventory(binary, seen) == collection
    print(f"{len(seen)} unique GPU tests passed on {binary}")


def suite(name, args):
    assert name.isidentifier()
    stage = upstream.ROOT / ("build/cuda-" + name)
    stage.mkdir(parents=True, exist_ok=True)
    snapshot = stage / native_python.lib.name
    shutil.copy2(native_python.lib, snapshot)
    native_python.lib = snapshot
    native_python.stage = stage
    native_python.pkg = stage / "xgboost"
    status = native_python.prepare()
    shutil.copyfile(upstream.ROOT / "cuda/audit.py", stage / "cuda_audit.py")
    launch_file = stage / "launches.json"
    launch_file.unlink(missing_ok=True)
    os.environ["XGBLOOD_CUDA_LAUNCHES"] = str(launch_file)
    trace = stage / "worker-launches.log"
    if name in {"spark", "dask"}:
        trace.unlink(missing_ok=True)
        os.environ["XGBLOOD_CUDA_TRACE"] = str(trace)
        if name == "spark":
            os.environ.update(
                PYSPARK_PYTHON=sys.executable, SPARK_LOCAL_IP="127.0.0.1",
                SPARK_LOCAL_HOSTNAME="localhost",
                PYSPARK_SUBMIT_ARGS="--driver-memory 3g "
                f"--conf spark.executorEnv.PYTHONPATH={os.environ['PYTHONPATH']} "
                f"--conf spark.executorEnv.XGBLOOD_CUDA_TRACE={trace} pyspark-shell",
            )
            args = args or ["tests/test_distributed/test_with_spark",
                            "-k", "local_cluster_gpu or test_dmatrix_ctor_gpu", "--timeout=240"]
        else:
            args = args or ["tests/test_distributed/test_gpu_with_dask", "--timeout=360",
                            "--runxfail"]
    library = native_python.lib
    digest = hashlib.sha256(library.read_bytes()).hexdigest()
    cmd = [sys.executable, "-m", "pytest", "-p", "native_audit", "-p", "cuda_audit",
           "-q", "--tb=short", "--junitxml=" + str(stage / "report.xml"), *args]
    result = subprocess.run(cmd, cwd=upstream.REPO, check=False)
    assert digest == hashlib.sha256(library.read_bytes()).hexdigest()
    cases = json.loads(status.read_text())
    launches = json.loads(launch_file.read_text())
    evidence = {
        "revision": upstream.REV, "library": digest,
        "pytest": args, "returncode": result.returncode,
        "counts": {k: len(v) for k, v in cases.items()},
        "cases": cases, "launches_prediction_histogram_explanation_reduction": launches,
    }
    if name in {"spark", "dask"}:
        records = trace.read_text().splitlines() if trace.exists() else []
        evidence["build_info"] = json.loads(subprocess.check_output([
            sys.executable, "-c", "import json,xgboost; print(json.dumps(xgboost.build_info()))"
        ]))
        if name == "dask":
            evidence["DASK_CUDA_TEST_DISABLE_DEVICE_SPECIFIC"] = os.environ.get(
                "DASK_CUDA_TEST_DISABLE_DEVICE_SPECIFIC", "0"
            )
        evidence["worker_launches_pid_device_kind"] = [
            list(map(int, record.split())) for record in records
        ]
    path = upstream.ROOT / ("evidence/cuda-" + name + ".json")
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(evidence, indent=2) + "\n")
    if not result.returncode and name in {"spark", "dask"}:
        assert not cases["skipped"] and not cases["xfailed"]
        histograms = {(pid, gpu) for pid, gpu, kind in evidence["worker_launches_pid_device_kind"]
                      if kind == 1}
        assert len(histograms) >= 2, "No distributed GPU histogram launches"
        if name == "spark":
            assert {gpu for _, gpu in histograms} >= {0, 1}
    sys.exit(result.returncode)


def main():
    native_python.lib = upstream.ROOT / "build/cuda/libxgboost.so"
    native_python.stage = upstream.ROOT / "build/cuda-python"
    native_python.pkg = native_python.stage / "xgboost"
    if sys.argv[1:] in (["--full"], ["--check-reports"]):
        return full_suite(reports_only=sys.argv[1] == "--check-reports")
    if len(sys.argv) > 1:
        return suite(sys.argv[1], sys.argv[2:])
    native_python.prepare()
    sys.path.insert(0, str(native_python.stage))
    import cupy as cp
    import numpy as np
    import xgboost as xgb

    library = ctypes.CDLL(str(native_python.lib))
    calls = library.XGBloodCUDAKernelCount
    calls.argtypes = [ctypes.c_int]
    calls.restype = ctypes.c_uint64
    info = xgb.build_info()
    assert info["BLOOD"] and info["USE_CUDA"]
    gpu = cp.cuda.runtime.getDevice()
    evidence = {
        "revision": upstream.REV,
        "gpu": cp.cuda.runtime.getDeviceProperties(gpu)["name"].decode(),
        "library": hashlib.sha256(native_python.lib.read_bytes()).hexdigest(),
        "workloads": [],
    }
    rng = np.random.default_rng(2026)
    for obj, groups in [("reg:squarederror", 1), ("binary:logistic", 1), ("multi:softprob", 3)]:
        rows = 8191
        x = rng.normal(size=(rows, 16)).astype(np.float32)
        x[::7, 0] = np.nan
        y = (x[:, 2] > x[:, 4]).astype(np.float32)
        if groups > 1:
            y += x[:, 6] > 0
        margin = rng.normal(size=(rows, groups)).astype(np.float32)
        cpu = xgb.DMatrix(x[:, ::2], label=y, base_margin=margin)
        params = dict(tree_method="hist", objective=obj, max_depth=4, max_bin=63, seed=13)
        if groups > 1:
            params["num_class"] = groups
        start = time.perf_counter()
        ref = xgb.train(params, cpu, num_boost_round=8)
        cpu_s = time.perf_counter() - start
        with cp.cuda.Stream(non_blocking=True):
            features = cp.asarray(x)[:, ::2]
            data = xgb.DMatrix(features, label=cp.asarray(y), base_margin=cp.asarray(margin))
            np.testing.assert_array_equal(data.get_label(), y)
            np.testing.assert_array_equal(data.get_base_margin().reshape(margin.shape), margin)
            hist = calls(1)
            reduction = calls(3)
            start = time.perf_counter()
            model = xgb.train(dict(params, device=f"cuda:{gpu}"), data, num_boost_round=8)
            gpu_s = time.perf_counter() - start
            assert calls(3) > reduction, "no CUDA partial histogram reduction"
            assert calls(1) > hist, "no CUDA histogram reduction during training"
            count = calls(0)
            for rng_ in [(0, 0), (1, 5)]:
                for kind in ("value", "margin"):
                    expected = ref.predict(cpu, output_margin=kind == "margin", iteration_range=rng_)
                    before = calls(0)
                    pred = model.inplace_predict(features, base_margin=cp.asarray(margin),
                                                 predict_type=kind, iteration_range=rng_)
                    assert calls(0) > before, "inplace prediction did not launch the kernel"
                    assert isinstance(pred, cp.ndarray) and pred.device.id == gpu
                    np.testing.assert_allclose(pred.get(), expected, atol=2e-6, rtol=2e-6)
            np.testing.assert_array_equal(model.predict(data, pred_leaf=True),
                                          ref.predict(cpu, pred_leaf=True))
            explain = xgb.DMatrix(x[:127, ::2], base_margin=margin[:127])
            before = calls(2)
            for keyword in ("pred_contribs", "pred_interactions"):
                cpu_result = ref.predict(explain, **{keyword: True})
                gpu_result = model.predict(explain, **{keyword: True})
                np.testing.assert_allclose(gpu_result, cpu_result, atol=2e-6, rtol=2e-6)
            assert calls(2) - before == 2
            evidence["workloads"].append({
                "objective": obj, "rows": rows, "features": 8, "rounds": 8,
                "blood_cpu_train_s": cpu_s, "blood_cuda_train_s": gpu_s,
                "reduction_launches": calls(3) - reduction,
                "explanation_launches": calls(2) - before,
                "histogram_launches": calls(1) - hist, "prediction_launches": calls(0) - count,
            })
    features = cp.asarray(x[:, ::2])
    targets = np.stack([x[:, 2], x[:, 4]], axis=1)
    multi = xgb.train(dict(device="cuda", tree_method="hist", max_depth=5,
                           multi_strategy="multi_output_tree"),
                      xgb.DMatrix(features, label=cp.asarray(targets)), num_boost_round=6)
    before = calls(0)
    gpu_prediction = multi.inplace_predict(features)
    assert calls(0) > before
    multi.set_param({"device": "cpu"})
    np.testing.assert_allclose(gpu_prediction.get(), multi.predict(xgb.DMatrix(features)), atol=2e-6)
    evidence["vector_prediction_launches"] = calls(0) - before
    path = pathlib.Path("evidence/cuda.json")
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(evidence, indent=2) + "\n")
    print(path.read_text())


if __name__ == "__main__":
    main()
