"""Run the pinned, unmodified SYCL suite and check CPU-device kernel execution."""

import ctypes
import hashlib
import json
import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import native_python as runner
import upstream


def compare():
    import numpy as np
    import xgboost as xgb

    lib = xgb.core._LIB
    assert Path(lib._name).samefile(os.environ["XGBLOOD_NATIVE"])
    info = xgb.build_info()
    assert info["BLOOD"] and info["USE_SYCL"]
    lib.XGBloodSyclSubmissions.restype = ctypes.c_uint64
    submissions = lib.XGBloodSyclSubmissions
    rng = np.random.default_rng(923)
    x = rng.normal(size=(1031, 7)).astype(np.float32)
    x[:, 3] = np.round(x[:, 3])
    x[::17, 1] = np.nan
    x[:, 4] = np.nan
    w = rng.uniform(size=len(x)).astype(np.float32)
    w[::11] = 0
    reports = {}
    for objective, classes in [
        ("reg:squarederror", 1),
        ("binary:logistic", 2),
        ("multi:softprob", 3),
    ]:
        params = {
            "tree_method": "hist",
            "objective": objective,
            "max_depth": 4,
            "max_bin": 32,
        }
        if classes > 2:
            params["num_class"] = classes
        y = (
            rng.integers(classes, size=len(x))
            if classes > 1
            else rng.normal(size=len(x))
        )
        m = xgb.DMatrix(
            x,
            label=y,
            weight=w,
            base_margin=rng.normal(size=(len(x), params.get("num_class", 1))),
        )
        start = submissions()
        cpu = xgb.train(params, m, 5)
        assert submissions() == start
        model = xgb.train(dict(params, device="sycl:cpu:0"), m, 5)
        trained = submissions()
        assert trained >= start + 7  # Column sketch, binning and five tree rounds.
        assert cpu.get_dump(dump_format="json") == model.get_dump(dump_format="json")
        for mode in (
            {},
            {"output_margin": True},
            {"pred_leaf": True},
            {"pred_contribs": True},
            {"pred_interactions": True},
            {"iteration_range": (2, 4)},
        ):
            before = submissions()
            np.testing.assert_array_equal(
                model.predict(m, **mode), cpu.predict(m, **mode)
            )
            assert submissions() > before
        config = model.save_config()
        assert json.loads(config)["learner"]["generic_param"]["device"] == "sycl:cpu:0"
        model.set_param({"device": "cpu"})
        before = submissions()
        np.testing.assert_array_equal(model.inplace_predict(x), cpu.inplace_predict(x))
        assert submissions() == before
        model.load_config(config)
        np.testing.assert_array_equal(model.inplace_predict(x), cpu.inplace_predict(x))
        assert submissions() > before
        reports[objective] = {
            "train_submissions": trained - start,
            "predict_submissions": submissions() - trained,
        }
    for invalid in ("sycl:gpu:0", "sycl:cpu:1"):
        try:
            xgb.train(dict(params, device=invalid), m, 1)
        except xgb.core.XGBoostError as exc:
            assert invalid in str(exc)
        else:
            raise AssertionError(f"Unavailable device accepted: {invalid}")
    return reports


def main():
    root = upstream.ROOT
    runner.lib = root / "build/sycl" / runner.binary
    runner.stage = root / "build/sycl-python"
    runner.pkg = runner.stage / "xgboost"
    os.environ["XGBLOOD_EXTRAS"] = "1"
    status = runner.prepare()
    os.environ["OMP_NUM_THREADS"] = "4"
    suite = "tests/python-sycl"
    args = [suite, "--hypothesis-seed=923"]
    report = runner.stage / "report.xml"
    report.unlink(missing_ok=True)
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-p",
            "native_audit",
            "-q",
            "--tb=short",
            "--junitxml=" + str(report),
            *args,
        ],
        cwd=upstream.REPO,
        check=False,
    )
    cases = json.loads(status.read_text())
    count = int(ET.parse(report).getroot().find("testsuite").get("tests"))
    assert count and count == sum(map(len, cases.values()))
    digest = hashlib.sha256()
    for pattern in (
        "src/*.blood",
        "native/*.blood",
        "native/*.inc",
        "native/abi.cpp",
        "sycl/*",
        "sycl_verify.py",
    ):
        for path in sorted(root.glob(pattern)):
            if path.is_file():
                digest.update(str(path.relative_to(root)).encode())
                digest.update(path.read_bytes())
    devices = subprocess.check_output(["acpp-info"], text=True).split(
        "Device support queries:"
    )[0]
    data = {
        "commit": upstream.REV,
        "source_sha256": digest.hexdigest(),
        "library_sha256": hashlib.sha256(runner.lib.read_bytes()).hexdigest(),
        "devices": devices.strip().splitlines(),
        "gpu_id_branch_exercised": False,
        "args": args,
        "returncode": result.returncode,
        "cases": cases,
        "counts": {k: len(v) for k, v in cases.items()},
    }
    check = subprocess.run(
        [sys.executable, __file__, "--compare"],
        text=True,
        stdout=subprocess.PIPE,
        check=False,
    )
    data["cpu_equivalence"] = (
        json.loads(check.stdout) if check.returncode == 0 else None
    )
    (root / "evidence/sycl-linux.json").write_text(json.dumps(data, indent=2) + "\n")
    sys.exit(
        result.returncode or check.returncode or int(len(cases["passed"]) != count)
    )


if __name__ == "__main__":
    if sys.argv[1:] == ["--compare"]:
        print(json.dumps(compare()))
    else:
        main()
