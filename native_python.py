"""Run pinned upstream Python tests with their original loader and the native library."""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET

import upstream

root = upstream.ROOT
stage = root / "build/native-python"
pkg = stage / "xgboost"
binary = "libxgboost." + ("dylib" if sys.platform == "darwin" else "so")
lib = root / "build/native" / binary
cases = [
    "tests/python/test_basic.py",
    "tests/python/test_config.py",
    "tests/python/test_basic_models.py",
    "tests/python/test_model_io.py",
    "tests/python/test_with_pandas.py",
    "tests/python/test_quantile_dmatrix.py",
    "tests/python/test_linear.py",
    "tests/python/test_with_polars.py",
    "tests/python/test_with_arrow.py",
]


def prepare():
    upstream.prepare()
    source = upstream.REPO / "python-package/xgboost"
    shutil.copytree(
        source,
        pkg,
        dirs_exist_ok=True,
        ignore=shutil.ignore_patterns("lib", "__pycache__"),
    )
    for src in source.rglob("*.py"):
        assert (pkg / src.relative_to(source)).read_bytes() == src.read_bytes()
    (pkg / "lib").mkdir(exist_ok=True)
    target = pkg / "lib" / binary
    target.unlink(missing_ok=True)
    target.symlink_to(lib)
    shutil.copyfile(root / "native/audit.py", stage / "native_audit.py")
    status = stage / "status.json"
    status.unlink(missing_ok=True)
    os.environ["XGBLOOD_STATUS_FILE"] = str(status)
    os.environ["XGBLOOD_NATIVE"] = str(lib)
    paths = [str(stage)]
    if os.environ.get("XGBLOOD_EXTRAS") == "1":
        paths.append(str(root / ".work/extras"))
    os.environ["PYTHONPATH"] = os.pathsep.join(paths)
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    return status


def main():
    status = prepare()
    suite_name = {("--full",): "full", ("--dask",): "dask", ("--spark",): "spark"}.get(
        tuple(sys.argv[1:])
    )
    if suite_name == "dask":
        args = [
            "tests/test_distributed/test_with_dask",
            "--timeout=120",
            "-n",
            "3",
            "--dist=loadfile",
        ]
    elif suite_name == "spark":
        os.environ.update(
            PYSPARK_PYTHON=sys.executable,
            SPARK_LOCAL_IP="127.0.0.1",
            SPARK_LOCAL_HOSTNAME="localhost",
            PYSPARK_SUBMIT_ARGS="--driver-memory 3g --conf spark.executorEnv.PYTHONPATH="
            + os.environ["PYTHONPATH"]
            + " pyspark-shell",
        )
        suite = upstream.REPO / "tests/test_distributed/test_with_spark"
        paths = sorted(suite.glob("test_*.py")) + [suite / "utils.py"]
        args = [*(str(p.relative_to(upstream.REPO)) for p in paths), "--timeout=120"]
    elif suite_name == "full":
        workers = os.environ.get("XGBLOOD_TEST_WORKERS", "4")
        args = ["tests/python", "--timeout=120", "-n", workers, "--dist=loadfile"]
    else:
        args = sys.argv[1:] or cases
    digest = hashlib.sha256()
    for f in sorted(
        [
            *root.glob("src/*.blood"),
            *root.glob("native/*.blood"),
            *root.glob("native/*.inc"),
            root / "native/abi.cpp",
        ]
    ):
        if not f.is_file():
            continue
        digest.update(str(f.relative_to(root)).encode())
        digest.update(f.read_bytes())
    binary_hash = hashlib.sha256(lib.read_bytes()).hexdigest()
    report = stage / "report.xml"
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
    if report.exists() and (not sys.argv[1:] or suite_name):
        suite = ET.parse(report).getroot().find("testsuite")
        data = {
            "commit": upstream.REV,
            "library_sha256": binary_hash,
            "source_sha256": digest.hexdigest(),
            "args": args,
            "cases": json.loads(status.read_text()),
        }
        assert binary_hash == hashlib.sha256(lib.read_bytes()).hexdigest()
        data["counts"] = {k: len(v) for k, v in data["cases"].items()}
        if sum(data["counts"].values()) != int(suite.get("tests")):
            raise ValueError("Missing test result")
        name = (
            "native-python"
            + ("-" + suite_name if suite_name else "")
            + ("-linux" if sys.platform == "linux" else "")
        )
        path = root / "evidence" / (name + ".json")
        data["returncode"] = result.returncode
        data["extras"] = os.environ.get("XGBLOOD_EXTRAS") == "1"
        path.write_text(json.dumps(data, indent=2) + "\n")
    sys.exit(result.returncode)


if __name__ == "__main__":
    main()
