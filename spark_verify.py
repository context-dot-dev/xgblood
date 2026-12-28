"""Run upstream Spark, including Spark Connect, on a single Linux host with Java 21."""

import os
import subprocess
import sys

import upstream


def main():
    upstream.prepare()
    os.environ.update(
        PYSPARK_PYTHON=sys.executable,
        SPARK_LOCAL_IP="127.0.0.1",
        SPARK_LOCAL_HOSTNAME="localhost",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        PYSPARK_SUBMIT_ARGS=(
            "--driver-memory 3g --conf spark.executorEnv.PYTHONPATH="
            + os.environ["PYTHONPATH"]
            + " pyspark-shell"
        ),
    )
    subprocess.run(
        [sys.executable, "-c", "import xgboost as x; assert x.build_info()['engine'] == 'Blood'"],
        cwd=upstream.REPO,
        check=True,
    )
    report = upstream.ROOT / "build/spark.xml"
    statuses = upstream.ROOT / "build/spark-status.json"
    for path in (report, statuses):
        path.unlink(missing_ok=True)
    os.environ["XGBLOOD_STATUS_FILE"] = str(statuses)
    suite = upstream.REPO / "tests/test_distributed/test_with_spark"
    paths = sorted(suite.glob("test_*.py")) + [suite / "utils.py"]
    args = [*(str(p.relative_to(upstream.REPO)) for p in paths), "--timeout=120"]
    cmd = [
        sys.executable,
        "-m",
        "pytest",
        "-v",
        "-p",
        "xgblood.audit",
        "--tb=short",
        *args,
        f"--junitxml={report}",
    ]
    code = subprocess.run(cmd, check=False, cwd=upstream.REPO).returncode
    if report.exists() and statuses.exists():
        upstream.capture(report, code, args, "spark")
    return code


if __name__ == "__main__":
    sys.exit(main())
