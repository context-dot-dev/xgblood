"""Stage a pinned, unmodified test suite with a Blood-backed Python front end."""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = ROOT / ".work/xgb-repo"
STAGE = ROOT / "build/frontend"
REV = "e7af83f73036892b4f82b08f73efe06b3904e392"


def prepare():
    if not REPO.exists():
        subprocess.run(
            [
                "git",
                "clone",
                "--depth",
                "1",
                "--branch",
                "v3.5.0",
                "https://github.com/dmlc/xgboost.git",
                str(REPO),
            ],
            check=True,
        )
    assert subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip() == REV
    subprocess.run(
        ["git", "diff", "--exit-code", "HEAD", "--", "tests", "python-package"], cwd=REPO, check=True
    )
    pkg = STAGE / "xgboost"
    if not (pkg / "_c_api.py").exists():
        shutil.copytree(
            REPO / "python-package/xgboost",
            pkg,
            dirs_exist_ok=True,
            ignore=shutil.ignore_patterns("lib", "__pycache__"),
        )
        bridge = pkg / "_c_api.py"
        code = bridge.read_text()
        assert code.count("_LIB = _load_lib()") == 1
        bridge.write_text(
            code.replace("_LIB = _load_lib()", "from xgblood.bridge import API\n_LIB = API()")
        )
    for source in (REPO / "python-package/xgboost").rglob("*.py"):
        rel = source.relative_to(REPO / "python-package/xgboost")
        code = source.read_bytes()
        if rel == Path("_c_api.py"):
            code = code.replace(b"_LIB = _load_lib()", b"from xgblood.bridge import API\n_LIB = API()")
        assert code == (pkg / rel).read_bytes(), rel
    os.environ["PYTHONPATH"] = os.pathsep.join([str(STAGE), str(ROOT)])
    if os.environ.get("XGBLOOD_EXTRAS") == "1":
        os.environ["PYTHONPATH"] += os.pathsep + str(ROOT / ".work/extras")
        os.environ.setdefault("MODIN_ENGINE", "python")
        os.environ.setdefault("SCIPY_ARRAY_API", "1")
    os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"]
    os.environ.setdefault("MPLBACKEND", "Agg")


def capture(report, code, args, suite_name="upstream"):
    suite = ET.parse(report).getroot()
    evidence = {
        "commit": REV,
        "engine": "Blood with Python ctypes adapter",
        "pytest": args,
        "returncode": code,
        "counts": {},
        "results": {},
    }
    summaries = json.loads(Path(os.environ["XGBLOOD_STATUS_FILE"]).read_text())
    for status, items in summaries.items():
        evidence["counts"][status] = len(items)
        for name in items:
            if name in evidence["results"]:
                raise ValueError(f"Duplicate result {name}")
            evidence["results"][name] = status
    evidence["skip_reasons"] = {
        case.get("classname") + "." + case.get("name"): case.find("skipped").get("message", "")
        for case in suite.iter("testcase")
        if case.find("skipped") is not None
    }
    if code == 0:
        assert len(evidence["results"]) == len(list(suite.iter("testcase")))
    evidence["extras"] = os.getenv("XGBLOOD_EXTRAS") == "1"
    h = hashlib.sha256()
    for file in sorted([*ROOT.glob("src/*.blood"), *ROOT.glob("xgblood/*.py")]):
        if not file.is_file():
            continue
        h.update(str(file.relative_to(ROOT)).encode())
        h.update(file.read_bytes())
    evidence["source_sha256"] = h.hexdigest()
    ext = "dylib" if sys.platform == "darwin" else "so"
    library = ROOT / "build" / f"libxgblood.{ext}"
    evidence["library_sha256"] = hashlib.sha256(library.read_bytes()).hexdigest()
    suffix = "-extras" if evidence["extras"] else ""
    platform = "-linux" if sys.platform == "linux" else ""
    target = ROOT / "evidence" / f"{suite_name}{suffix}{platform}.json"
    target.write_text(json.dumps(evidence, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    prepare()
    os.chdir(REPO)
    verify = "import xgboost as x; assert x.build_info()['engine']=='Blood';print(x.build_info())"
    subprocess.run([sys.executable, "-c", verify], check=True)
    dask = sys.argv[1:] == ["--dask"]
    suite_name = "dask" if dask else "upstream"
    full = len(sys.argv) == 1 or dask
    if dask:
        args = ["tests/test_distributed/test_with_dask", "--timeout=120", "-n", "3", "--dist=loadfile"]
    else:
        workers = os.environ.get("XGBLOOD_TEST_WORKERS", "4")
        args = sys.argv[1:] or ["tests/python", "-n", workers, "--dist=loadfile", "--timeout=120"]
    report = ROOT / "build" / f"{suite_name}.xml"
    opts = ["--junitxml=" + str(report)] if full else []
    cmd = [sys.executable, "-m", "pytest", "-q", "-p", "xgblood.audit", "--tb=short", *args, *opts]
    if full:
        report.unlink(missing_ok=True)
        statuses = ROOT / "build" / f"{suite_name}-status.json"
        statuses.unlink(missing_ok=True)
        os.environ["XGBLOOD_STATUS_FILE"] = str(statuses)
    code = subprocess.run(cmd, check=False).returncode
    if full and report.exists():
        capture(report, code, args, suite_name)
    sys.exit(code)
