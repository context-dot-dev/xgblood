"""Run upstream Sphinx doctests on Linux, staging both language bindings on one engine.

Run make native and install doc/requirements.txt from the pinned checkout. The R
setup is the same as r_verify.py with DirichletReg and testthat for the snippets.
"""

import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from r_verify import ENGINE, check_sources, install, sha, source_sha
from upstream import REPO, REV, ROOT, prepare


def check_loaders(work, pid, binding):
    sessions = 0
    for log in work.glob("loader.*"):
        loaded = re.findall(
            r"calling init: (.*?/\w*xgboost\.so)$", log.read_text(), re.MULTILINE
        )
        engines = [Path(p) for p in loaded if p.endswith("/libxgboost.so")]
        bindings = [Path(p) for p in loaded if p.endswith("/xgboost.so")]
        if any(not p.samefile(ENGINE) for p in engines):
            raise RuntimeError(f"Unexpected engine in {log.name}: {engines}")
        if bindings:
            if not engines or any(not p.samefile(binding) for p in bindings):
                raise RuntimeError(f"Unexpected R binding in {log.name}: {loaded}")
            sessions += 1
        if log.name == f"loader.{pid}" and not engines:
            raise RuntimeError("Sphinx did not load the Python engine")
    if not sessions or not (work / f"loader.{pid}").exists():
        raise RuntimeError("Missing glibc loader records for Python or R")
    return sessions


def main():
    prepare()
    check_sources()
    subprocess.run(
        [
            "git",
            "diff",
            "--exit-code",
            "HEAD",
            "--",
            "doc",
            "demo",
            "ops/pipeline/test-docs.sh",
        ],
        cwd=REPO,
        check=True,
    )
    with tempfile.TemporaryDirectory(dir=ROOT / "build") as tmp:
        work = Path(tmp)
        source = work / "source"
        subprocess.run(["git", "clone", "-q", "--no-local", REPO, source], check=True)
        (source / "lib").mkdir(exist_ok=True)
        (source / "lib" / ENGINE.name).symlink_to(ENGINE)
        library = work / "library"
        library.mkdir()
        binding = install(work, library)
        env = os.environ.copy()
        env.update(
            R_LIBS=os.pathsep.join([str(library), env.get("R_LIBS", "")]),
            R_LIBS_USER=str(library),
            PYTHONPATH=str(source / "python-package"),
            OPENBLAS_NUM_THREADS="1",
            OMP_NUM_THREADS="1",
            LD_DEBUG="libs",
            LD_DEBUG_OUTPUT=str(work / "loader"),
        )
        dest = source / "doc/_build/doctest"
        args = [
            sys.executable,
            "-m",
            "sphinx",
            "-b",
            "doctest",
            "-a",
            "-E",
            "doc",
            dest,
        ]
        with subprocess.Popen(args, cwd=source, env=env) as proc:
            if proc.wait():
                raise SystemExit(proc.returncode)
        sessions = check_loaders(work, proc.pid, binding)
        summary = (dest / "output.txt").read_text()
        tests = int(re.search(r"^\s*(\d+) tests?$", summary, re.MULTILINE)[1])
        failures = re.findall(r"^\s*(\d+) failures? in (.+)$", summary, re.MULTILINE)
        documents = re.findall(r"^Document: (.+)$", summary, re.MULTILINE)
        if (
            not tests
            or not documents
            or len(failures) != 3
            or any(int(n) for n, _ in failures)
        ):
            raise RuntimeError(summary)
        report = {
            "commit": REV,
            "source_sha256": source_sha(),
            "library_sha256": sha(ENGINE),
            "r_binding_sha256": sha(binding),
            "r_sessions": sessions,
            "r": subprocess.check_output(
                ["Rscript", "--vanilla", "-e", "cat(R.version.string)"], text=True
            ).strip(),
            "python": sys.version.split()[0],
            "sphinx": subprocess.check_output(
                [sys.executable, "-m", "sphinx", "--version"], text=True
            ).strip(),
            "passed": tests,
            "failures": {name: int(n) for n, name in failures},
            "documents": documents,
            "output": summary,
        }
        path = ROOT / "evidence/docs-linux.json"
        path.write_text(json.dumps(report, indent=2) + "\n")
        print(f"{tests} doctests passed. Report at {path}")


if __name__ == "__main__":
    main()
