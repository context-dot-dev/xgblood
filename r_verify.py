"""Exercise the pinned R package on Linux against build/native/libxgboost.so.

Requires R >= 4.3 with development headers, GNU ld, and the R dependencies
listed in R-package/DESCRIPTION, plus RhpcBLASctl for the upstream test driver.
Run make native first. The reference learner is never linked.
"""

import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from upstream import REPO, REV, ROOT

ENGINE = ROOT / "build/native/libxgboost.so"
BRIDGE = ROOT / "r/bridge.cc"
PACKAGE = REPO / "R-package"

# Use the R frontend's JSON and array-interface dependencies only.
SOURCES = [
    PACKAGE / "src/init.c",
    PACKAGE / "src/xgboost_R.cc",
    REPO / "src/common/json.cc",
    REPO / "src/common/charconv.cc",
    REPO / "src/common/common.cc",
    REPO / "src/data/array_interface.cc",
    BRIDGE,
]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_sha():
    digest = hashlib.sha256()
    files = [
        *ROOT.glob("src/*.blood"),
        *ROOT.glob("native/*.blood"),
        *ROOT.glob("native/*.inc"),
        ROOT / "native/abi.cpp",
    ]
    for path in sorted(files):
        if path.is_file():
            digest.update(str(path.relative_to(ROOT)).encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()


def check_sources():
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=REPO, text=True).strip()

    if git("rev-parse", "HEAD") != REV:
        raise RuntimeError("Unexpected XGBoost revision")
    git(
        "diff",
        "--exit-code",
        "HEAD",
        "--",
        "R-package",
        "src",
        "include",
        ".gitmodules",
    )
    if not (REPO / "dmlc-core/.git").exists():
        git("submodule", "update", "--init", "--depth=1", "dmlc-core")
    if git("-C", "dmlc-core", "rev-parse", "HEAD") != git(
        "rev-parse", "HEAD:dmlc-core"
    ):
        raise RuntimeError("Unexpected dmlc-core revision")
    git("-C", "dmlc-core", "diff", "--exit-code", "HEAD")


def install(work, library):
    pkg = work / "xgboost"
    shutil.copytree(PACKAGE, pkg)
    flags = shlex.split(
        subprocess.check_output(["R", "CMD", "config", "--cppflags"], text=True)
    )
    flags.extend(
        [
            "-fPIC",
            "-Iinclude",
            "-Idmlc-core/include",
            "-ffunction-sections",
            "-fdata-sections",
        ]
    )

    def compile_source(source):
        if source.suffix == ".c":
            cmd = ["gcc", "-DR_init_xgboost=XGBInitR"]
        else:
            cmd = ["g++", "-std=c++17", "-O1", "-fvisibility=hidden"]
        obj = pkg / "src" / (source.name + ".o")
        subprocess.run([*cmd, *flags, "-c", source, "-o", obj], cwd=REPO, check=True)
        return obj.name

    with ThreadPoolExecutor(4) as pool:
        objects = list(pool.map(compile_source, SOURCES))

    # Bypass the stock CMake rule that would compile and embed the reference engine.
    (pkg / "src/Makevars").write_text(
        "CXX_STD=CXX17\n"
        f"OBJECTS={' '.join(objects)}\n"
        "PKG_LIBS=-Wl,--gc-sections -Wl,--wrap=XGDMatrixCreateFromCallback "
        "-Wl,--wrap=XGQuantileDMatrixCreateFromCallback "
        f"-L{shlex.quote(str(ENGINE.parent))} -Wl,-rpath,{shlex.quote(str(ENGINE.parent))} -lxgboost\n"
    )
    subprocess.run(
        [
            "R",
            "CMD",
            "INSTALL",
            "--no-configure",
            "--no-docs",
            "--no-help",
            "--no-html",
            "--no-multiarch",
            "-l",
            library,
            pkg,
        ],
        check=True,
    )
    binding = library / "xgboost/libs/xgboost.so"
    deps = subprocess.check_output(["ldd", binding], text=True)
    loaded = re.findall(r"libxgboost\.so => (.+?) \(", deps)
    if len(loaded) != 1 or not Path(loaded[0]).samefile(ENGINE):
        raise RuntimeError(deps)
    return binding


DRIVER = """
library(xgboost)
stopifnot(normalizePath(getLoadedDLLs()[["xgboost"]][["path"]]) == Sys.getenv("XGBLOOD_R_BINDING"))
tests <- as.data.frame(source("testthat.R", local=TRUE)$value)
cases <- tests[c("file", "test", "passed", "failed", "error", "skipped", "warning")]
stopifnot(nrow(cases) > 0, all(!cases$error & cases$failed == 0))
libraries <- c("testthat","Matrix","data.table","jsonlite","RhpcBLASctl",
               "DiagrammeR","DiagrammeRsvg","Ckmeans.1d.dp","ggplot2","vcd","titanic")
versions <- lapply(libraries, function(pkg) {
  if (requireNamespace(pkg, quietly=TRUE)) as.character(packageVersion(pkg)) else NULL
})
names(versions) <- libraries
jsonlite::write_json(list(R=R.version.string, libraries=versions, cases=cases),
                     Sys.getenv("XGBLOOD_R_REPORT"), auto_unbox=TRUE)
"""


def main():
    if sys.platform != "linux":
        raise SystemExit("The R verification target requires Linux and GNU ld")
    check_sources()
    binary_hash = sha(ENGINE)
    source_hash = source_sha()
    with tempfile.TemporaryDirectory(dir=ROOT / "build") as path:
        work = Path(path)
        library = work / "library"
        library.mkdir()
        binding = install(work, library)
        report = work / "tests.json"
        env = os.environ.copy()
        env.update(
            R_LIBS=os.pathsep.join([str(library), os.getenv("R_LIBS", "")]),
            XGBLOOD_R_REPORT=str(report),
            XGBLOOD_R_BINDING=str(binding),
            OMP_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
        )
        subprocess.run(
            ["Rscript", "-e", DRIVER], cwd=PACKAGE / "tests", env=env, check=True
        )
        data = json.loads(report.read_text())
        data.update(
            commit=REV,
            library_sha256=binary_hash,
            source_sha256=source_hash,
            binding_sha256=sha(binding),
            bridge_sha256=sha(BRIDGE),
        )
    if binary_hash != sha(ENGINE) or source_hash != source_sha():
        raise RuntimeError("Native engine changed during R verification")
    cases = data["cases"]
    skipped = sum(case["skipped"] for case in cases)
    data["counts"] = {
        "passed": len(cases) - skipped,
        "skipped": skipped,
        "failed": 0,
        "warnings": sum(case["warning"] for case in cases),
        "assertions": sum(case["passed"] for case in cases),
    }
    print(data["counts"])
    (ROOT / "evidence").mkdir(exist_ok=True)
    (ROOT / "evidence/r-linux.json").write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()
