"""Linux GoogleTest runner for upstream C API tests that keep engine handles opaque."""

import argparse
import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from upstream import REPO, REV, ROOT

# The other cases inspect private handles/config state or only test C++ argument helpers.
PUBLIC = {
    "Version",
    "XGDMatrixCreateFromCSR",
    "CatchDMLCError",
    "DMatrixSetFeatureName",
    "BuildInfo",
    "PredictReuseProxy",
}
ERROR_HELPER = {"NullPtr", "Exception"}  # Also call the C++ XGBAPISetLastError.
CASES = PUBLIC | ERROR_HELPER


def prepare_dmlc(build):
    """Build the pinned dependency out of tree. System dmlc has a different Stream ABI."""
    dep, out = build / "dmlc-core", build / "dmlc-build"
    rev = subprocess.check_output(
        ["git", "rev-parse", "HEAD:dmlc-core"], cwd=REPO, text=True
    ).strip()
    if not (dep / ".git").exists():
        url = subprocess.check_output(
            ["git", "config", "-f", ".gitmodules", "--get", "submodule.dmlc-core.url"],
            cwd=REPO,
            text=True,
        ).strip()
        subprocess.run(["git", "init", "-q", dep], check=True)
        subprocess.run(["git", "fetch", "--depth=1", url, rev], cwd=dep, check=True)
        subprocess.run(["git", "checkout", "-q", "--detach", rev], cwd=dep, check=True)
    if (
        subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=dep, text=True
        ).strip()
        != rev
    ):
        raise RuntimeError("Unexpected dmlc-core revision")
    subprocess.run(["git", "diff", "--exit-code", "HEAD"], cwd=dep, check=True)
    subprocess.run(["cmake", "-S", dep, "-B", out, "-DUSE_OPENMP=OFF"], check=True)
    subprocess.run(["cmake", "--build", out, "--target", "dmlc"], check=True)
    return [
        "-DDMLC_CORE_USE_CMAKE",
        "-I" + str(dep / "include"),
        "-I" + str(out / "include"),
        out / "libdmlc.a",
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--upstream", action="store_true", help="link the reference wheel"
    )
    args = parser.parse_args()
    engine = "upstream" if args.upstream else "blood"
    build = ROOT / "build/native-public" / engine
    build.mkdir(parents=True, exist_ok=True)
    report = build / "gtest.json"
    summary = build / "summary.json"
    report.unlink(missing_ok=True)
    summary.unlink(missing_ok=True)
    if args.upstream:
        lib = (
            Path(importlib.util.find_spec("xgboost").origin).parent
            / "lib/libxgboost.so"
        )
    else:
        lib = ROOT / "build/native/libxgboost.so"
    lib = lib.resolve(strict=True)
    rev = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=REPO, text=True
    ).strip()
    if rev != REV:
        raise RuntimeError(f"Expected {REV}, got {rev}")
    subprocess.run(
        [
            "git",
            "diff",
            "--exit-code",
            "HEAD",
            "--",
            "tests/cpp",
            "include",
            "src",
            ".gitmodules",
        ],
        cwd=REPO,
        check=True,
    )

    source = REPO / "tests/cpp/c_api/test_c_api.cc"
    text = source.read_text()
    blocks = {
        m[1]: m[0]
        for m in re.finditer(
            r"^TEST\(CAPI, (\w+)\) \{.*?^\}$", text, re.MULTILINE | re.DOTALL
        )
    }
    if not CASES <= set(blocks) or len(blocks) != text.count("TEST(CAPI, "):
        raise RuntimeError("Unexpected test inventory")
    bodies = "\n\n".join(block for name, block in blocks.items() if name in CASES)
    unit = build / "public.cc"
    helper = text[
        text.index("int TestExceptionCatching()") : text.index("TEST(CAPI, Exception)")
    ]
    unit.write_text(
        text[: text.index("TEST(CAPI, ")]
        + "namespace xgboost {\n"
        + helper
        + bodies
        + "\n}\n"
    )

    # Compile only the upstream test data and JSON utilities. Drop unused helper
    # functions so their private C++ engine dependencies cannot satisfy C API calls.
    exe = build / "public"
    support = [
        "tests/cpp/helpers.cc",
        "src/common/host_device_vector.cc",
        "src/data/array_interface.cc",
        "src/common/json.cc",
        "src/common/charconv.cc",
        "src/common/common.cc",
    ]
    alias = build / "libxgboost.so.3"
    alias.unlink(missing_ok=True)
    alias.symlink_to(lib)
    dmlc = prepare_dmlc(build.parent)
    subprocess.run(
        [
            os.environ.get("CXX", "g++"),
            "-std=c++17",
            "-ffunction-sections",
            "-fdata-sections",
            "-fvisibility=hidden",
            "-Iinclude",
            "-I/usr/src/googletest/googlemock/include",
            "-I" + str(source.parent),
            unit,
            *support,
            *dmlc,
            "-Wl,--gc-sections",
            lib,
            "-Wl,-rpath," + str(build),
            "-lgtest_main",
            "-lgtest",
            "-pthread",
            "-o",
            exe,
        ],
        cwd=REPO,
        check=True,
    )
    imports = subprocess.check_output(["nm", "-DC", "--undefined-only", exe], text=True)
    symbols = set(re.findall(r"\b(XG\w+)\(", bodies))
    if "xgboost::" in imports or symbols != set(re.findall(r"\bU (XG\w+)", imports)):
        raise RuntimeError(f"Unexpected engine imports:\n{imports}")
    env = dict(os.environ, OMP_NUM_THREADS="1")
    if args.upstream:
        env["LD_LIBRARY_PATH"] = os.pathsep.join(
            map(str, lib.parents[2].glob("xgboost*.libs"))
        )
    deps = subprocess.check_output(["ldd", exe], text=True, env=env)
    loaded = re.findall(r"(/\S*/libxgboost\.so[.\d]*) ", deps)
    if [Path(p).resolve() for p in loaded] != [lib]:
        raise RuntimeError(deps)

    subprocess.run(
        [exe, "--gtest_output=json:" + str(report)], cwd=build, env=env, check=True
    )
    tests = json.loads(report.read_text())["testsuites"][0]["testsuite"]
    if {t["name"] for t in tests if t["result"] == "COMPLETED"} != CASES:
        raise RuntimeError("Incomplete GoogleTest run")
    result = {
        "revision": rev,
        "engine": engine,
        "library_sha256": hashlib.sha256(lib.read_bytes()).hexdigest(),
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "passed": sorted(CASES),
        "uses_cpp_error_helper": sorted(ERROR_HELPER),
        "excluded": sorted(set(blocks) - CASES),
        "imports": sorted(symbols),
    }
    summary.write_text(json.dumps(result, indent=2) + "\n")
    other = "blood" if args.upstream else "upstream"
    previous = build.parent / other / "summary.json"
    if previous.exists():
        pair = {engine: result, other: json.loads(previous.read_text())}
        if all(pair[other][key] == result[key] for key in ("revision", "passed", "source_sha256", "excluded")):
            report_path = ROOT / "evidence/native-public-linux.json"
            report_path.parent.mkdir(exist_ok=True)
            report_path.write_text(json.dumps(pair, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
