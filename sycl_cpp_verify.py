"""Run the pinned DPC++ plugin suite with the private Blood bridge on Linux."""

import argparse
import json
import re
import subprocess
from pathlib import Path

import private_verify as cpu
from cpp_verify import digest, output, run
from upstream import REPO, REV, ROOT, prepare

OUT = ROOT / "evidence"
WORK = ROOT / "build/private-sycl"


def reference_inventory(report):
    cases, failed, disabled = {}, {}, []
    for suite in report["testsuites"]:
        for case in suite["testsuite"]:
            name = suite["name"] + "." + case["name"]
            if case["result"] == "SUPPRESSED":
                disabled.append(name)
                continue
            if case["result"] != "COMPLETED" or name in cases:
                raise RuntimeError("Unexpected reference result " + name)
            cases[name] = case["file"].split("tests/cpp/")[-1]
            if case.get("failures"):
                failed[name] = [item["failure"] for item in case["failures"]]
    assert len(cases) + len(disabled) == report["tests"]
    assert len(failed) == report["failures"]
    return {
        "revision": REV,
        "passed": len(cases) - len(failed),
        "cases": dict(sorted(cases.items())),
        "failed": failed,
        "disabled": sorted(disabled),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", action="store_true")
    parser.add_argument("--build", type=Path, default=WORK / "cmake")
    parser.add_argument("-j", type=int, default=4)
    args = parser.parse_args()
    prepare()
    build = args.build.resolve()
    WORK.mkdir(parents=True, exist_ok=True)
    cpu.BUILD = WORK
    run(
        "git",
        "diff",
        "--exit-code",
        "HEAD",
        "--",
        "include",
        "src",
        "plugin",
        "tests/cpp",
    )
    run("git", "submodule", "update", "--init", "--depth", "1", "dmlc-core")
    run(
        "cmake",
        "-S",
        REPO,
        "-B",
        build,
        "-GNinja",
        "-DGOOGLE_TEST=ON",
        "-DPLUGIN_SYCL=ON",
        "-DCMAKE_CXX_COMPILER=g++",
        "-DCMAKE_C_COMPILER=gcc",
        "-DCMAKE_BUILD_TYPE=Debug",
        "-DCMAKE_CXX_FLAGS_DEBUG=-g0 -O0",
    )
    reference = OUT / "sycl-cpp-reference.json"
    if args.reference:
        run("ninja", "-C", build, "-j", str(args.j), "testxgboost")
        raw = WORK / "reference.json"
        raw.unlink(missing_ok=True)
        status = subprocess.run(
            [build / "testxgboost", "--gtest_output=json:" + str(raw)],
            cwd=build,
            check=False,
        )
        result = reference_inventory(json.loads(raw.read_text()))
        assert status.returncode == int(bool(result["failed"]))
        result["executable_sha256"] = digest(build / "testxgboost")
        cpu.save(reference, result)
        return
    lib = ROOT / "build/native/libxgboost.so"
    engine = WORK / "libengine.a"
    subprocess.run(
        [
            "make",
            "-f",
            "sycl/private/Makefile",
            "native",
            "build/private-sycl/libengine.a",
        ],
        cwd=ROOT,
        check=True,
    )
    cpu.HOST = [*cpu.HOST, "src/common/linalg_op.cc", "src/common/optional_weight.cc"]
    host = cpu.compile_host(
        build,
        args.j,
        False,
        lib,
        extra_flags=["-DXGBOOST_USE_SYCL=1", "-fmerge-constants"],
    )
    wraps, objects, sources = host
    targets = output("ninja", "-C", build, "-t", "targets", "all")
    tests = re.findall(
        r"^((?:CMakeFiles/testxgboost|tests/cpp/CMakeFiles/plugin_sycl_test)\.dir/.*\.cc\.o):",
        targets,
        re.MULTILINE,
    )
    tests = [t for t in tests if "/test_" in t]
    assert any("test_sycl_" in t for t in tests)
    dep = "dmlc-core/libdmlc.a"
    run("ninja", "-C", build, "-j", str(args.j), dep, *tests)
    exe = WORK / "test-blood"
    adapters = sorted((ROOT / "sycl/private").glob("*.cc"))
    for src in adapters:
        run(
            "icpx",
            "-std=c++17",
            "-fsycl",
            "-fPIC",
            "-I.",
            "-Iinclude",
            "-Idmlc-core/include",
            "-I" + str(WORK),
            "-c",
            src,
            "-o",
            WORK / (src.stem + ".o"),
        )
    run(
        "icpx",
        "-fsycl",
        *(build / p for p in tests),
        *objects,
        *(WORK / (s.stem + ".o") for s in adapters),
        *wraps,
        "-liomp5",
        "-lgomp",
        "-Wl,--gc-sections",
        "-lgmock",
        "-lgtest",
        "-pthread",
        build / dep,
        engine,
        lib,
        "-o",
        exe,
    )
    result = cpu.execute(exe, "candidate")
    expected = json.loads(reference.read_text())
    assert result["revision"] == expected["revision"] == REV
    assert (
        result["cases"] == expected["cases"]
        and result["disabled"] == expected["disabled"]
    )
    result.update(
        device_support=[],
        host_support=cpu.HOST,
        library_sha256=digest(lib),
        executable_sha256=digest(exe),
        engine_sha256=digest(engine),
        adapter_sha256={
            str(p.relative_to(ROOT)): digest(p)
            for p in [
                *sources,
                *adapters,
                *sorted((ROOT / "sycl/private").glob("*.blood")),
            ]
        },
    )
    cpu.save(OUT / "sycl-cpp.json", result)


if __name__ == "__main__":
    main()
