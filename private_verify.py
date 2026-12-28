"""Compare the Linux private ABI GoogleTests against a separately linked upstream executable."""

import argparse
import json
import os
import re
import shlex
import subprocess
from pathlib import Path

from cpp_verify import ADDITIONAL_SUPPORT, SUPPORT, bridge, digest, output, run
from upstream import REPO, REV, ROOT, prepare

BUILD = ROOT / "build/private"
REFERENCE = ROOT / "evidence/cpp-reference-linux.json"
CANDIDATE = ROOT / "evidence/cpp-private-linux.json"

# Keep the host ABI dependencies visible in the report. In particular these contain
# upstream C++ containers, JSON, networking, and threading utilities.
HOST = (
    SUPPORT
    + ADDITIONAL_SUPPORT
    + [
        "tests/cpp/objective_helpers.cc",
        "src/common/param_array.cc",
        "src/common/quantile_loss_utils.cc",
        "src/common/numa_topo.cc",
        "src/common/timer.cc",
        "src/common/threadpool.cc",
        "src/common/version.cc",
        "src/common/cache_manager.cc",
        "src/collective/loop.cc",
        "src/collective/socket.cc",
    ]
)


def inventory(report):
    tests, suppressed = {}, []
    for suite in report["testsuites"]:
        for test in suite["testsuite"]:
            key = f"{suite['name']}.{test['name']}"
            if test["result"] == "SUPPRESSED":
                suppressed.append(key)
                continue
            if test["result"] != "COMPLETED" or test.get("failures"):
                raise RuntimeError(f"Unsuccessful upstream test {key}")
            if key in tests:
                raise RuntimeError(f"Duplicate GoogleTest name {key}")
            tests[key] = test["file"].split("tests/cpp/")[-1]
    assert len(tests) + len(suppressed) == report["tests"]
    return {
        "revision": REV,
        "passed": len(tests),
        "disabled": sorted(suppressed),
        "cases": dict(sorted(tests.items())),
    }


def save(path, record):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(record, indent=2) + "\n")


def execute(exe, tag, *, disabled=False):
    path = BUILD / (tag + ".json")
    path.unlink(missing_ok=True)
    env = os.environ.copy()
    args = [exe, "--gtest_output=json:" + str(path)]
    if disabled:
        args += ["--gtest_also_run_disabled_tests", "--gtest_filter=*DISABLED_*"]
    else:
        env["OMP_NUM_THREADS"] = "2"
    subprocess.run(args, env=env, cwd=BUILD, check=True)
    return inventory(json.loads(path.read_text()))


def configure(build, exhaustive):
    prepare()
    run(
        "git",
        "diff",
        "--exit-code",
        "HEAD",
        "--",
        "include",
        "src",
        "tests/cpp",
        ".gitmodules",
    )
    run("git", "submodule", "update", "--init", "--depth", "1", "dmlc-core")
    assert output("git", "-C", "dmlc-core", "rev-parse", "HEAD") == output(
        "git", "rev-parse", "HEAD:dmlc-core"
    )
    run("git", "-C", "dmlc-core", "diff", "--exit-code", "HEAD")
    run(
        "cmake",
        "-S",
        REPO,
        "-B",
        build,
        "-GNinja",
        "-DGOOGLE_TEST=ON",
        "-DCMAKE_BUILD_TYPE=Debug",
        "-DCMAKE_CXX_FLAGS_DEBUG=-g0 " + ("-O3" if exhaustive else "-O0"),
    )


def observe(lib, engine):
    """Instrument both C++ linkage paths into the same Blood archive for a separate test run."""
    declarations = re.findall(
        r"^extern (\w+) (xg[bn]_\w+)\((.*)\);$",
        (lib.parent / "xgb.h").read_text(),
        re.MULTILINE,
    )
    symbols = [name for _, name, _ in declarations]
    assert (
        len(symbols) == len(set(symbols))
        and "xgb_train" in symbols
        and "xgn_hist" in symbols
    )
    flags = ["-Wl,--wrap=" + name for name in symbols]
    generated = ['#include "xgb.h"', 'extern "C" {', "void xgblood_observe(unsigned);"]
    for i, (result, name, parameters) in enumerate(declarations):
        args = ", ".join(
            re.search(r"\w+$", param).group() for param in parameters.split(",")
        )
        generated.extend(
            [
                f"{result} __real_{name}({parameters});",
                f"{result} __wrap_{name}({parameters}) {{",
                f"  xgblood_observe({i});",
                f"  return __real_{name}({args});",
                "}",
            ]
        )
    wrapper = BUILD / "wrap.cc"
    wrapper.write_text("\n".join(generated + ["}"]))
    listener = BUILD / "observe.cc"
    template = (ROOT / "private_api/observe.cc.in").read_text()
    listener.write_text(
        template.replace("BLOOD_SYMBOLS", ", ".join(map(json.dumps, symbols)))
    )
    trace_lib = BUILD / lib.name
    cxx = os.environ.get("CXX", "g++")
    common = ["-std=c++17", "-fvisibility=hidden", "-I" + str(lib.parent)]
    run(
        cxx,
        *common,
        "-O3",
        "-shared",
        "-fPIC",
        "-Iinclude",
        ROOT / "native/abi.cpp",
        wrapper,
        *flags,
        engine,
        *shlex.split(output("pkg-config", "--cflags", "--libs", "json-c")),
        "-lm",
        "-pthread",
        "-o",
        trace_lib,
    )
    return trace_lib, [
        *common,
        wrapper,
        listener,
        *flags,
        "-Wl,--export-dynamic-symbol=xgblood_observe",
    ]


def compile_host(build, jobs, exhaustive, lib, *, extra_flags=()):
    wraps = bridge(BUILD)
    flags = [
        *extra_flags,
        "-std=c++17",
        "-fopenmp",
        "-fvisibility=hidden",
        "-ffunction-sections",
        "-fdata-sections",
        "-DDMLC_CORE_USE_CMAKE",
        "-DDMLC_LOG_CUSTOMIZE=1",
        "-I/usr/src/googletest/googlemock/include",
    ]
    for path in (
        REPO,
        REPO / "include",
        REPO / "dmlc-core/include",
        build / "dmlc-core/include",
        BUILD,
        lib.parent,
    ):
        flags.append("-I" + str(path))
    local = sorted((ROOT / "cpp").glob("*.cc")) + sorted(
        (ROOT / "private_api").glob("*.cc")
    )
    sources = [REPO / path for path in HOST] + local
    command = shlex.join([os.environ.get("CXX", "g++"), *flags])
    ninja = [
        "rule compile",
        f"  command = {command} $opt -MMD -MF $out.d -c $in -o $out",
        "  depfile = $out.d",
        "  deps = gcc",
    ]
    objects = []
    for i, src in enumerate(sources):
        name = f"support-{i}-{src.stem}.o"
        ninja.append(f"build {name}: compile {str(src).replace(' ', '$ ')}")
        if exhaustive and src.name in {"json.cc", "charconv.cc"}:
            ninja.append("  opt = -O3")
        objects.append(BUILD / name)
    (BUILD / "host.ninja").write_text("\n".join(ninja) + "\n")
    run("ninja", "-C", BUILD, "-f", "host.ninja", "-j", str(jobs))
    return wraps, objects, local


def candidate(build, jobs, exhaustive=False, trace=False):
    lib = ROOT / "build/native/libxgboost.so"
    engine = lib.parent / "libengine.a"
    subprocess.run(["make", "native"], cwd=ROOT, check=True)
    targets = output("ninja", "-C", build, "-t", "targets", "all")
    objects = {}
    for obj, name in re.findall(
        r"^(CMakeFiles/testxgboost.dir/tests/cpp/(?:.*/)?test_(\w+)\.cc\.o):",
        targets,
        re.MULTILINE,
    ):
        if name in objects:
            raise RuntimeError(f"Ambiguous source test_{name}.cc")
        objects[name] = obj
    ref = json.loads(REFERENCE.read_text())
    if ref["revision"] != REV:
        raise RuntimeError("Reference build mismatch")
    names = {"json", "main"} if exhaustive else set(objects)
    if not names <= objects.keys():
        raise ValueError(f"Unknown CPU tests {names - objects.keys()}")
    units = [objects[name] for name in sorted(names)]
    dep = "dmlc-core/libdmlc.a"
    run("ninja", "-C", build, "-j", str(jobs), dep, *units)
    wraps, objects, local = compile_host(build, jobs, exhaustive, lib)
    if trace:
        lib, extra = observe(lib, engine)
        wraps.extend(extra)
        (BUILD / "calls.tsv").unlink(missing_ok=True)
    exe = BUILD / ("test-observed" if trace else "test-blood")
    run(
        os.environ.get("CXX", "g++"),
        *(build / unit for unit in units),
        *objects,
        *wraps,
        "-fopenmp",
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
    libs = re.findall(r"(/\S*/libxgboost\.so[.\d]*) ", output("ldd", exe))
    if [Path(path).resolve() for path in libs] != [lib.resolve()]:
        raise RuntimeError(f"Unexpected XGBoost runtime {libs}")
    if exhaustive:
        result = execute(exe, "exhaustive", disabled=True)
        if sorted(result["cases"]) != ref["disabled"]:
            raise RuntimeError("Expected every disabled upstream test")
        result.update(
            library_sha256=digest(lib), executable_sha256=digest(exe), host_support=HOST
        )
        save(ROOT / "evidence/cpp-exhaustive-linux.json", result)
        return
    result = execute(exe, "candidate")
    unexpected = result["cases"].keys() - ref["cases"].keys()
    missing = ref["cases"].keys() - result["cases"].keys()
    if (
        missing
        or result["disabled"] != ref["disabled"]
        or result["cases"] != ref["cases"]
    ):
        raise RuntimeError("Upstream and candidate GoogleTest inventories differ")
    if unexpected:
        raise RuntimeError(f"Unexpected test names {unexpected}")
    result.update(
        reference_passed=ref["passed"],
        missing=sorted(missing),
        host_support=HOST,
        test_sources=sorted(names),
        library_sha256=digest(lib),
        engine_sha256=digest(engine),
        executable_sha256=digest(exe),
        adapter_sha256={str(src.relative_to(ROOT)): digest(src) for src in local},
    )
    if trace:
        calls = {}
        for line in (BUILD / "calls.tsv").read_text().splitlines():
            name, *symbols = line.split("\t")
            if name in calls:
                raise RuntimeError("Duplicate test observation " + name)
            calls[name] = symbols
        assert calls.keys() == ref["cases"].keys() and any(calls.values())
        result["blood_entry_points"] = calls
        result["tests_entering_blood"] = sum(
            bool(symbols) for symbols in calls.values()
        )
        save(ROOT / "evidence/cpp-observed-linux.json", result)
        print(
            result["tests_entering_blood"], "tests entered Blood in the parent process"
        )
    else:
        save(CANDIDATE, result)
    print(
        f"{result['passed']} passed, {len(missing)} absent, {len(result['disabled'])} disabled"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--observe", action="store_true", help="Record which tests enter Blood"
    )
    mode.add_argument("--reference", action="store_true")
    mode.add_argument(
        "--exhaustive",
        action="store_true",
        help="Separately run the disabled exhaustive JSON float round-trip test",
    )
    parser.add_argument("--build", type=Path, default=BUILD / "cmake")
    parser.add_argument("-j", type=int, default=3)
    args = parser.parse_args()
    build = args.build.resolve()
    BUILD.mkdir(parents=True, exist_ok=True)
    configure(build, args.exhaustive)
    if args.reference:
        run("ninja", "-C", build, "-j", str(args.j), "testxgboost")
        save(REFERENCE, execute(build / "testxgboost", "upstream"))
    else:
        candidate(build, args.j, args.exhaustive, args.observe)


if __name__ == "__main__":
    main()
