"""Compile pinned C API, Learner and DMatrix GoogleTest suites against the Blood library on Linux."""

import argparse
import hashlib
import json
import os
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from native.public_tests import prepare_dmlc
from upstream import REPO, REV, ROOT

SUPPORT = [
    "tests/cpp/helpers.cc",
    "src/common/host_device_vector.cc",
    "src/data/array_interface.cc",
    "src/common/json.cc",
    "src/common/charconv.cc",
    "src/common/common.cc",
    "src/common/io.cc",
    "src/common/error_msg.cc",
    "src/common/threading_utils.cc",
    "src/context.cc",
    "src/logging.cc",
]


ADDITIONAL_SUPPORT = [
    "tests/cpp/filesystem.cc",
    "src/global_config.cc",
    "src/common/cuda_rt_utils.cc",
    "src/collective/result.cc",
]


def run(*args):
    subprocess.run(args, cwd=REPO, check=True)


def output(*args):
    return subprocess.check_output(args, cwd=REPO, text=True)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def bridge(build):
    """Generate type-preserving ld wrappers from the pinned C API declarations."""
    header = (REPO / "include/xgboost/c_api.h").read_text()
    header = re.sub(r"//[^\n]*", "", header)
    real, wrappers, flags = (
        [],
        [],
        [
            "-Wl,--wrap=XGBSetGlobalConfig",
            "-Wl,--wrap=XGTrackerWorkerArgs",
            "-Wl,--wrap=XGTrackerFree",
        ],
    )
    for name, args in re.findall(r"XGB_DLL int (\w+)\(([^;]*)\);", header):
        if not re.search(r"(DMatrix|Booster)Handle", args):
            continue
        flags.append("-Wl,--wrap=" + name)
        real.append(f'extern "C" decltype({name}) __real_{name};')
        if name in (
            "XGDMatrixFree",
            "XGBoosterFree",
            "XGBoosterSaveModel",
            "XGBoosterSaveModelToBuffer",
        ):
            continue
        call, adopt = [], ""
        for param in args.split(","):
            var = re.search(r"(\w+)(?:\[\])?\s*$", param)[1]
            if "DMatrixHandle" in param or var == "ref":
                if var == "out":
                    proxy = "true" if name == "XGProxyDMatrixCreate" else "false"
                    adopt = f"*out = new Mat(AdoptMatrix(*out, {proxy}));"
                elif "[]" in param:
                    var = "Matrices(dmats, len).data()"
                else:
                    var = f"Matrix({var})"
            elif "BoosterHandle" in param:
                if var == "out":
                    adopt = "*out = AdoptBooster(*out);"
                else:
                    var = f"Booster({var})"
            call.append(var)
        wrappers.append(f"""extern "C" int __wrap_{name}({args}) {{
  return Guard([&] {{
    auto rc = __real_{name}({", ".join(call)});
    {f"if (rc == 0) {adopt}" if adopt else ""}
    return rc;
  }});
}}
static_assert(std::is_same_v<decltype(__wrap_{name}), decltype({name})>);""")
    (build / "real.h").write_text("\n".join(real) + "\n")
    (build / "forward.inc").write_text("\n".join(wrappers) + "\n")
    return flags


def worker_probe(exe):
    """Start a tracker and independent worker processes, with no inherited tracker registry."""
    with subprocess.Popen([exe], stdout=subprocess.PIPE, text=True) as tracker:
        try:
            config = tracker.stdout.readline()
            if not config:
                raise RuntimeError("No tracker configuration")

            def exchange(task):
                result = subprocess.run(
                    [exe, str(task)],
                    input=config,
                    text=True,
                    stdout=subprocess.PIPE,
                    check=True,
                    timeout=15,
                )
                rank, *received = map(int, result.stdout.split())
                return rank, received

            with ThreadPoolExecutor(3) as pool:
                messages = dict(pool.map(exchange, range(3)))
            if tracker.wait(timeout=12) or messages != {
                i: list(range(3)) for i in range(3)
            }:
                raise RuntimeError(f"Worker exchange failed {messages}")
            return messages
        finally:
            if tracker.poll() is None:
                tracker.kill()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--worker-probe",
        action="store_true",
        help="Exercise peer channels in separate processes",
    )
    probe = parser.parse_args().worker_probe
    if output("git", "rev-parse", "HEAD").strip() != REV:
        raise RuntimeError(f"Expected XGBoost revision {REV}")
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
    build = ROOT / ("build/cpp-workers" if probe else "build/cpp")
    build.mkdir(exist_ok=True, parents=True)
    lib = (ROOT / "build/native/libxgboost.so").resolve(strict=True)
    dep = prepare_dmlc(ROOT / "build/native-public")
    tests = REPO / "tests/cpp"
    sources = sorted((tests / "data").glob("test_*.cc")) + [
        tests / src
        for src in (
            "c_api/test_c_api.cc",
            "test_learner.cc",
            "common/test_column_matrix.cc",
            "test_serialization.cc",
            "test_multi_target.cc",
            "common/test_hist_util.cc",
            "tree/hist/test_histogram.cc",
        )
    ]
    support = (
        SUPPORT
        + ADDITIONAL_SUPPORT
        + [
            "src/common/timer.cc",
            "src/common/threadpool.cc",
            "src/common/cache_manager.cc",
            "src/collective/loop.cc",
            "src/collective/socket.cc",
        ]
    )
    wrap = bridge(build)
    compiler = os.environ.get("CXX", "g++")
    flags = [
        "-std=c++17",
        "-ffunction-sections",
        "-fdata-sections",
        "-fvisibility=hidden",
        "-I.",
        "-Iinclude",
        "-I" + str(build),
        "-I" + str(lib.parent),
        "-I/usr/src/googletest/googlemock/include",
        *dep[:-1],
    ]
    local = sorted((ROOT / "cpp").glob("*.cc")) + [
        ROOT / "private_api/quantile.cc",
        ROOT / "private_api/comm.cc",
        ROOT / "private_api/tree_store.cc",
    ]
    if probe:
        sources = []
        support = [path for path in support if path.startswith("src/")]
        local = [
            ROOT / p
            for p in (
                "cpp/worker_probe.cxx",
                "cpp/collective.cc",
                "private_api/peer.cc",
                "private_api/comm.cc",
            )
        ]
    units = [*sources, *(REPO / s for s in support), *local]

    def compile_unit(src):
        obj = build / (src.stem + ".o")
        run(compiler, *flags, "-c", src, "-o", obj)
        return obj

    with ThreadPoolExecutor(max_workers=5) as pool:
        objects = list(pool.map(compile_unit, units))
    exe, report, summary = build / "tests", build / "gtest.json", build / "summary.json"
    for path in (exe, report, summary):
        path.unlink(missing_ok=True)
    run(
        compiler,
        *objects,
        *wrap,
        dep[-1],
        "-Wl,--gc-sections",
        lib,
        *([] if probe else ["-lgtest_main", "-lgmock", "-lgtest"]),
        "-pthread",
        "-o",
        exe,
    )
    deps = output("ldd", exe)
    loaded = re.findall(r"(/\S*/libxgboost\.so[.\d]*) ", deps)
    if [Path(p).resolve() for p in loaded] != [lib]:
        raise RuntimeError(deps)
    imported = output("nm", "-DC", "--undefined-only", exe)
    symbols = sorted(set(re.findall(r"\bU ((?:XG\w+|xg[bn]_\w+))", imported)))
    required = "XGCommunicatorBroadcast" if probe else "XGBoosterUpdateOneIter"
    if "xgboost::" in imported or required not in symbols:
        raise RuntimeError(f"Unexpected engine imports:\n{imported}")

    if probe:
        result = {
            "revision": REV,
            "platform": "linux-cpu",
            "command": "python cpp_verify.py --worker-probe",
            "received": worker_probe(exe),
            "library_sha256": digest(lib),
            "support": support,
            "source_sha256": {
                str(src.relative_to(ROOT)): digest(src)
                for src in [Path(__file__).resolve(), *local]
            },
        }
        summary.write_text(json.dumps(result, indent=2) + "\n")
        print(f"All three workers verified TCP exchanges. Report at {summary}")
        return
    env = {k: v for k, v in os.environ.items() if not k.startswith("GTEST_")}
    env["OMP_NUM_THREADS"] = "1"
    listing = subprocess.check_output(
        [exe, "--gtest_list_tests"], cwd=build, env=env, text=True
    )
    expected = set()
    for line in listing.splitlines():
        item = line.partition("#")[0].strip()
        if item.endswith("."):
            group = item
        elif line.startswith("  ") and item:
            expected.add(group + item)

    subprocess.run(
        [exe, "--gtest_output=json:" + str(report)], cwd=build, env=env, check=True
    )
    results = json.loads(report.read_text())
    passed = {
        suite["name"] + "." + t["name"]
        for suite in results["testsuites"]
        for t in suite["testsuite"]
        if t["result"] == "COMPLETED" and not t.get("failures")
    }
    if not expected or passed != expected or len(passed) != results["tests"]:
        raise RuntimeError(f"Incomplete GoogleTest run: {sorted(expected - passed)}")
    declared = {
        f"{a}.{b}"
        for unit in sources
        for a, b in re.findall(
            r"^TEST(?:_F)?\((\w+), (\w+)\)", unit.read_text(), re.MULTILINE
        )
    }
    cuda = {
        f"{a}.{b}"
        for unit in sources
        for region in re.findall(
            r"^#if defined\(XGBOOST_USE_CUDA\).*?^#endif",
            unit.read_text(),
            re.MULTILINE | re.DOTALL,
        )
        for a, b in re.findall(r"^TEST(?:_F)?\((\w+), (\w+)\)", region, re.MULTILINE)
    }
    if declared - passed != cuda:
        raise RuntimeError(f"Unexpected excluded tests: {sorted(declared - passed)}")
    result = {
        "revision": REV,
        "engine": "blood",
        "platform": "linux-cpu",
        "library_sha256": digest(lib),
        "tests": {str(src.relative_to(REPO)): digest(src) for src in sources},
        "bridge": {
            str(src.relative_to(ROOT)): digest(src)
            for src in [Path(__file__).resolve(), *local, *(ROOT / "cpp").glob("*.h")]
        },
        "support": support,
        "imports": symbols,
        "passed": sorted(passed),
        "excluded": sorted(declared - passed),
    }
    summary.write_text(json.dumps(result, indent=2) + "\n")
    print(f"{len(passed)} CPU tests passed. Report at {summary}")


if __name__ == "__main__":
    main()
