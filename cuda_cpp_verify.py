"""Build unchanged CUDA GoogleTests and compare their registration and results on Blood."""

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

from cpp_verify import bridge, digest, output, run
from private_verify import HOST, save
from upstream import REPO, REV, ROOT, prepare

BUILD = ROOT / "build/cuda-private"
REFERENCE = ROOT / "evidence/cuda-cpp-reference.json"
CANDIDATE = ROOT / "evidence/cuda-cpp.json"

# ABI support pulled from the same pinned build as the GoogleTests. Never link the
# reference booster, objective, updater, prediction, learner, or C API translation units.
DEVICE = [
    "tests/cpp/helpers.cu",
    "src/context.cu",
    "src/common/common.cu",
    "src/common/device_helpers.cu",
    "src/common/device_vector.cu",
    "src/common/host_device_vector.cu",
    "src/common/resource.cu",
    "src/data/array_interface.cu",
    "src/data/device_adapter.cu",
    "src/data/cat_container.cc",
    "src/data/cat_container.cu",
    "src/data/ellpack_page.cu",
    "src/data/ellpack_page_raw_format.cu",
    "src/data/ellpack_page_source.cu",
    "src/data/gradient_index.cu",
    "src/data/data.cu",
    "src/data/simple_dmatrix.cu",
    "src/data/proxy_dmatrix.cu",
    "src/common/cuda_dr_utils.cc",
    "src/common/hist_util.cu",
    "src/common/quantile.cu",
    "src/common/linalg_op.cc",
    "src/common/ranking_utils.cu",
    "src/common/random.cu",
    "src/data/batch_utils.cc",
    "src/data/sparse_page_source.cu",
    "src/data/iterative_dmatrix.cu",
    "src/data/quantile_dmatrix.cu",
    "src/data/metainfo.cu",
    "src/data/sparse_page_dmatrix.cu",
    "src/data/extmem_quantile_dmatrix.cu",
]


NCCL_SUPPORT = [
    "src/common/cuda_stream.cc",
    "src/collective/nccl_stub.cc",
    "src/collective/comm.cu",
    "src/collective/coll.cu",
]


def configure(path, arch, jobs, nccl):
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
        path,
        "-GNinja",
        "-DGOOGLE_TEST=ON",
        "-DUSE_CUDA=ON",
        "-DUSE_NCCL=" + ("ON" if nccl else "OFF"),
        "-DBUILD_WITH_SHARED_NCCL=" + ("ON" if nccl else "OFF"),
        "-DCMAKE_CUDA_ARCHITECTURES=" + arch,
        "-DCMAKE_BUILD_TYPE=Debug",
        "-DCMAKE_CXX_FLAGS_DEBUG=-g0 -O0",
        "-DCMAKE_CUDA_FLAGS_DEBUG=-O0",
        "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON",
    )
    run("ninja", "-C", path, "-j", str(jobs), "testxgboost")


def private_kernels():
    from cuda.compile import build

    src = ROOT / "cuda/private/kernels"
    host = ROOT / "cuda/private/host"
    archive, header, code = (
        BUILD / f"private-kernels.{suffix}" for suffix in ("so", "h", "inc")
    )
    default = Path.home() / ".blood/bin/blood"
    compiler = os.environ.get("BLOOD", str(default) if default.exists() else "blood")
    sources = [*src.glob("?*.blood"), ROOT / "cuda/compile.py", Path(__file__)]
    if not code.exists() or any(
        p.stat().st_mtime_ns > code.stat().st_mtime_ns for p in sources
    ):
        ptx = build(
            src,
            compiler,
            (
                "row_ids",
                "gradient_mass",
                "mass_reduce",
                "quantise",
                "leaf_sum",
                "leaf_weight",
                "build_bins",
                "subtract_bins",
                "row_energy",
                "sample_fixed",
                "sample_float",
                "projected_weight",
                "feature_scan",
                "class_bins",
                "active_groups",
                "active_features",
            ),
        )
        content = 'R"PTX(' + ptx + ')PTX"\n'
        if not code.exists() or content != code.read_text():
            code.write_text(content)
    newest = max(p.stat().st_mtime_ns for p in host.glob("?*.blood"))
    if any(not p.exists() or p.stat().st_mtime_ns < newest for p in (archive, header)):
        subprocess.run(
            [
                compiler,
                "build",
                "xgprivate",
                "--release",
                "--opt",
                "3",
                "--emit",
                "cdylib",
                "--emit-header",
                header,
                "-o",
                archive,
            ],
            cwd=host,
            check=True,
        )
    return archive


def adapters(path, jobs):
    lib = ROOT / "build/cuda/libxgboost.so"
    engine = lib.parent / "libengine.a"
    subprocess.run(
        ["make", "-f", "cuda/Makefile", "native-cuda", "PYTHON=" + sys.executable],
        cwd=ROOT,
        check=True,
    )
    kernels = private_kernels()
    commands = json.loads((path / "compile_commands.json").read_text())
    source = {Path(c["file"]).relative_to(REPO).as_posix(): c for c in commands}
    generated = [BUILD / "real.h", BUILD / "forward.inc"]
    previous = [
        (p, p.read_bytes(), p.stat().st_mtime_ns) for p in generated if p.exists()
    ]
    wraps = bridge(BUILD)
    forward = (BUILD / "forward.inc").read_text()
    for kind, setter in [
        ("ArrayInterface", "SetCudaArray"),
        ("Columnar", "SetCudaColumnar"),
    ]:
        call = (
            f"auto rc = __real_XGProxyDMatrixSetDataCuda{kind}(Matrix(handle), data);"
        )
        assert forward.count(call) == 1
        forward = forward.replace(
            call, call + f"\n    if (!rc) data::MakeProxy(handle)->{setter}(data);"
        )
    (BUILD / "forward.inc").write_text(forward)
    for p, contents, stamp in previous:
        if p.read_bytes() == contents:
            os.utime(p, ns=(stamp, stamp))
    flags = shlex.split(source["tests/cpp/test_main.cc"]["command"])
    flags = flags[: flags.index("-o")] + [
        "-fvisibility=hidden",
        "-ffunction-sections",
        "-fdata-sections",
    ]
    for p in (REPO, BUILD, lib.parent, "/usr/src/googletest/googlemock/include"):
        flags.append("-I" + str(p))
    local = sorted(
        p
        for d in ("cpp", "private_api", "cuda/private")
        for p in (ROOT / d).glob("*.cc")
        if p.name != "categories.cc"
    )
    cuda = shlex.split(source["tests/cpp/helpers.cu"]["command"])
    cuda = cuda[: cuda.index("-c")] + ["-I" + str(REPO), "-I" + str(BUILD)]
    local += sorted(
        p
        for p in (ROOT / "cuda/private").glob("*.cu")
        if p.name != "nccl.cu" or "-DXGBOOST_USE_NCCL=1" in flags
    )
    ninja = [
        "rule cuda",
        f"  command = {shlex.join(cuda)} -MMD -MF $out.d -c $in -o $out",
        "  depfile = $out.d",
        "  deps = gcc",
        "rule compile",
        f"  command = {shlex.join(flags)} -MMD -MF $out.d -c $in -o $out",
        "  depfile = $out.d",
        "  deps = gcc",
    ]
    objects = []
    for src in local:
        name = src.parent.name + "-" + src.stem + ".o"
        rule = "cuda" if src.suffix == ".cu" else "compile"
        ninja.append(f"build {name}: {rule} {str(src).replace(' ', '$ ')}")
        objects.append(BUILD / name)
    (BUILD / "host.ninja").write_text("\n".join(ninja) + "\n")
    run("ninja", "-C", BUILD, "-f", "host.ninja", "-j", str(jobs))
    return lib, engine, source, wraps, local, objects + [kernels]


def link(path, jobs):
    lib, engine, source, wraps, local, objects = adapters(path, jobs)
    tests = sorted(
        k
        for k in source
        if k.startswith("tests/cpp/") and Path(k).name.startswith("test_")
    )
    transport = NCCL_SUPPORT if any(p.name == "nccl.cu" for p in local) else []
    support = list(dict.fromkeys(HOST + DEVICE + transport))
    pinned = [path / source[k]["output"] for k in tests + support]
    exe = BUILD / "test-blood"
    link = shlex.split(
        output("ninja", "-C", path, "-t", "commands", "testxgboost").splitlines()[-1]
    )
    libs = link[link.index("-o") + 2 : link.index("&&", link.index("-o"))]
    libs = [str(path / a) if a == "dmlc-core/libdmlc.a" else a for a in libs]
    ld = ["-fuse-ld=lld"] if shutil.which("ld.lld") else []
    run(
        os.environ.get("CXX", "g++"),
        *ld,
        *pinned,
        *objects,
        *wraps,
        "-fopenmp",
        "-Wl,--gc-sections",
        engine,
        lib,
        *libs,
        "-o",
        exe,
    )
    assert str(lib) in output("ldd", exe)
    return exe, {
        "test_sources": tests,
        "host_support": HOST,
        "device_support": DEVICE + transport,
        "upstream_internal_kernels": [s for s in support if "/gpu_hist/" in s],
        "library_sha256": digest(lib),
        "engine_sha256": digest(engine),
        "executable_sha256": digest(exe),
        "private_ptx_sha256": digest(BUILD / "private-kernels.inc"),
        "private_host_sha256": digest(BUILD / "private-kernels.so"),
        "adapter_sha256": {
            str(src.relative_to(ROOT)): digest(src)
            for src in local
            + [ROOT / "cuda/private.h"]
            + sorted((ROOT / "cuda/private").glob("*.cuh"))
            + sorted((ROOT / "cuda/private").glob("*/*.blood"))
            if src.is_file()
        },
    }


def inventory(report):
    cases, disabled, skipped, failed = {}, [], [], []
    for suite in report["testsuites"]:
        for test in suite["testsuite"]:
            key = f"{suite['name']}.{test['name']}"
            if key in cases:
                raise RuntimeError(f"Duplicate GoogleTest name {key}")
            cases[key] = test["file"].split("tests/cpp/")[-1]
            if test.get("failures"):
                failed.append(key)
            elif test["result"] == "SUPPRESSED":
                disabled.append(key)
            elif test["result"] == "SKIPPED":
                skipped.append(key)
            elif test["result"] != "COMPLETED":
                raise RuntimeError(f"Unknown GoogleTest result for {key}")
    assert len(cases) == report["tests"] and report["errors"] == 0
    assert len(failed) == report["failures"] and len(disabled) == report["disabled"]
    return {
        "revision": REV,
        "passed": len(cases) - len(disabled) - len(skipped) - len(failed),
        "disabled": sorted(disabled),
        "skipped": sorted(skipped),
        "failed": sorted(failed),
        "cases": dict(sorted(cases.items())),
    }


def execute(exe, name):
    report = BUILD / (name + ".json")
    report.unlink(missing_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="2")
    trace = BUILD / "cuda.trace"
    if name == "candidate":
        trace.unlink(missing_ok=True)
        env["XGBLOOD_CUDA_TRACE"] = str(trace)
    result = subprocess.run(
        [exe, "--gtest_output=json:" + str(report)], cwd=BUILD, env=env, check=False
    )
    if not report.is_file():
        result.check_returncode()
        raise RuntimeError(f"GoogleTest did not write {report}")
    data = inventory(json.loads(report.read_text()))
    data["executable_sha256"] = digest(exe)
    if not data["failed"]:
        result.check_returncode()
    if name == "candidate":
        devices = {}
        for row in trace.read_text().splitlines():
            _, device, kind = row.split()
            devices.setdefault(device, set()).add(int(kind))
        data["cuda_dispatch"] = {k: sorted(v) for k, v in devices.items()}
    return data


def check_oom(path):
    """Explicit opt-in for the disabled allocation stress test on an idle GPU."""
    data = {"revision": REV}
    case = "Allocator.DISABLED_OOM"
    for key, exe in [
        ("upstream", path / "testxgboost"),
        ("blood", BUILD / "test-blood"),
    ]:
        sha = digest(exe)
        if key == "blood":
            assert sha == json.loads(CANDIDATE.read_text())["executable_sha256"]
        output_file = BUILD / ("oom-" + key + ".json")
        output_file.unlink(missing_ok=True)
        subprocess.run(
            [
                exe,
                "--gtest_also_run_disabled_tests",
                "--gtest_filter=" + case,
                "--gtest_output=json:" + str(output_file),
            ],
            check=True,
            cwd=BUILD,
        )
        raw = json.loads(output_file.read_text())
        assert raw["tests"] == 1 and raw["failures"] == raw["errors"] == 0
        (suite,) = raw["testsuites"]
        (test,) = suite["testsuite"]
        assert (
            suite["name"] + "." + test["name"] == case and test["result"] == "COMPLETED"
        )
        data[key] = {"executable_sha256": sha, "passed": [case], "time": test["time"]}
    save(CANDIDATE.with_name(CANDIDATE.stem + "-oom.json"), data)


def main():
    global BUILD, CANDIDATE, REFERENCE
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--nccl", action="store_true", help="include shared NCCL collective tests"
    )
    parser.add_argument("--build", type=Path, default=None)
    parser.add_argument("--arch", default="89")
    parser.add_argument("-j", type=int, default=8)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--reference", action="store_true")
    mode.add_argument(
        "--oom",
        action="store_true",
        help="run the disabled allocator test on both existing executables",
    )
    args = parser.parse_args()
    if args.nccl:
        BUILD = ROOT / "build/cuda-private-nccl"
        CANDIDATE = ROOT / "evidence/cuda-cpp-nccl.json"
        REFERENCE = ROOT / "evidence/cuda-cpp-nccl-reference.json"
    path = (args.build or BUILD / "cmake").resolve()
    BUILD.mkdir(parents=True, exist_ok=True)
    if args.oom:
        return check_oom(path)
    configure(path, args.arch, args.j, args.nccl)
    if args.reference:
        data = execute(path / "testxgboost", "upstream")
        save(REFERENCE, data)
        assert not data["failed"]
        return
    exe, metadata = link(path, args.j)
    assert args.nccl == set(NCCL_SUPPORT).issubset(metadata["device_support"])
    candidate = execute(exe, "candidate")
    reference = json.loads(REFERENCE.read_text())
    save(CANDIDATE, dict(candidate, **metadata))
    assert reference["revision"] == candidate["revision"] == REV
    for field in ["cases", "skipped", "disabled"]:
        assert candidate[field] == reference[field], field
    assert not candidate["failed"] and not reference["failed"]
    assert {0, 1, 2} <= set().union(*candidate["cuda_dispatch"].values())


if __name__ == "__main__":
    main()
