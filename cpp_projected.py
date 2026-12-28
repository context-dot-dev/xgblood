"""Differential Linux CPU probe of private multi-output histogram updates."""

import argparse
import json
import math
import os
import re
import subprocess
from pathlib import Path

from private_verify import (
    BUILD,
    REV,
    ROOT,
    compile_host,
    configure,
    digest,
    output,
    run,
    save,
)


def models(executable):
    result = {}
    for line in output(executable).splitlines():
        dim, sampling, model = line.split(" ", 2)
        result[f"{dim}/{sampling}"] = json.loads(model)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, default=BUILD / "cmake")
    parser.add_argument("-j", type=int, default=3)
    args = parser.parse_args()
    build = args.build.resolve()
    BUILD.mkdir(parents=True, exist_ok=True)
    configure(build, False)
    run("ninja", "-C", build, "-j", str(args.j), "objxgboost", "dmlc-core/libdmlc.a")
    targets = output("ninja", "-C", build, "-t", "targets", "all")
    upstream = [
        build / obj
        for obj in re.findall(
            r"^(src/CMakeFiles/objxgboost.dir/.*?\.o):", targets, re.MULTILINE
        )
    ]
    src = ROOT / "cpp/projected_probe.cxx"
    obj = BUILD / "projected.o"
    compiler = os.environ.get("CXX", "g++")
    run(
        compiler,
        "-std=c++17",
        "-fopenmp",
        "-DDMLC_CORE_USE_CMAKE",
        "-DDMLC_LOG_CUSTOMIZE=1",
        "-I.",
        "-Iinclude",
        "-Idmlc-core/include",
        "-I" + str(build / "dmlc-core/include"),
        "-c",
        src,
        "-o",
        obj,
    )
    dep = build / "dmlc-core/libdmlc.a"
    reference = BUILD / "projected-reference"
    run(compiler, "-fopenmp", obj, *upstream, dep, "-pthread", "-o", reference)
    expected = models(reference)
    subprocess.run(["make", "native"], cwd=ROOT, check=True)
    lib = ROOT / "build/native/libxgboost.so"
    wraps, host, _ = compile_host(build, args.j, False, lib)
    candidate = BUILD / "projected-blood"
    run(
        compiler,
        "-fopenmp",
        obj,
        *host,
        *wraps,
        "-Wl,--gc-sections",
        "-lgmock",
        "-lgtest",
        "-pthread",
        dep,
        lib.parent / "libengine.a",
        lib,
        "-o",
        candidate,
    )
    actual = models(candidate)
    if len(expected) != 14 or expected.keys() != actual.keys():
        raise RuntimeError("Incomplete projected gradient comparison")
    for case, tree in expected.items():
        if tree.keys() != actual[case].keys():
            raise RuntimeError(f"{case} tree schema mismatch")
        for field, values in tree.items():
            received = actual[case][field]
            if values == received:
                continue
            if field not in {
                "leaf_weights",
                "base_weights",
                "sum_hessian",
                "loss_changes",
            } or not all(
                math.isclose(a, b, rel_tol=2e-5, abs_tol=1e-6)
                for a, b in zip(values, received, strict=True)
            ):
                raise RuntimeError(
                    f"{case} {field} expected {values}, received {received}"
                )
    save(
        ROOT / "evidence/cpp-projected-linux.json",
        {
            "revision": REV,
            "library_sha256": digest(lib),
            "probe_sha256": digest(src),
            "reference_sha256": digest(reference),
            "candidate_sha256": digest(candidate),
            "passed": sorted(actual),
        },
    )
    print(f"{len(actual)} projected-gradient tree round trips matched upstream")


if __name__ == "__main__":
    main()
