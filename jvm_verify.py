"""Run the pinned XGBoost4J Maven reactor against native Blood on Linux x86-64.

Requires make native, a JDK (tested with 21), Maven, CMake, g++ and binutils.
The JNI bridge needs a CPU Context for custom-gradient array descriptors. Replace
its private Learner* cast only in the staged copy. All tests remain unchanged.
With --gpu, use native-cuda and the GPU Maven profile with real cuDF batch iterators.
"""

import argparse
import hashlib
import json
import os
import platform
import re
import runpy
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from native.public_tests import prepare_dmlc
from upstream import REPO, REV, ROOT

BUILD = ROOT / "build/native-jvm"
ENGINE = ROOT / "build/native/libxgboost.so"
MODULE = Path("jvm-packages/xgboost4j")


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def build_bridge(stage, output, gpu=False):
    javac = Path(shutil.which("javac")).resolve()
    jdk = javac.parents[1] / "include"
    include, dep, generated, archive = prepare_dmlc(BUILD)
    jni = stage / MODULE / "src/native"
    wrapper = jni / "xgboost4j.cpp"
    source = wrapper.read_text()
    cast = "auto ctx = xgboost::detail::BoosterCtx(handle);"
    if source.count(cast) != 1:
        raise RuntimeError("Unexpected JNI context access")
    if gpu:
        call = "xgboost::curt::SetDevice(device_id);"
        if source.count(call) != 1:
            raise RuntimeError("Unexpected JNI CUDA device selection")
        source = "#include <cuda_runtime_api.h>\n" + source.replace(
            call, "if (cudaSetDevice(device_id) != cudaSuccess) return -1;"
        )
    wrapper.write_text(source.replace(cast, "xgboost::Context cpu; auto ctx = &cpu;"))

    def compile_object(path):
        obj = stage / (path.name + ".o")
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O1",
                "-fPIC",
                "-fvisibility=hidden",
                "-ffunction-sections",
                "-fdata-sections",
                include,
                dep,
                generated,
                "-Iinclude",
                *([f"-I{jni}", "-I/usr/local/cuda/include"] if gpu else []),
                f"-I{jdk}",
                f"-I{jdk}/linux",
                "-c",
                path,
                "-o",
                obj,
            ],
            cwd=stage,
            check=True,
        )
        return obj

    # Only JNI, CPU context, array descriptors, logging and JSON utilities.
    helpers = [
        "common/host_device_vector",
        "common/cuda_rt_utils",
        "common/threading_utils",
        "common/json",
        "common/charconv",
        "common/common",
        "data/array_interface",
        "context",
        "logging",
    ]
    sources = [
        wrapper,
        ROOT / "cuda/jvm.cc" if gpu else jni / "xgboost4j-gpu.cpp",
        *(stage / "src" / (h + ".cc") for h in helpers),
    ]
    with ThreadPoolExecutor(max_workers=8 if gpu else 3) as pool:
        objects = list(pool.map(compile_object, sources))
    output.parent.mkdir(parents=True)
    subprocess.run(
        [
            "g++",
            "-shared",
            "-Wl,--no-undefined",
            "-Wl,--gc-sections",
            *objects,
            archive,
            ENGINE,
            *(["-L/usr/local/cuda/lib64", "-lcudart"] if gpu else []),
            "-o",
            output,
        ],
        check=True,
    )
    links = subprocess.check_output(["ldd", output], text=True)
    resolved = re.findall(r"(/\S*/libxgboost\.so[.\d]*) ", links)
    if [Path(p).resolve() for p in resolved] != [ENGINE]:
        raise RuntimeError(links)
    symbols = subprocess.check_output(["nm", "-DC", output], text=True)
    imports = sorted(re.findall(r" U (XG\w+)", symbols))
    if not {
        "XGBoosterUpdateOneIter",
        "XGBoosterTrainOneIter",
        "XGBoosterPredictFromDense",
    }.issubset(imports):
        raise RuntimeError("JNI did not import the expected engine functions")
    return imports


def main():
    global BUILD, ENGINE
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", action="store_true")
    gpu = parser.parse_args().gpu
    if gpu:
        BUILD = ROOT / "build/cuda-jvm"
        ENGINE = ROOT / "build/cuda/libxgboost.so"
        trace = BUILD / "launches.log"
        trace.unlink(missing_ok=True)
        os.environ["XGBLOOD_CUDA_TRACE"] = str(trace)
        os.environ.setdefault("CMAKE_BUILD_PARALLEL_LEVEL", "8")

    if platform.system() != "Linux" or platform.machine() != "x86_64":
        raise RuntimeError("Requires Linux x86-64")
    if not ENGINE.exists():
        raise RuntimeError("Run make native first")
    if (
        subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO, text=True
        ).strip()
        != REV
    ):
        raise RuntimeError(f"Expected upstream checkout at {REV}")
    subprocess.run(
        ["git", "diff", "--exit-code", REV, "--", ".gitmodules"], cwd=REPO, check=True
    )
    before = digest(ENGINE)
    BUILD.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=BUILD) as folder:
        stage = Path(folder)
        with tempfile.TemporaryFile() as archive:
            subprocess.run(
                ["git", "archive", REV, "jvm-packages", "demo/data", "include", "src"],
                cwd=REPO,
                stdout=archive,
                check=True,
            )
            archive.seek(0)
            subprocess.run(["tar", "xf", "-"], cwd=stage, stdin=archive, check=True)
        bridge = stage / MODULE / "src/main/resources/lib/linux/x86_64/libxgboost4j.so"
        imports = build_bridge(stage, bridge, gpu)
        runpy.run_path(str(stage / "jvm-packages/create_jni.py"))[
            "copy_test_resources"
        ](use_cuda=gpu)
        command = ["mvn", "-B", *(["-Pgpu"] if gpu else []), "-Dskip.native.build=true", "test"]
        logfile = BUILD / "test.log"
        with logfile.open("w") as log:
            code = subprocess.run(
                command,
                cwd=stage / "jvm-packages",
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
                env=dict(os.environ, OMP_NUM_THREADS="1", SPARK_LOCAL_IP="127.0.0.1"),
            ).returncode
        if digest(ENGINE) != before:
            raise RuntimeError("Native engine changed during verification")
        expected = {"java": 67, "scala": 18, "spark": 83, "examples": 6}
        if gpu:
            expected.pop("examples")
            expected["spark_gpu"] = 25
        cases = {name: {} for name in expected}
        reports = stage / "jvm-packages"
        for report in sorted(
            reports.glob("xgboost4j*/target/surefire-reports/TEST-*.xml")
        ):
            for item in ET.parse(report).iter("testcase"):
                cls = item.get("classname")
                key = cls + "." + item.get("name")
                module = report.parents[2].name
                kind = {
                    "xgboost4j-spark": "spark",
                    "xgboost4j-spark-gpu": "spark_gpu",
                    "xgboost4j-example": "examples",
                }.get(module, cls.split(".")[3])
                group = cases[kind]
                if key in group:
                    raise RuntimeError(f"Duplicate test {key}")
                group[key] = next(
                    (
                        tag
                        for tag in ("error", "failure", "skipped")
                        if item.find(tag) is not None
                    ),
                    "passed",
                )
        counts = {lang: len(results) for lang, results in cases.items()}
        data = {
            "commit": REV,
            "modules": [
                "xgboost4j",
                "xgboost4j-spark",
                "xgboost4j-flink",
                "xgboost4j-example",
            ],
            "command": command,
            "returncode": code,
            "library_sha256": before,
            "jni_sha256": digest(bridge),
            "jni_change": "Replace private BoosterCtx handle cast with a CPU context for gradient descriptors",
            "imports": imports,
            "counts": counts,
            "cases": cases,
        }
        if gpu:
            data["modules"] = ["xgboost4j", "xgboost4j-spark", "xgboost4j-spark-gpu"]
            data["jni_change"] += "; use CUDA runtime device selection and replay cuDF proxy batches"
            data["cuda_launches"] = [
                [int(v) for v in line.split()] for line in trace.read_text().splitlines()
            ] if trace.exists() else []
        output = ROOT / "evidence" / ("jvm-gpu-linux.json" if gpu else "jvm-linux.json")
        output.parent.mkdir(exist_ok=True)
        output.write_text(json.dumps(data, indent=2) + "\n")
        print(counts)
        if (
            code
            or counts != expected
            or (gpu and not any(kind == 1 for _, _, kind in data["cuda_launches"]))
            or any(
                status != "passed"
                for group in cases.values()
                for status in group.values()
            )
        ):
            raise RuntimeError(f"Incomplete or failing suite. See {logfile}")


if __name__ == "__main__":
    main()
