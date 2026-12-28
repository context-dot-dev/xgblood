"""Build upstream demo sources unchanged. Keep the oracle and port in separate processes."""

import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import xgboost as xgb

import upstream

root = Path(__file__).resolve().parent
build = root / "build/native-tests"
ext = "dylib" if sys.platform == "darwin" else "so"
repo = upstream.REPO
env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")


def run(cmd, cwd):
    local = env.copy()
    for key in (
        "LD_LIBRARY_PATH",
        "DYLD_LIBRARY_PATH",
        "DYLD_INSERT_LIBRARIES",
        "LD_PRELOAD",
    ):
        local.pop(key, None)
    if sys.platform == "linux" and cwd.name == "upstream":
        local["LD_LIBRARY_PATH"] = str(
            Path(xgb.core._LIB._name).resolve().parents[2] / "xgboost_cpu.libs"
        )
    return subprocess.run(
        cmd, check=True, cwd=cwd, env=local, stdout=subprocess.PIPE
    ).stdout


def numbers(s):
    return np.array(
        re.findall(rb"(?<![a-zA-Z])[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?", s), float
    )


def predictions(file):
    with open(file, "rb") as f:
        for mode in (0, 1, 2, 3, 4, 6):
            n = int(np.fromfile(f, np.uint64, 1)[0])
            shape = tuple(map(int, np.fromfile(f, np.uint64, n)))
            assert 0 < n <= 4 and len(shape) == n and min(shape) > 0
            values = np.fromfile(f, np.float32, np.prod(shape)).reshape(shape)
            assert np.isfinite(values).all()
            yield values
        assert not f.read()


def main():
    upstream.prepare()
    header = (repo / "include/xgboost/c_api.h").read_text()
    declared = sorted(
        set(re.findall(r"^XGB_DLL [^;(]*?\b(XG\w+)\(", header, re.MULTILINE))
    )
    assert len(declared) == 99
    symbols = subprocess.check_output(
        [
            "nm",
            *(["-gU"] if sys.platform == "darwin" else ["-D", "--defined-only"]),
            root / "build/native" / ("libxgboost." + ext),
        ],
        text=True,
    )
    exports = set(re.findall(r"\b_?(XG\w+)$", symbols, re.MULTILINE))
    assert not set(declared) - exports, set(declared) - exports
    result = {}
    for name, source in {
        "basic": "basic/c-api-demo.c",
        "inference": "inference/inference.c",
        "external": "external-memory/external_memory.c",
        "exchange": None,
    }.items():
        src = repo / "demo/c-api" / source if source else root / "native/e2e.c"
        out = build / name
        out.mkdir(exist_ok=True, parents=True)
        data = build / "data"
        if not data.exists():
            data.symlink_to(repo / "demo/data")
        obj = out / "main.o"
        run(
            [
                "cc",
                "-std=c11",
                "-O2",
                "-I" + str(repo / "include"),
                "-c",
                src,
                "-o",
                obj,
            ],
            out,
        )
        result[name] = {"source_sha256": hashlib.sha256(src.read_bytes()).hexdigest()}
        dirs = {}
        libs = {
            "upstream": Path(xgb.core._LIB._name).resolve(),
            "blood": root / "build/native" / ("libxgboost." + ext),
        }
        for engine, lib in libs.items():
            cwd = out / engine
            dirs[engine] = cwd
            cwd.mkdir(exist_ok=True)
            for filename in ("model.json", "model.ubj", "fit.bin", "reload.bin"):
                (cwd / filename).unlink(missing_ok=True)
            exe = cwd / "demo"
            if engine == "upstream":
                alias = cwd / (
                    "libxgboost.3.dylib"
                    if sys.platform == "darwin"
                    else "libxgboost.so.3"
                )
                alias.unlink(missing_ok=True)
                alias.symlink_to(lib)
            run(
                [
                    "cc",
                    obj,
                    lib,
                    "-Wl,-rpath," + str(cwd),
                    "-Wl,-rpath," + str(lib.parent),
                    "-o",
                    exe,
                ],
                cwd,
            )
            if sys.platform == "darwin":
                expected = alias if engine == "upstream" else lib
                assert expected.samefile(lib)
                links = run(["otool", "-L", exe], cwd).decode()
                assert "@rpath/" + expected.name + " " in links, links
            else:
                links = run(["ldd", exe], cwd).decode()
                resolved = [
                    l.split("=>")[-1].split()[0]
                    for l in links.splitlines()
                    if "libxgboost" in l
                ]
                assert len(resolved) == 1 and Path(resolved[0]).samefile(lib), links
            if source:
                text = run([exe], cwd)
                (cwd / "stdout").write_bytes(text)
                if engine == "upstream":
                    ref = numbers(text)
                else:
                    pred = numbers(text)
                    assert len(ref) > 0
                    np.testing.assert_allclose(pred, ref, atol=1e-5, rtol=1e-5)
                    result[name].update(
                        values=len(ref), max_error=float(np.max(abs(pred - ref)))
                    )
                    if name != "basic":
                        models = [
                            xgb.Booster(model_file=d / "model.json")
                            for d in dirs.values()
                        ]
                        test = (
                            np.random.default_rng(144)
                            .normal(size=(230, models[0].num_features()))
                            .astype("f")
                        )
                        np.testing.assert_allclose(
                            *[m.inplace_predict(test) for m in models],
                            rtol=1e-5,
                            atol=1e-5,
                        )
        if not source:
            for fmt in ("json", "ubj"):
                for objname in (
                    "binary:logistic",
                    "reg:squarederror",
                    "multi:softprob",
                ):
                    for engine, base in dirs.items():
                        (base / ("model." + fmt)).unlink(missing_ok=True)
                        (base / "fit.bin").unlink(missing_ok=True)
                        run(
                            [
                                base / "demo",
                                objname,
                                base / ("model." + fmt),
                                base / "fit.bin",
                            ],
                            base,
                        )
                    truth = list(predictions(dirs["upstream"] / "fit.bin"))
                    errors = {}
                    for engine, base in dirs.items():
                        (base / "reload.bin").unlink(missing_ok=True)
                        other = dirs["upstream" if engine == "blood" else "blood"]
                        run(
                            [
                                base / "demo",
                                "load",
                                other / ("model." + fmt),
                                base / "reload.bin",
                            ],
                            base,
                        )
                        for path in ("fit.bin", "reload.bin"):
                            checks = []
                            for i, (a, b) in enumerate(
                                zip(truth, predictions(base / path), strict=True)
                            ):
                                assert a.shape == b.shape
                                np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-5)
                                if i == 5:
                                    np.testing.assert_array_equal(a, b)
                                checks.append(float(np.max(abs(a - b))))
                            errors[engine + "_" + path] = checks
                    result[name][objname + "." + fmt] = errors
        print(name, result[name], flush=True)
    path = (
        root
        / "evidence"
        / ("native-linux.json" if sys.platform == "linux" else "native.json")
    )
    path.write_text(
        json.dumps(
            {
                "commit": upstream.REV,
                "public_exports": declared,
                "cuda_error_only": [symbol for symbol in declared if "Cuda" in symbol],
                "libraries": {
                    name: hashlib.sha256(path.read_bytes()).hexdigest()
                    for name, path in libs.items()
                },
                "prediction_modes": [
                    "value",
                    "margin",
                    "contributions",
                    "approximate_contributions",
                    "interactions",
                    "leaves",
                ],
                "cases": result,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
