"""Compare native scalar CPU predictors on a frozen XGBoost JSON model and input set."""

import argparse
import ctypes as c
import hashlib
import json
import os
import platform
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns

import numpy as np
import tl2cgen
import treelite
import xgboost as xgb
from tl2cgen.libloader import _LIB as CG
from treelite.core import _LIB as TL
from treelite.gtil.gtil import GTILConfig

import xgblood.inference as xi
from xgblood.model_io import OBJECTIVES

from .latency import BLOCKS, RESAMPLES, SEED, summarize

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def clock(tmp):
    src = Path(__file__).with_name("native_clock.c")
    dst = tmp / "clock.so"
    subprocess.run(
        [
            "gcc",
            "-O3",
            "-std=c11",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-fPIC",
            "-shared",
            f"-I{ROOT / 'build'}",
            src,
            "-o",
            dst,
        ],
        check=True,
    )
    lib = c.CDLL(str(dst))
    ptr, n, s = c.c_void_p, c.c_size_t, c.c_char_p
    lib.dense.argtypes = [ptr, ptr, s, s, n, ptr]
    lib.gtil.argtypes = [ptr, ptr, ptr, ptr, n, ptr]
    lib.compiled.argtypes = [ptr, ptr, ptr, ptr]
    lib.packed.argtypes = [ptr, ptr, n, ptr, n, n, c.c_uint32, ptr, n, ptr]
    for f in (lib.dense, lib.gtil, lib.compiled, lib.packed):
        f.restype = c.c_uint64
    return lib


def verify(name, result, expected):
    assert result.shape == expected.shape, name
    if name in ("treelite", "tl2cgen"):
        # Their initial score is added after tree summation. Bound the error
        # relative to the held-out target scale, including values near zero.
        tol = 1e-5 * max(1.0, float(np.abs(expected).max()))
        np.testing.assert_allclose(result, expected, rtol=0, atol=tol, err_msg=name)
    else:
        np.testing.assert_allclose(result, expected, rtol=1e-6, atol=1e-6, err_msg=name)
    return float(np.abs(expected - result).max())


def benchmark(data, tmp, threads):
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    assert 1 <= threads <= 4096
    assert xgb.__version__ == "3.5.0" and not xgb.build_info().get("BLOOD")
    lib = clock(tmp)
    model = data / "model.json"
    rows = np.load(data / "rows.npy")
    truth = np.load(data / "expected.npy")
    assert rows.dtype == truth.dtype == np.float32 and rows.flags.c_contiguous
    assert rows.ndim == 2 and len(rows) > 32 and truth.shape == (len(rows),)
    assert np.isfinite(truth).all() and not np.isinf(rows).any()
    hashes = {k: sha(data / k) for k in ("model.json", "rows.npy", "expected.npy")}

    booster = xgb.Booster(params={"nthread": threads}, model_file=model)
    plan = xi.load_model(model, threads=threads)
    slots, base = plan._slots, plan._model.base
    assert slots is not None and slots.dtype == np.uint64 and slots.flags.c_contiguous
    assert base.dtype == np.float32 and base.shape == (1,)
    assert plan._cols == rows.shape[1] == booster.num_features()
    tl = treelite.frontend.load_xgboost_model(model)
    assert (
        tl.input_type == tl.output_type == "float32" and tl.num_feature == rows.shape[1]
    )
    errors = {
        "xgboost": verify("xgboost", booster.inplace_predict(rows), truth),
        "xgblood": verify("xgblood", plan.predict(rows), truth),
        "treelite": verify(
            "treelite", treelite.gtil.predict(tl, rows, nthread=threads).ravel(), truth
        ),
    }

    target = tmp / "compiled.so"
    units = (booster.num_boosted_rounds() + 15) // 16
    started = perf_counter_ns()
    tl2cgen.export_lib(
        tl,
        "gcc",
        target,
        params={"parallel_comp": units},
        nthread=4,
        options=["-march=native"],
    )
    compilation_ns = perf_counter_ns() - started
    cg = tl2cgen.Predictor(target, nthread=threads)
    assert cg.num_feature == rows.shape[1] and cg.leaf_output_type == "float32"
    errors["tl2cgen"] = verify(
        "tl2cgen", cg.predict(tl2cgen.DMatrix(rows)).ravel(), truth
    )
    config = GTILConfig(predict_type="default", nthread=threads)
    settings = xgb.core.make_jcargs(
        type=0,
        training=False,
        iteration_begin=0,
        iteration_end=0,
        missing=np.nan,
        strict_shape=False,
        cache_id=0,
    )
    report = {
        "platform": platform.platform(),
        "threads": threads,
        "affinity": sorted(os.sched_getaffinity(0)),
        "versions": {m.__name__: m.__version__ for m in [xgb, treelite, tl2cgen, np]},
        "data_sha256": hashes,
        "max_abs_error": errors,
        "rows": len(rows),
        "seed": SEED,
        "blocks": BLOCKS,
        "paired_block_bootstrap_resamples": RESAMPLES,
        "warmup_blocks": 1,
        "gcc": subprocess.check_output(["gcc", "--version"], text=True).splitlines()[0],
        "tl2cgen": {
            "flags": "-O3 -march=native",
            "translation_units": units,
            "compilation_ns": compilation_ns,
            "library_bytes": target.stat().st_size,
        },
        "libraries_sha256": {
            k: sha(p)
            for k, p in {
                "xgboost": xgb.core._LIB._name,
                "treelite": TL._name,
                "tl2cgen": CG._name,
                "compiled": target,
                "xgblood": xi._lib._name,
                "clock": lib._name,
            }.items()
        },
        "batches": {},
    }

    def bind(n, dest, xs, interfaces, matrices):
        return {
            "xgboost": lambda i: lib.dense(
                xgb.core._LIB.XGBoosterPredictFromDense,
                booster.handle,
                interfaces[i],
                settings,
                n,
                dest[i],
            ),
            "xgblood": lambda i: lib.packed(
                xi._lib.xgb_score,
                slots.ctypes.data,
                slots.size,
                base.ctypes.data,
                rows.shape[1],
                threads,
                OBJECTIVES[plan._model.objective],
                xs[i].ctypes.data,
                n,
                dest[i],
            ),
            "treelite": lambda i: lib.gtil(
                TL.TreeliteGTILPredict,
                tl.handle,
                config.handle,
                xs[i].ctypes.data,
                n,
                dest[i],
            ),
            "tl2cgen": lambda i: lib.compiled(
                CG.TL2cgenPredictorPredictBatch,
                cg.handle,
                matrices[i].handle,
                dest[i],
            ),
        }

    for n, count in [(1, 51), (32, 31), (min(len(rows), 1024), 25)]:
        rng = np.random.default_rng(SEED + n)
        # Each paired block uses the same fresh offsets for every engine.
        offsets = rng.integers(0, len(rows) - n + 1, size=(BLOCKS + 1, count))
        out = np.empty((count, n), dtype=np.float32)
        dest = [a.ctypes.data for a in out]
        samples = {name: [] for name in errors}
        for block, starts in enumerate(offsets):
            xs = [rows[i : i + n] for i in starts]
            expected = np.stack([truth[i : i + n] for i in starts])
            interfaces = [xgb.core.array_interface(x) for x in xs]
            matrices = [tl2cgen.DMatrix(x) for x in xs]
            calls = bind(n, dest, xs, interfaces, matrices)
            for name in rng.permutation(list(calls)):
                # TL2cgen accumulates into a zero-initialized destination.
                out.fill(0)
                elapsed = [calls[name](i) for i in range(count)]
                assert min(elapsed) > 0, name
                errors[name] = max(errors[name], verify(name, out, expected))
                if block:
                    samples[name].extend(elapsed)

        stats = summarize(samples, n, count)
        report["batches"][str(n)] = {"calls_per_block": count, "timings": stats}
        print(n, {k: float(v["p50_ns"]) for k, v in stats.items()}, flush=True)
    assert hashes == {k: sha(data / k) for k in hashes}
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        result = benchmark(args.data, Path(tmp), args.threads)
    args.output.write_text(json.dumps(result, allow_nan=False) + "\n")
