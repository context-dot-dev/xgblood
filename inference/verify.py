"""Verify prepared Blood inference against independently trained XGBoost 3.5 models."""

import hashlib
import json
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import xgboost as xgb

from xgblood import _model as xgblood
from xgblood.inference import prepare

from .fixtures import probes

SEED = 3931
THREADS = (1, 4)
BATCHES = (0, 1, 2, 7, 8, 9, 15, 16, 17, 255, 256, 257, 4097)
TOLERANCE = 1e-6


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tree_depth(node):
    return 0 if "leaf" in node else 1 + max(map(tree_depth, node["children"]))


def exercise(path, objective, depth, categorical=False):
    rng = np.random.default_rng(SEED)
    data = rng.normal(size=(8193, 11)).astype("f")
    types = ["q"] * data.shape[1]
    if categorical:
        types[0] = "c"
        data[:, 0] = rng.integers(0, 9, len(data))
    data[rng.random(data.shape) < 0.13] = np.nan
    train, test = data[:4096], data[4096:]
    x, y, z = np.nan_to_num(train[:, :3], nan=-1.0).T
    label = (x % 3 if categorical else x) + y * z + rng.normal(scale=0.4, size=len(x))
    params = {
        "objective": objective,
        "max_depth": depth,
        "tree_method": "hist",
        "nthread": 1,
        "seed": SEED,
    }
    if objective.startswith("binary:"):
        label = label > 0.1
    elif objective.startswith("multi:"):
        label = np.digitize(label, [-0.6, 0.6])
        params["num_class"] = 3

    def matrix(rows, **kwargs):
        return xgb.DMatrix(
            rows, nthread=1, feature_types=types, enable_categorical=True, **kwargs
        )

    oracle = xgb.train(params, matrix(train, label=label), num_boost_round=7)
    actual_depth = max(
        tree_depth(json.loads(t)) for t in oracle.get_dump(dump_format="json")
    )
    assert actual_depth == depth
    oracle.save_model(path)
    source = xgblood.load_model(path)
    if categorical:
        assert "masks" in source.nodes.dtype.metadata
    else:
        test = np.vstack((test, probes(source.nodes, source.n_features)))
    test[0] = np.nan
    test[2:17] = test[1]
    sentinel = np.nan_to_num(test, nan=-999.0)
    margin = rng.normal(size=(len(test), len(source.base))).astype("f")
    if margin.shape[1] == 1:
        margin = margin[:, 0]
    normal, shifted = matrix(test), matrix(sentinel, missing=-999.0, base_margin=margin)
    plans = [prepare(source, threads=t) for t in THREADS]
    # The original NumPy owners can be made writable despite Booster's frozen fields.
    for array in (source.nodes, source.roots, source.base):
        array.flags.writeable = True
    source.nodes["value"] += 1
    source.roots[:] = source.roots[::-1]
    source.base[:] += 2

    errors = {}
    for raw in (True, False):
        expected = oracle.predict(normal, output_margin=raw)
        adjusted = oracle.predict(shifted, output_margin=raw)
        worst = 0.0

        def check(got, reference):
            nonlocal worst
            assert got.dtype == np.float32 and got.shape == reference.shape
            np.testing.assert_allclose(
                got, reference, rtol=TOLERANCE, atol=TOLERANCE, equal_nan=False
            )
            worst = max(worst, float(np.max(np.abs(got - reference), initial=0)))

        for plan in plans:
            for n in BATCHES:
                check(plan.predict(test[:n], output_margin=raw), expected[:n])
            check(plan.predict(test[::-2], output_margin=raw), expected[::-2])
            check(plan.predict(sentinel, missing=-999.0, output_margin=raw), expected)
            check(
                plan.predict(
                    sentinel, missing=-999.0, base_margin=margin, output_margin=raw
                ),
                adjusted,
            )
            out = np.full_like(expected, np.nan)
            result = plan.predict(test, output_margin=raw, out=out)
            assert result is None or result is out
            check(out, expected)

        def shared(start, raw=raw):
            return plans[-1].predict(test[start : start + 4090], output_margin=raw)

        with ThreadPoolExecutor(4) as pool:
            for start, got in enumerate(pool.map(shared, range(8))):
                check(got, expected[start : start + 4090])
        errors["margin" if raw else "prediction"] = worst

    out.flags.writeable = False
    for rows, dest in (
        (test[0], None),
        (test[:, :-1], None),
        (test, out[:-1].copy()),
        (test, out.astype("d")),
        (test, out),
    ):
        try:
            plans[0].predict(rows, out=dest)
        except (ValueError, TypeError):
            continue
        raise AssertionError("Accepted invalid input or output buffer")
    return {
        "model_sha256": sha(path),
        "rows": len(test),
        "trees": len(source.roots),
        "max_abs_error": errors,
    }


def main():
    assert xgb.__version__.startswith("3.5.") and not xgb.build_info().get("BLOOD")
    cases = {}
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "model.json"
        for objective in ("reg:squarederror", "binary:logistic", "multi:softprob"):
            for depth in (1, 3, 6, 8, 10):
                key = f"{objective}/depth-{depth}"
                print(key, flush=True)
                cases[key] = exercise(path, objective, depth)
        cases["categorical"] = exercise(path, "reg:squarederror", 6, categorical=True)
    root = Path(__file__).resolve().parents[1]
    ext = "dylib" if sys.platform == "darwin" else "so"
    report = {
        "xgboost": xgb.__version__,
        "upstream_sha256": sha(xgb.core._LIB._name),
        "blood_sha256": sha(xgblood._lib._name),
        "buffers_sha256": sha(root / "xgblood/inference/_arrays.so"),
        "accelerator_sha256": sha(root / f"build/libxgblood_inference.{ext}"),
        "seed": SEED,
        "threads": THREADS,
        "batch_sizes": BATCHES,
        "rtol": TOLERANCE,
        "atol": TOLERANCE,
        "cases": cases,
    }
    dest = root / "build/inference-verify.json"
    dest.write_text(json.dumps(report, indent=2) + "\n")
    print(f"{len(cases)} models verified, {dest}")


if __name__ == "__main__":
    main()
