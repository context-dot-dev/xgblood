"""Exercise the file-to-prediction API, including simultaneous callers and bad inputs."""

import faulthandler
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier

import numpy as np
import xgboost as xgb
from scipy.sparse import csr_matrix

from xgblood.inference import load_model, prepare

from .verify import tree_depth

SEED = 30827
WORKERS = 8
CALLS = 64
BATCHES = (1, 7, 8, 9, 1023, 1024, 1025, 2049)
PACKED_BATCHES = (0, 32, *BATCHES)


def malformed(raw):
    for end in (0, 1, 2, 13, len(raw) // 2, len(raw) - 1):
        yield f"truncated-{end}", raw[:end]
    yield "trailing data", raw + b"junk"


def corrupt_trees(raw):
    for key, value in (
        ("left_children", 0),
        ("right_children", -1),
        ("split_indices", 2**32),
        ("default_left", 3),
        ("parents", 1),
        ("split_conditions", None),
    ):
        doc = json.loads(raw)
        tree = doc["learner"]["gradient_booster"]["model"]["trees"][0]
        tree[key][0] = value
        yield key, json.dumps(doc).encode()
    doc = json.loads(raw)
    doc["version"] = [3]
    yield "incomplete version", json.dumps(doc).encode()
    doc = json.loads(raw)
    doc["learner"]["gradient_booster"]["model"]["trees"][0]["split_indices"][0] = 3000
    yield "out-of-bounds feature", json.dumps(doc).encode()
    doc = json.loads(raw)
    model = doc["learner"]["gradient_booster"]["model"]
    tree = model["trees"][0]
    leaf = tree["left_children"].index(-1)
    tree["split_type"][leaf] = 1
    tree.update(
        categories=[0],
        categories_nodes=[leaf],
        categories_segments=[0],
        categories_sizes=[1],
    )
    yield "categorical leaf", json.dumps(doc).encode()
    doc = json.loads(raw)
    tree = doc["learner"]["gradient_booster"]["model"]["trees"][0]
    tree["split_type"] = [[0]] * len(tree["left_children"])
    yield "nested split types", json.dumps(doc).encode()


def check_invalid(folder, model, x, y):
    rejected = []

    def reject(name, fn, *args, **kwargs):
        try:
            fn(*args, **kwargs)
        except (ValueError, TypeError):
            rejected.append(name)
        else:
            raise AssertionError(f"Accepted {name}")

    for fmt in ("json", "ubj"):
        raw = model.save_raw(raw_format=fmt)
        path = folder / f"bad.{fmt}"
        for name, data in malformed(raw):
            path.write_bytes(data)
            reject(f"{fmt}/{name}", load_model, path)
        if fmt == "json":
            for name, data in corrupt_trees(raw):
                path.write_bytes(data)
                reject(f"{fmt}/{name}", load_model, path)

    for name, params, labels in (
        ("linear", {"booster": "gblinear"}, y),
        ("vector", {"multi_strategy": "multi_output_tree"}, np.column_stack([y, y])),
    ):
        data = xgb.DMatrix(x, label=labels, nthread=1)
        unsupported = xgb.train(dict(nthread=1, **params), data, 2)
        reject(f"live/{name}", prepare, unsupported)
        for fmt in ("json", "ubj"):
            path = folder / f"{name}.{fmt}"
            unsupported.save_model(path)
            reject(f"{fmt}/{name}", load_model, path)

    plan = prepare(model)
    rows = x.copy()
    reject("infinite", plan.predict, np.full_like(rows, np.inf))
    reject("complex", plan.predict, rows + 1j)
    reject("complex sparse", plan.predict, csr_matrix(rows + 1j))
    reject("masked", plan.predict, np.ma.masked_less(rows, 0))
    reject("wrong feature count", plan.predict, rows[:, :-1])
    reject("wrong margin", plan.predict, rows, base_margin=np.zeros(len(rows) - 1))
    reject("overlapping output", plan.predict, rows, out=rows.ravel()[: len(rows)])
    reject("zero threads", prepare, model, threads=0)
    reject("too many threads", prepare, model, threads=4097)
    np.testing.assert_array_equal(rows, x)
    return rejected


def concurrent(folder, model, rows):
    paths = [folder / "model.json", folder / "model.ubj"]
    for path in paths:
        model.save_model(path)
    plans = [load_model(path, threads=2) for path in paths]
    rows.flags.writeable = False
    reference = [
        model.inplace_predict(rows, predict_type=t) for t in ("value", "margin")
    ]
    barrier = Barrier(WORKERS)

    def exercise(worker):
        buffer = np.empty_like(reference[0])
        barrier.wait(timeout=15)
        worst = 0.0
        for i in range(CALLS):
            n = BATCHES[(i + worker) % len(BATCHES)]
            raw = bool((i // len(BATCHES)) % 2)
            fmt = (i // (2 * len(BATCHES))) % 2
            plan = (
                plans[fmt]
                if i % (2 * len(BATCHES))
                else load_model(paths[fmt], threads=2)
            )
            expected = reference[raw][worker : worker + n]
            out = buffer[:n] if i < CALLS // 2 else None
            got = plan.predict(rows[worker : worker + n], output_margin=raw, out=out)
            assert out is None or got is out
            np.testing.assert_allclose(
                got, expected, rtol=1e-6, atol=1e-6, equal_nan=False
            )
            worst = max(worst, float(np.max(np.abs(got - expected))))
        return worst

    with ThreadPoolExecutor(WORKERS) as pool:
        return max(pool.map(exercise, range(WORKERS)))


def check_batches(model, rows):
    plan = prepare(model, threads=4)
    assert plan.packed_bytes
    reference = [
        model.inplace_predict(rows, predict_type=t) for t in ("value", "margin")
    ]

    def exercise(n):
        start = n % WORKERS
        batch = slice(start, start + n)
        out = np.empty(n, dtype=np.float32)
        worst = 0.0
        for raw in (False, True):
            expected = reference[raw][batch]
            got = plan.predict(rows[batch], output_margin=raw, out=out)
            assert got is out
            np.testing.assert_allclose(
                got, expected, rtol=1e-6, atol=1e-6, equal_nan=False
            )
            worst = max(worst, float(np.max(np.abs(got - expected), initial=0)))
        return worst

    with ThreadPoolExecutor(4) as pool:
        return max(pool.map(exercise, PACKED_BATCHES))


def check_sparse(x, y, rows):
    def wide(values):
        i, j = np.nonzero(~np.isnan(values))
        cols = np.linspace(1, 8191, values.shape[1], dtype=np.int32)
        return csr_matrix((values[i, j], (i, cols[j])), shape=(len(values), 8192))

    x, y = x.copy(), y.copy()
    x[::4, -1], y[::4] = 0, 1
    x[1::4, -1], y[1::4] = np.nan, 0
    model = xgb.train(
        {"objective": "binary:logistic", "nthread": 1, "max_depth": 6},
        xgb.DMatrix(wide(x), label=y, nthread=1),
        8,
    )
    plan = prepare(model)
    # Absent, explicitly zero, and stored NaN in the last feature.
    probe = csr_matrix(([0, np.nan], [8191, 8191], [0, 0, 1, 2]), (3, 8192), dtype="f")
    expected = model.inplace_predict(probe)
    assert expected[0] == expected[2] != expected[1]
    np.testing.assert_allclose(plan.predict(probe), expected, rtol=1e-6, atol=1e-6)
    duplicate = csr_matrix(([1, 2, -1], [8191, 0, 8191], [0, 3]), (1, 8192), dtype="f")
    np.testing.assert_allclose(
        plan.predict(duplicate), expected[1:2], rtol=1e-6, atol=1e-6
    )
    invalid = csr_matrix(([np.inf], [0], [0, 1]), (1, 8192), dtype="f")
    with np.testing.assert_raises(ValueError):
        plan.predict(invalid)
    return check_batches(model, wide(rows))


def main():
    assert xgb.__version__.startswith("3.5.") and not xgb.build_info().get("BLOOD")
    rng = np.random.default_rng(SEED)
    x = rng.standard_normal((4096, 9), dtype=np.float32)
    y = (x[:, 0] * x[:, 1] > x[:, 2]).astype(np.float32)
    x[rng.random(x.shape) < 0.1] = np.nan
    rows = rng.standard_normal((max(BATCHES) + WORKERS, x.shape[1]), dtype=np.float32)
    rows[::7, 1] = np.nan
    data = xgb.DMatrix(x, label=y, nthread=1)
    model = xgb.train(
        {"objective": "binary:logistic", "nthread": 1, "max_depth": 5}, data, 32
    )
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        rejected = check_invalid(folder, model, x, y)
        worst = concurrent(folder, model, rows)
    deep = xgb.train(
        {"objective": "binary:logistic", "nthread": 1, "max_depth": 12}, data, 32
    )
    assert max(tree_depth(json.loads(t)) for t in deep.get_dump(dump_format="json")) == 12
    repeated = rows[rng.integers(0, 271, len(rows))]
    repeated[1::8, 0] = -0.0
    repeated[2::8, 0] = 0.0
    assert prepare(deep).packed_bytes >= 4096 * 8

    # Exercise asymmetric trees with both missing and fully observed rows.
    def wide(values):
        indicators = np.eye(256, dtype=np.float32)[rng.integers(256, size=len(values))]
        return np.column_stack([values, indicators])

    spread = wide(x)
    wide_model = xgb.train(
        {"nthread": 1, "max_depth": 9, "seed": SEED},
        xgb.DMatrix(spread, label=spread[:, -1] + y, nthread=1),
        48,
    )
    wide_rows = wide(rows)
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "wide.ubj"
        wide_model.save_model(path)
        loaded = load_model(path, threads=4)
        complete = np.nan_to_num(wide_rows)
        np.testing.assert_array_equal(loaded.predict(complete), wide_model.inplace_predict(complete))
        for n in (1023, 1024, 1025):
            batch = complete[:n].copy()
            batch[n // 2] = np.nan
            np.testing.assert_array_equal(loaded.predict(batch), wide_model.inplace_predict(batch))
            for index, value in ((0, np.inf), (n // 2, -np.inf), (-1, np.inf)):
                invalid = batch.copy()
                invalid[index, -1] = value
                out = np.full(n, -1.0, dtype=np.float32)
                with np.testing.assert_raises(ValueError):
                    loaded.predict(invalid, out=out)
                np.testing.assert_array_equal(out, -1.0)
    stored = csr_matrix(rows)
    assert stored.nnz == rows.size
    stored.data[::19] = 0
    almost_full = stored.copy()
    almost_full.eliminate_zeros()
    errors = {
        "csr_all_stored": check_batches(model, stored),
        "csr_absent_zeros": check_batches(model, almost_full),
        "wide_dense": check_batches(wide_model, wide_rows),
        "repeated_rows": check_batches(deep, repeated),
        "depth_12": check_batches(deep, rows),
        "csr_8192": check_sparse(x, y, rows),
    }
    report = {
        "xgboost": xgb.__version__,
        "seed": SEED,
        "rejected": rejected,
        "workers": WORKERS,
        "calls": CALLS * WORKERS,
        "batches": BATCHES,
        "prediction_threads": 2,
        "packed": {
            "batches": PACKED_BATCHES,
            "prediction_threads": 4,
            "max_abs_error": errors,
        },
        "max_abs_error": max(worst, *errors.values()),
    }
    path = Path("build/inference-stress.json")
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(
        len(rejected),
        "invalid cases rejected,",
        report["calls"],
        "concurrent calls,",
        path,
    )


if __name__ == "__main__":
    faulthandler.dump_traceback_later(120, exit=True)
    main()
