"""Run end-to-end parity gates before measuring any speedups."""

import argparse
import json
import platform
import subprocess
import sys
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np
import xgboost as xgb

import xgblood as blood
from fixtures import datasets
from reference import BASELINE, digest, fit


def equal(a, b, exact=False):
    assert a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all()
    if exact:
        np.testing.assert_array_equal(a, b)
    else:
        np.testing.assert_allclose(a, b, atol=1e-5, rtol=1e-5)
    return float(np.max(np.abs(a - b)))


def measure(functions, repeats, inner=1):
    observations = {k: [] for k in functions}
    for fn in functions.values():
        fn()
    for i in range(repeats):
        order = list(functions)
        order = order[i % len(order) :] + order[: i % len(order)]
        for k in order:
            fn = functions[k]
            start = perf_counter_ns()
            for _ in range(inner):
                fn()
            observations[k].append((perf_counter_ns() - start) / inner)
    times = {k: median(v) for k, v in observations.items()}
    return dict(
        inner=inner,
        samples_ns=observations,
        median_ns=times,
        ratios={k: v / times["blood"] for k, v in times.items() if k != "blood"},
    )


def once(fn):
    start = perf_counter_ns()
    result = fn()
    return result, perf_counter_ns() - start


def compare_trees(a, b):
    equal(a.roots, b.roots, True)
    for field in ("feature", "left", "right", "default_left"):
        equal(a.nodes[field], b.nodes[field], True)
    mask = a.nodes["left"] != -1
    np.testing.assert_array_equal(a.nodes["value"][mask], b.nodes["value"][mask])
    return dict(
        nodes=len(a.nodes),
        splits=int(mask.sum()),
        max_leaf_error=equal(a.nodes["value"][~mask], b.nodes["value"][~mask]),
    )


def probes(nodes, cols):
    split = nodes[nodes["left"] != -1]
    values = split["value"]
    finite = np.isfinite(values)
    values = values[finite]
    rows = np.zeros((4 * len(values), cols), dtype="f")
    rows[np.arange(len(rows)), np.repeat(split["feature"][finite], 4)] = np.column_stack(
        [values, np.nextafter(values, -np.inf), np.nextafter(values, np.inf), np.full_like(values, np.nan)]
    ).ravel()
    return rows


def run(case, before, repeats):
    name, x, y, w, z, t, rounds, params = case
    assert digest(x, y, w, z, t) == before["input_sha256"]
    train_ref = lambda: fit(x, y, w, rounds, params)
    train_blood = lambda: blood.train(x, y, weight=w, num_boost_round=rounds, **params)
    ref, fit_ref_ns = once(train_ref)
    model, fit_blood_ns = once(train_blood)
    expected, predict_ref_ns = once(lambda: ref.inplace_predict(z))
    actual, predict_blood_ns = once(lambda: model.predict(z))
    assert digest(expected) == before["output_sha256"]
    result = dict(
        train_shape=x.shape,
        test_shape=z.shape,
        rounds=rounds,
        params=params,
        first_ns=dict(
            fit_ref=fit_ref_ns,
            fit_blood=fit_blood_ns,
            predict_ref=predict_ref_ns,
            predict_blood=predict_blood_ns,
        ),
        prediction_max_error=equal(expected, actual),
    )
    src, dst = Path("build/upstream.json"), Path("build/blood.json")
    _, save_ref = once(lambda: ref.save_model(src))
    _, save_blood = once(lambda: model.save_model(dst))
    imported, load_blood = once(lambda: blood.load_model(src))
    reloaded, load_ref = once(lambda: xgb.Booster(params={"nthread": 1}, model_file=dst))
    result["json_ns"] = dict(
        save_ref=save_ref, save_blood=save_blood, import_blood=load_blood, import_ref=load_ref
    )
    result.update(compare_trees(imported, model))
    rows = np.vstack([z, probes(imported.nodes, x.shape[1])])
    result["checked_rows"] = len(rows)
    dm = xgb.DMatrix(rows, nthread=1)
    for key, options in [
        ("margin", dict(output_margin=True)),
        ("prediction", {}),
        ("leaf", dict(pred_leaf=True)),
    ]:
        truth = ref.predict(dm, **options)
        for which, predicted in [
            ("trained", model.predict(rows, **options)),
            ("imported", imported.predict(rows, **options)),
            ("exported", reloaded.predict(dm, **options)),
        ]:
            result[which + "_" + key + "_error"] = equal(truth, predicted, key == "leaf")
    for n in [1, 15, 16, 63, 64, 65, 127, 128]:
        if len(rows) >= n:
            equal(ref.inplace_predict(rows[:n]), imported.predict(rows[:n]))
    if repeats:
        result["fit"] = measure({"upstream": train_ref, "blood": train_blood}, repeats)
        for label, q in [("one", z[:1]), ("batch", z)]:
            # A supplied base margin disables reuse of the previous output in GBTree::PredictBatch.
            cached, setup = once(
                lambda: xgb.DMatrix(q, base_margin=np.tile(imported.base, (len(q), 1)), nthread=1)
            )
            functions = dict(
                inplace=lambda: ref.inplace_predict(q),
                dmatrix=lambda: ref.predict(cached),
                blood=lambda: imported.predict(q),
            )
            equal(functions["inplace"](), functions["dmatrix"]())
            equal(functions["inplace"](), functions["blood"]())
            result[label] = measure(functions, repeats, 100 if label == "one" else 5)
            result[label]["dmatrix_setup_ns"] = setup
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--repeats", type=int, default=9)
    args = parser.parse_args()
    before = json.loads(BASELINE.read_text())
    assert xgb.__version__ == before["xgboost"]
    cases = {}
    for case in datasets():
        name = case[0]
        try:
            result = run(case, before["cases"][name], 0 if args.verify else args.repeats)
            cases[name] = result
            print(
                name,
                "pass",
                *[result[k]["ratios"] for k in ("fit", "one", "batch") if k in result],
                flush=True,
            )
        except Exception as exc:
            cases[name] = {"failure": repr(exc)}
            print(name, "FAIL", repr(exc)[:600], flush=True)

    def startup(package):
        return [
            once(lambda: subprocess.run([sys.executable, "-c", "import " + package], check=True))[1]
            for _ in range(3)
        ]

    data = dict(
        platform=platform.platform(),
        python=platform.python_version(),
        numpy=np.__version__,
        xgboost=xgb.__version__,
        threads=1,
        cases=cases,
    )
    if sys.platform == "darwin":
        data["cpu"] = subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip()
    if not args.verify:
        data["process_import_ns"] = {p: startup(p) for p in ("xgboost", "xgblood")}
    target = "verification" if args.verify else "benchmark"
    if sys.platform == "linux":
        target += "-linux"
    Path(f"evidence/{target}.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    if any("failure" in v for v in cases.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
