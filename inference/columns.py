"""Check labeled and positional predictions from training through serialization."""

import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

import xgblood
from xgblood.inference import load_model, prepare


def reject(call, **kwargs):
    try:
        call(**kwargs)
    except ValueError:
        return
    raise AssertionError(f"{call.__name__} accepted invalid columns")


def check(plan, rows, expected, named):
    actual = plan.predict(rows)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(plan.predict(rows.to_numpy()), expected)
    swapped = rows.iloc[:, [1, 0, 2]]
    positional = plan.predict(swapped.to_numpy())
    delta = float(np.abs(positional - expected).max())
    assert delta > 0.1, "The fixture must expose silent mispredictions"
    invalid = {"duplicate": rows.iloc[:, [0, 0, 2]], "missing": rows.iloc[:, :2]}
    if named:
        invalid["swapped"] = swapped
        invalid["renamed"] = rows.set_axis(["A", "B", "C"], axis=1)
    else:
        np.testing.assert_array_equal(plan.predict(swapped), positional)
    for frame in invalid.values():
        reject(plan.predict, x=frame)
        reject(plan.predict, x=frame, base_margin=np.zeros(len(rows), dtype="f4"))
    return {"rejected": sorted(invalid), "max_swap_error_if_positional": delta}


def main():
    data = np.random.default_rng(901).normal(size=(1024, 3)).astype("f4")
    labels = (data[:896, 0] > data[:896, 1]).astype("f4")
    columns = {
        "sklearn": ["speed", "cost", "café"],
        "numeric": [3, 1, 2],
        "multiindex": pd.MultiIndex.from_tuples([("x", 0), ("x", 1), ("y", 0)]),
        "unnamed": None,
    }
    results = {}
    with tempfile.TemporaryDirectory() as tmp:
        file = Path(tmp) / "model.json"
        ubj = file.with_suffix(".ubj")
        for name, keys in columns.items():
            frame = pd.DataFrame(data, columns=keys)
            train, rows = frame.iloc[:896], frame.iloc[896:]
            named = keys is not None
            features = train if named else train.to_numpy()
            if name == "sklearn":
                model = xgb.XGBClassifier(n_estimators=8, n_jobs=1).fit(
                    features, labels
                )
                booster = model.get_booster()
            else:
                matrix = xgb.DMatrix(features, label=labels, nthread=1)
                booster = xgb.train({"nthread": 1}, matrix, 8)
            expected = booster.inplace_predict(rows)
            booster.save_model(file)
            booster.save_model(ubj)
            direct = xgblood.load_model(file)
            plans = {
                "live": prepare(booster),
                "json": load_model(file),
                "ubjson": load_model(ubj),
                "direct": direct,
                "prepared_direct": prepare(direct),
            }
            direct.save_model(file)
            plans["reexport"] = load_model(file)
            checks = [check(plan, rows, expected, named) for plan in plans.values()]
            assert all(result == checks[0] for result in checks)
            native = xgblood.train(features, labels, num_boost_round=8)
            reject(xgblood.train, x=train.iloc[:, [0, 0, 2]], y=labels)
            if named:
                wrong = train.iloc[:, [1, 0, 2]]
                reject(xgblood.train, x=wrong, y=labels, xgb_model=native)
                reject(xgblood.train, x=train, y=labels, eval_set=(wrong, labels))
            native = xgblood.train(
                data[:896], labels, num_boost_round=1, xgb_model=native
            )
            native.save_model(file)
            back = xgb.Booster(model_file=file, params={"nthread": 1})
            assert back.feature_names == booster.feature_names
            results[name] = {
                "sources": list(plans),
                "imported": checks[0],
                "trained": check(
                    prepare(native), rows, back.inplace_predict(rows), named
                ),
            }
            invalid = json.loads(file.read_bytes())
            invalid["learner"]["feature_names"] = ["a", "a", "b"]
            file.write_text(json.dumps(invalid))
            reject(load_model, path=file)
    report = {"pandas": pd.__version__, "xgboost": xgb.__version__, "cases": results}
    target = Path(__file__).resolve().parents[1] / "evidence/inference-columns.json"
    target.write_text(json.dumps(report, indent=2) + "\n")
    print(len(results), "column layouts verified", target)


if __name__ == "__main__":
    main()
