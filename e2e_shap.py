"""Compare exact per-feature contributions to upstream and reconstruct raw margins."""

import json
import tempfile
from pathlib import Path

import numpy as np
import xgboost as xgb

import xgblood


def check(path, model, x):
    model.save_model(path)
    if isinstance(model, xgb.Booster):
        blood = xgblood.load_model(path)
    else:
        blood = model
        model = xgb.Booster(params={"nthread": 1}, model_file=path)
    splits = blood.nodes[blood.nodes["left"] >= 0]
    probes = [np.full(x.shape[1], np.nan, dtype="f4")]
    for node in splits[:24]:
        threshold = node["value"]
        if np.isfinite(threshold):
            row = np.zeros(x.shape[1], dtype="f4")
            row[node["feature"]] = threshold
            probes.append(row)
    rows = np.vstack([x, probes])
    data = xgb.DMatrix(rows, nthread=1)
    expected = model.predict(data, pred_contribs=True)
    margin = model.predict(data, output_margin=True)
    got = blood.predict(rows, pred_contribs=True)
    if got.shape != expected.shape or not np.isfinite(got).all():
        raise AssertionError("Invalid contribution shape or non-finite values")
    total = got.sum(axis=-1)
    np.testing.assert_allclose(got, expected, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(total, margin, atol=1e-5, rtol=1e-5)
    approx = blood.predict(rows, pred_contribs=True, approx_contribs=True)
    reference = model.predict(data, pred_contribs=True, approx_contribs=True)
    np.testing.assert_allclose(approx, reference, rtol=1e-5, atol=1e-5)
    matrix = blood.predict(rows, pred_interactions=True)
    baseline = model.predict(data, pred_interactions=True)
    np.testing.assert_allclose(matrix, baseline, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(matrix, matrix.swapaxes(-1, -2), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(matrix.sum(axis=-1), got, rtol=1e-5, atol=1e-5)
    initial = np.linspace(-1, 1, len(rows) * len(blood.base), dtype="f4").reshape(len(rows), -1)
    data.set_base_margin(initial)
    adjusted = blood.predict(rows, pred_interactions=True, base_margin=initial)
    np.testing.assert_allclose(adjusted, model.predict(data, pred_interactions=True), rtol=1e-5, atol=1e-5)
    for method, features, error in [
        (model.predict, data, xgb.core.XGBoostError),
        (blood.predict, rows, ValueError),
    ]:
        with np.testing.assert_raises_regex(error, "Approximate feature interactions are deprecated"):
            method(features, pred_interactions=True, approx_contribs=True)
    return {
        "approx_error": float(np.abs(approx - reference).max()),
        "interaction_error": float(np.abs(matrix - baseline).max()),
        "shape": list(got.shape),
        "max_error": float(np.abs(got - expected).max()),
        "max_margin_error": float(np.abs(total - margin).max()),
    }


def run(folder):
    rng = np.random.default_rng(492)
    x = rng.normal(size=(1024, 5)).astype("f4")
    x[rng.random(x.shape) < 0.15] = np.nan
    v = np.nan_to_num(x)
    y = (np.sin(v[:, 0] * 2) + v[:, 1] * v[:, 2] + np.isnan(x[:, 0])).astype("f4")
    rows = rng.normal(size=(64, 5)).astype("f4")
    rows[rng.random(rows.shape) < 0.2] = np.nan
    cases = {}
    for name, objective, labels, features, rounds in [
        ("constant", "reg:squarederror", np.ones_like(y), 5, 2),
        ("repeated_feature", "reg:squarederror", np.sin(3 * v[:, 0]), 1, 6),
        ("weighted_missing", "binary:logistic", (y > 0).astype("f4"), 5, 9),
        ("multiclass", "multi:softprob", np.digitize(y, [-0.5, 0.5]), 5, 5),
    ]:
        p = dict(objective=objective, max_depth=6, nthread=1, reg_lambda=0.3)
        if name == "multiclass":
            p["num_class"] = 3
        weights = rng.uniform(0.1, 2, len(x)) if name == "weighted_missing" else None
        data = xgb.DMatrix(x[:, :features], label=labels, weight=weights, nthread=1)
        model = xgb.train(p, data, rounds)
        if name == "repeated_feature" and max(t.count("[f0<") for t in model.get_dump()) < 2:
            raise AssertionError("Expected repeated splits on the only feature")
        cases[name] = check(folder / "model.json", model, rows[:, :features])
    categories = x.copy()
    categories[:, 0] = rng.integers(64, size=len(x))
    types = ["c"] + ["q"] * 4
    data = xgb.DMatrix(categories, label=y + np.sin(categories[:, 0]), feature_types=types, nthread=1)
    categorical = xgb.train(dict(max_depth=4, nthread=1), data, 4)
    cases["categorical"] = check(folder / "category.json", categorical, categories[:64])
    native = xgblood.train(x, y, num_boost_round=6, max_depth=5)
    cases["blood_trained"] = check(folder / "native.json", native, rows)
    return cases


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as directory:
        results = {"xgboost": xgb.__version__, "cases": run(Path(directory))}
    Path("evidence").mkdir(exist_ok=True)
    Path("evidence/shap.json").write_text(json.dumps(results, indent=2) + "\n")
    print(f"{len(results['cases'])} SHAP cases passed")
