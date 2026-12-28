"""Compare scalar quantile and absolute-error training with XGBoost 3.5."""

import json
import tempfile
from pathlib import Path

import numpy as np
import xgboost as xgb

import xgblood


def compare(folder, x, y, checks, weights, params):
    rounds = 8
    data = xgb.DMatrix(x, label=y, weight=weights, nthread=1)
    model = xgb.train(dict(nthread=1, **params), data, rounds)
    learner = json.loads(model.save_raw(raw_format="json"))["learner"]
    expected_base = np.asarray(json.loads(learner["learner_model_param"]["base_score"]))
    blood = xgblood.train(x, y, weight=weights, num_boost_round=rounds, **params)
    np.testing.assert_array_equal(blood.base, expected_base.astype("f4"))
    path = folder / "native.json"
    blood.save_model(path)
    restored = xgb.Booster(params={"nthread": 1}, model_file=path)
    rows = xgb.DMatrix(checks, nthread=1)
    expected = model.predict(rows)
    got = blood.predict(checks)
    np.testing.assert_allclose(got, expected, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(restored.predict(rows), expected, atol=1e-5, rtol=1e-5)
    np.testing.assert_array_equal(
        blood.predict(checks, pred_leaf=True), model.predict(rows, pred_leaf=True)
    )
    return {"base": float(blood.base[0]), "max_error": float(np.max(np.abs(expected - got)))}


def run(folder):
    rng = np.random.default_rng(789)
    x = rng.integers(-6, 7, size=(512, 4)).astype("f4")
    y = (x[:, 0] + x[:, 1] * x[:, 2] / 2).astype("f4")
    x[rng.random(x.shape) < 0.1] = np.nan
    checks = rng.normal(size=(96, 4)).astype("f4")
    checks[rng.random(checks.shape) < 0.1] = np.nan
    weights = rng.integers(0, 5, len(y)).astype("f4")
    rng = np.random.default_rng(721)
    continuous = rng.normal(size=(512, 4)).astype("f4")
    target = (continuous[:, 0] + continuous[:, 1] * continuous[:, 2] / 2).astype("f4")
    fractional = rng.uniform(0, 5, len(target)).astype("f4")
    cases = {}
    for alpha in [None, 0.0, 0.25, 0.5, 0.9, 1.0]:
        params = dict(objective="reg:absoluteerror", max_depth=4)
        if alpha is not None:
            params.update(objective="reg:quantileerror", quantile_alpha=alpha)
        label = "absolute" if alpha is None else f"q{alpha}"
        for name, w in [("plain", None), ("weighted", weights)]:
            cases[f"{label}_{name}"] = compare(folder, x, y, checks, w, params)
        cases[f"{label}_continuous"] = compare(folder, continuous, target, checks, fractional, params)
        if alpha in (None, 0.5):
            cases[f"{label}_constant"] = compare(folder, x, np.ones_like(y), checks, weights, params)
    return cases


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as directory:
        results = {"xgboost": xgb.__version__, "cases": run(Path(directory))}
    Path("evidence").mkdir(exist_ok=True)
    Path("evidence/quantile.json").write_text(json.dumps(results, indent=2) + "\n")
    print(f"{len(results['cases'])} quantile and absolute-error cases passed")
