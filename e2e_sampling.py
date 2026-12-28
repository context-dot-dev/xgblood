"""Compare CPU sampling and forest continuation against the installed upstream wheel."""

import json
import tempfile
from pathlib import Path

import numpy as np
import xgboost as xgb

import xgblood


def run(folder):
    rng = np.random.default_rng(987)
    x = rng.integers(-8, 10, size=(512, 11)).astype("f4")
    y = np.sin(x[:, 1]) + x[:, 4] * 0.2 + x[:, 2] * x[:, 3] * 0.05 + rng.normal(0, 0.1, len(x))
    x[rng.random(x.shape) < 0.09] = np.nan
    checks = rng.normal(size=(128, 11)).astype("f4")
    checks[rng.random(checks.shape) < 0.1] = np.nan
    rows = xgb.DMatrix(checks, nthread=1)
    forest = dict(
        subsample=0.7,
        colsample_bytree=0.85,
        colsample_bylevel=0.82,
        colsample_bynode=0.65,
        num_parallel_tree=3,
    )
    cases = {}
    for name, options in [
        ("weighted", dict(**forest)),
        ("gradient", dict(subsample=0.5, sampling_method="gradient_based")),
        ("gradient_empty", dict(subsample=0.001, sampling_method="gradient_based")),
        ("weighted_gradient", dict(**forest, sampling_method="gradient_based")),
        (
            "gradient_multi",
            dict(**forest, sampling_method="gradient_based", objective="multi:softprob", num_class=3),
        ),
        ("rows", dict(subsample=0.75)),
        ("tree", dict(colsample_bytree=0.6)),
        ("level", dict(colsample_bylevel=0.7)),
        ("node", dict(colsample_bynode=0.8)),
        ("forest", forest),
        ("round_seed", dict(**forest, seed_per_iteration=True)),
        ("multiclass", dict(**forest, objective="multi:softprob", num_class=3)),
    ]:
        labels = np.digitize(y, [-0.5, 0.5]) if "num_class" in options else y
        params = dict(seed=107, max_depth=4, learning_rate=0.3, **options)
        weights = np.linspace(0.0, 4.0, x.shape[1]) if name.startswith("weighted") else None
        data = xgb.DMatrix(x, label=labels, nthread=1, feature_weights=weights)
        oracle = xgb.train(dict(nthread=1, **params), data, 4)
        expected = oracle.predict(rows)
        leaves = oracle.predict(rows, pred_leaf=True)
        params["feature_weights"] = weights
        blood = xgblood.train(x, labels, num_boost_round=4, **params)
        first = xgblood.train(x, labels, num_boost_round=2, **params)
        continued = xgblood.train(x, labels, num_boost_round=2, xgb_model=first, **params)
        path = folder / "forest.json"
        blood.save_model(path)
        upstream = xgb.Booster(params={"nthread": 1}, model_file=path)
        np.testing.assert_allclose(blood.predict(checks), expected, atol=1e-5, rtol=1e-5, err_msg=name)
        np.testing.assert_array_equal(blood.predict(checks, pred_leaf=True), leaves)
        np.testing.assert_array_equal(continued.nodes, blood.nodes)
        np.testing.assert_allclose(upstream.predict(rows), expected, atol=1e-5, rtol=1e-5)
        cases[name] = {
            "trees": len(blood.roots),
            "max_error": float(abs(expected - blood.predict(checks)).max()),
        }
    return cases


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as directory:
        results = {"xgboost": xgb.__version__, "cases": run(Path(directory))}
    Path("evidence").mkdir(exist_ok=True)
    Path("evidence/sampling.json").write_text(json.dumps(results, indent=2) + "\n")
    print(f"{len(results['cases'])} sampling cases passed")
