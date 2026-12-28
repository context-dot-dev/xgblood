"""Exercise JSON interchange through both public predictors, including exact split probes."""

import json
import tempfile
import warnings
from pathlib import Path

import numpy as np
import xgboost as xgb

import xgblood
from benchmark import equal, probes
from xgblood.model_io import OBJECTIVES

OUTPUTS = [("margin", {"output_margin": True}), ("prediction", {}), ("leaf", {"pred_leaf": True})]


def fixtures():
    params = {
        "reg:quantileerror": {"quantile_alpha": [0.1, 0.5, 0.95]},
        "reg:expectileerror": {"expectile_alpha": [0.2, 0.5, 0.8]},
        "reg:tweedie": {"tweedie_variance_power": 1.35},
        "reg:pseudohubererror": {"huber_slope": 0.7},
    }
    for obj in OBJECTIVES:
        yield obj, obj, params.get(obj, {})
    yield "two_targets", "reg:squarederror", {}
    yield "degenerate", "binary:logistic", {}
    yield "missing_only", "reg:squarederror", {}
    yield "high_logit", "binary:logistic", {"base_score": 0.99999}
    yield "tiny_logit", "binary:logistic", {"base_score": 0.000001}
    dropout = {"rate_drop": 0.4, "one_drop": True}
    forest = {"num_parallel_tree": 4, "subsample": 0.8, "colsample_bynode": 0.75}
    yield "random_forest", "reg:squarederror", forest
    yield "multi_forest", "multi:softprob", forest
    yield "dropout", "binary:logistic", dropout
    yield "multi_forest_dropout", "multi:softprob", {**forest, **dropout}


def oracle(name, obj, params, x, y, rng):
    if obj.startswith("multi:"):
        y = np.digitize(y, [0.55, 1.2])
        params = dict(params, num_class=3)
    if obj.startswith(("binary:", "rank:")) or obj == "reg:logistic":
        y = (y > 0.72).astype("f4")
    if name == "two_targets":
        y = np.column_stack([y, y**2])
    if name == "degenerate":
        y[:] = 0
    if name == "missing_only":
        y = np.isnan(x[:, 0]).astype("f4")
    data = xgb.DMatrix(x, label=y, nthread=1)
    if obj.startswith("rank:"):
        data.set_group([16] * (len(y) // 16))
    else:
        data.set_weight(rng.uniform(0.1, 2, size=len(y)))
    if obj == "survival:aft":
        data.set_info(label_lower_bound=y, label_upper_bound=y)
    return xgb.train(dict(objective=obj, max_depth=3, nthread=1, **params), data, 6)


def compare(model, folder, rng):
    source = folder / "source.json"
    candidate = folder / "candidate.json"
    model.save_model(source)
    blood = xgblood.load_model(source)
    blood.save_model(candidate)
    restored = xgblood.load_model(candidate)
    upstream = xgb.Booster(model_file=candidate)
    np.testing.assert_array_equal(blood.nodes, restored.nodes)
    np.testing.assert_array_equal(blood.roots, restored.roots)

    rows = rng.normal(size=(256, blood.n_features)).astype("f4")
    rows[rng.uniform(size=rows.shape) < 0.16] = np.nan
    rows = np.vstack([rows, probes(blood.nodes, blood.n_features)])
    check = xgb.DMatrix(rows, nthread=1)
    errors = {}
    for key, options in OUTPUTS:
        expected = model.predict(check, **options)
        results = [
            blood.predict(rows, **options),
            restored.predict(rows, **options),
            upstream.predict(check, **options),
        ]
        errors[key] = max(equal(expected, got, key == "leaf") for got in results)
    return {"rows": len(rows), "max_error": errors}


def native_roundtrip(x, y, folder):
    path = folder / "trained.json"
    results = {}
    check = xgb.DMatrix(x, nthread=1)
    for obj in xgblood._losses:
        params = {"quantile_alpha": 0.5} if obj == "reg:quantileerror" else {}
        if obj == "reg:expectileerror":
            params = {"expectile_alpha": 0.3}
        labels = y
        if obj.startswith("multi:"):
            labels = np.digitize(y, [0.55, 1.2])
            params["num_class"] = 3
        if obj.startswith("binary:") or obj == "reg:logistic":
            labels = (y > 0.72).astype("f4")
        model = xgblood.train(x, labels, objective=obj, max_depth=4, base_score=0.42, **params)
        model.save_model(path)
        restored = xgblood.load_model(path)
        upstream = xgb.Booster(model_file=path)
        np.testing.assert_array_equal(model.nodes, restored.nodes)
        np.testing.assert_array_equal(model.roots, restored.roots)
        errors = {}
        for key, options in OUTPUTS:
            predicted = model.predict(x, **options)
            equal(predicted, restored.predict(x, **options), exact=True)
            errors[key] = equal(upstream.predict(check, **options), predicted, key == "leaf")
        results[obj] = errors
    return results


def reject_invalid(folder, rng):
    path = folder / "invalid.json"
    rejected = []

    def reject(name):
        try:
            xgblood.load_model(path)
        except ValueError:
            rejected.append(name)
        else:
            raise AssertionError(f"Accepted {name}")

    x = rng.integers(0, 3, size=(256, 4))
    y = x[:, 0] + x[:, 1]
    for name in ("categorical", "vector", "linear"):
        data = xgb.DMatrix(
            x,
            label=np.column_stack([y, y]) if name == "vector" else y,
            feature_types=["c"] * 4 if name == "categorical" else None,
        )
        params = {
            "categorical": {},
            "vector": {"multi_strategy": "multi_output_tree"},
            "linear": {"booster": "gblinear"},
        }[name]
        xgb.train(dict(nthread=1, **params), data, 3).save_model(path)
        if name == "categorical":
            doc = json.loads(path.read_bytes())
            doc["learner"]["gradient_booster"]["model"]["trees"][0]["categories"][0] = -1
            path.write_text(json.dumps(doc))
            name = "negative category"
        reject(name)
    valid = xgb.train(dict(nthread=1), xgb.DMatrix(x, label=y), 3).save_raw(raw_format="json")
    for field, value in [
        ("left_children", 0),
        ("parents", 42),
        ("split_indices", 9999),
        ("split_type", 1),
        ("split_conditions", float("nan")),
        ("right_children", -1),
        ("left_children", 2**32 + 1),
        ("left_children", 1.1),
        ("default_left", 3),
        ("weight_drop", [1]),
        ("tree_info", [1, 0, 0]),
    ]:
        doc = json.loads(valid)
        model = doc["learner"]["gradient_booster"]["model"]
        if field in ("weight_drop", "tree_info"):
            model[field] = value
        else:
            model["trees"][0][field][0] = value
        path.write_text(json.dumps(doc))
        reject(f"{field}={value}")
    return rejected


if __name__ == "__main__":
    warnings.filterwarnings("ignore", message=".*deprecated.*", module="xgboost.*")
    rng = np.random.default_rng(197)
    x = rng.normal(size=(384, 5)).astype("f4")
    x[rng.uniform(size=x.shape) < 0.12] = np.nan
    y = rng.uniform(0.01, 2, size=len(x)).astype("f4")
    cases = {}
    with tempfile.TemporaryDirectory() as directory:
        folder = Path(directory)
        for name, obj, params in fixtures():
            cases[name] = compare(oracle(name, obj, params, x, y, rng), folder, rng)
        trained = native_roundtrip(x, y, folder)
        rejected = reject_invalid(folder, rng)
    results = {
        "xgboost": xgb.__version__,
        "cases": cases,
        "native_roundtrip": trained,
        "rejected": rejected,
    }
    Path("evidence").mkdir(exist_ok=True)
    Path("evidence/interchange.json").write_text(json.dumps(results, indent=2) + "\n")
    print(
        f"{len(cases)} shared-model cases, {len(trained)} native roundtrips, {len(rejected)} invalid models rejected"
    )
