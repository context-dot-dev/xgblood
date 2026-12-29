"""Real XGBoost models and boundary inputs for the prediction checks."""

import numpy as np
import xgboost as xgb

from xgblood.model_io import OBJECTIVES


def equal(a, b, exact=False):
    assert a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all()
    if exact:
        np.testing.assert_array_equal(a, b)
    else:
        np.testing.assert_allclose(a, b, atol=1e-5, rtol=1e-5)
    return float(np.max(np.abs(a - b)))


def probes(nodes, cols):
    split = nodes[nodes["left"] != -1]
    values = split["value"]
    finite = np.isfinite(values)
    values = values[finite]
    rows = np.zeros((4 * len(values), cols), dtype="f")
    rows[np.arange(len(rows)), np.repeat(split["feature"][finite], 4)] = (
        np.column_stack(
            [
                values,
                np.nextafter(values, -np.inf),
                np.nextafter(values, np.inf),
                np.full_like(values, np.nan),
            ]
        ).ravel()
    )
    return rows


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
