"""Differential end-to-end tests for native training, reload and rejection paths."""

import json
import warnings
from pathlib import Path

import numpy as np
import xgboost as xgb

import xgblood as blood
from benchmark import compare_trees, equal
from reference import fit


def main():
    warnings.filterwarnings("ignore", message=".*deprecated.*")
    rng = np.random.default_rng(721)
    x = rng.normal(size=(1024, 7)).astype("f")
    x[rng.uniform(size=x.shape) < 0.1] = np.nan
    y = rng.uniform(0.1, 2.0, len(x)).astype("f")
    z = rng.normal(size=(160, 7)).astype("f")
    z[rng.uniform(size=z.shape) < 0.05] = np.nan
    results = {}
    for objective in blood._losses:
        for auto in (True, False):
            params = dict(objective=objective, max_depth=4, learning_rate=0.3, max_bin=64)
            if not auto:
                params["base_score"] = 0.42
            target = y
            if objective.startswith("binary:") or objective == "reg:logistic":
                target = (y > 1.21).astype("f")
                if objective != "binary:hinge":
                    params["scale_pos_weight"] = 1.75
            if objective.startswith("multi:"):
                params["num_class"] = 3
                target = np.digitize(y, [0.55, 1.2]).astype("f")
            if objective == "reg:expectileerror":
                params["expectile_alpha"] = 0.3
            if objective == "reg:quantileerror":
                params["quantile_alpha"] = 0.5
            if objective == "reg:tweedie":
                params["tweedie_variance_power"] = 1.33
            if objective == "reg:pseudohubererror":
                params["huber_slope"] = 1.2
            weight = rng.uniform(0.12, 2.0, len(y)).astype("f") if auto else None
            key = objective + ("_auto" if auto else "_explicit")
            try:
                ref = fit(x, target, weight, 12, params)
                model = blood.train(x, target, weight=weight, num_boost_round=12, **params)
                ref.save_model("build/source.json")
                comparison = compare_trees(blood.load_model("build/source.json"), model)
                model.save_model("build/output.json")
                back = xgb.Booster(params={"nthread": 1}, model_file="build/output.json")
                for kind, args in [
                    ("margin", {"output_margin": True}),
                    ("prediction", {}),
                    ("leaf", {"pred_leaf": True}),
                ]:
                    dm = xgb.DMatrix(z, nthread=1)
                    expected = ref.predict(dm, **args)
                    comparison[kind] = equal(expected, model.predict(z, **args), kind == "leaf")
                    equal(expected, back.predict(dm, **args), kind == "leaf")
                results[key] = comparison
            except Exception as exc:
                results[key] = dict(failure=repr(exc))
                print(key, repr(exc)[:300])
    for kwargs in [
        dict(max_bin=1),
        dict(num_class=2),
        dict(weight=-y),
        dict(weight=y[:-1]),
        dict(objective="binary:logistic"),
        dict(objective="unknown"),
        dict(max_depth=-1),
        dict(reg_alpha=-1),
        dict(learning_rate=np.nan),
        dict(num_boost_round=0),
    ]:
        try:
            blood.train(x, y, **kwargs)
        except ValueError:
            continue
        raise AssertionError("invalid argument accepted")
    Path("evidence/objectives.json").write_text(json.dumps(results, indent=2) + "\n")
    print(len(results), "objective cases, 10 negative cases")
    assert all("failure" not in v for v in results.values())


if __name__ == "__main__":
    main()
