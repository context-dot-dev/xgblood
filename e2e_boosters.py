"""Cross-train and reload linear and vector-leaf models with two independent runtimes."""

import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


def workloads():
    rng = np.random.default_rng(995)
    x = rng.normal(size=(500, 12)).astype("f4")
    y = rng.uniform(0.1, 2, len(x)).astype("f4")
    x[rng.uniform(size=x.shape) < 0.12] = np.nan
    labels = {
        "reg:squarederror": y,
        "reg:absoluteerror": y,
        "binary:logistic": y > 0.73,
        "multi:softprob": np.digitize(y, [0.6, 1.2]),
    }
    for obj, target in labels.items():
        params = dict(
            booster="gblinear",
            updater="coord_descent",
            objective=obj,
            eta=0.19,
            reg_alpha=0.001,
            reg_lambda=0.02,
        )
        if obj.startswith("multi:"):
            params["num_class"] = 3
        yield "linear-" + obj.split(":")[1], params, 16, x, target, np.linspace(0.5, 2, len(x))

    rng = np.random.default_rng(41)
    x = rng.normal(size=(143, 8)).astype("f4")
    y = np.column_stack([x[:, 0], x[:, 1] ** 2, x[:, 3] * x[:, 1]])
    x[rng.uniform(size=x.shape) < 0.13] = np.nan
    weights = rng.uniform(0.4, 1.6, size=len(x))
    for name, target, extra in [
        ("normal", y[:, 0], dict(objective="reg:normal")),
        ("absolute", y, dict(objective="reg:absoluteerror")),
        ("quantile", y[:, 0], dict(objective="reg:quantileerror", quantile_alpha=[0.1, 0.5, 0.8])),
        ("expectile", y[:, 0], dict(objective="reg:expectileerror", expectile_alpha=[0.1, 0.5, 0.8])),
        ("projection", y, dict(multi_projection_ratio=0.67)),
        ("forest", y, dict(num_parallel_tree=2)),
        ("squared", y, {}),
        ("lossguide", y, dict(grow_policy="lossguide", max_leaves=5)),
        (
            "mixed",
            y.argmax(axis=1),
            dict(objective="multi:softprob", num_class=3, num_parallel_tree=2, rate_drop=0.5),
        ),
        ("softprob", y.argmax(axis=1), dict(objective="multi:softprob", num_class=3)),
    ]:
        params = dict(multi_strategy="multi_output_tree", max_depth=3, min_child_weight=2, **extra)
        yield "vector-" + name, params, 6, x, target, weights


def outputs(model, matrix, linear):
    values = dict(prediction=model.predict(matrix), margin=model.predict(matrix, output_margin=True))
    if linear:
        values["contribution"] = model.predict(matrix, pred_contribs=True)
    else:
        values["leaf"] = model.predict(matrix, pred_leaf=True)
    return values


def malformed_models(raw, linear):
    def edit(key, value, section):
        doc = json.loads(raw)
        learner = doc["learner"]
        data = learner["gradient_booster"]["model"]
        target = {
            "meta": learner["learner_model_param"],
            "model": data,
            "learner": learner,
            "tree": data.get("trees", [{}])[0],
            "spec": data.get("gbtree_model_param"),
        }[section]
        target[key] = value(target[key]) if callable(value) else value
        return bytearray(json.dumps(doc), "utf-8")

    cols = int(json.loads(raw)["learner"]["learner_model_param"]["num_feature"])
    bad_cats = dict(
        feature_segments=[0] + [1] * cols,
        sorted_idx=[0],
        enc=[dict(type=9, values=[256])] + [dict(offsets=[], utf8_bytes=[])] * (cols - 1),
    )
    yield (
        "nested base",
        edit("base_score", lambda score: json.dumps([[v] for v in json.loads(score)]), "meta"),
    )
    yield "dictionary overflow", edit("cats", bad_cats, "model")
    yield "target count", edit("num_target", "9", "meta")
    yield "feature count", edit("feature_names", ["x"], "learner")
    yield "class count", edit("num_class", "3", "meta")
    if linear:
        yield "nested coefficients", edit("weights", lambda w: [w], "model")
        yield "negative rounds", edit("boosted_rounds", -4, "model")
    else:
        yield "fractional index", edit("right_children", lambda ids: [1.5, *ids[1:]], "tree")
        yield "excess components", edit("base_weights", lambda w: w * 2, "tree")
        yield "tree count", edit("num_trees", "12", "spec")
        yield "invalid groups", edit("tree_info", lambda groups: [1, *groups[1:]], "model")
        yield "dropout width", edit("weight_drop", [1.0, 1.0], "model")


def worker(path, mode):
    import xgboost as xgb

    blood = xgb.build_info().get("engine") == "Blood"
    assert blood == (mode == "blood")
    assert xgb.__version__ == "3.5.0"

    class Switch(xgb.callback.TrainingCallback):
        def after_iteration(self, model, epoch, evals_log):
            strategy = "one_output_per_tree" if epoch % 2 else "multi_output_tree"
            model.set_param({"multi_strategy": strategy})
            return False

    results, rejected = {}, {}
    for name, params, rounds, x, y, weight in workloads():
        matrix = xgb.DMatrix(x, label=y, weight=weight, nthread=1)
        linear = params.get("booster") == "gblinear"
        reference = path / (name + ".npz")
        if mode != "reload":
            callbacks = [Switch()] if name == "vector-mixed" else []
            model = xgb.train(dict(nthread=1, **params), matrix, rounds, callbacks=callbacks)
            for fmt in ("json", "ubj"):
                model.save_model(path / f"{name}-{mode}.{fmt}")
            if mode == "upstream":
                np.savez(reference, **outputs(model, matrix, linear))
                continue
        errors = {}
        with np.load(reference) as expected:
            for source in ("upstream", "blood") if blood else ("blood",):
                for fmt in ("json", "ubj"):
                    booster = xgb.Booster(model_file=path / f"{name}-{source}.{fmt}")
                    if not linear:
                        assert len(booster.get_dump(with_stats=True)) == expected["leaf"].shape[1]
                    for key, data in outputs(booster, matrix, linear).items():
                        if key == "leaf":
                            np.testing.assert_array_equal(data, expected[key])
                        else:
                            np.testing.assert_allclose(data, expected[key], rtol=1e-5, atol=1e-5)
                        errors[key] = max(errors.get(key, 0.0), float(np.max(np.abs(data - expected[key]))))
        results[name] = errors
        if blood and name in ("linear-squarederror", "vector-squared"):
            before = model.predict(matrix)
            rejected[name] = []
            for reason, payload in malformed_models(model.save_raw(raw_format="json"), linear):
                try:
                    model.load_model(payload)
                except xgb.core.XGBoostError:
                    np.testing.assert_array_equal(model.predict(matrix), before)
                    rejected[name].append(reason)
                else:
                    raise AssertionError(f"Accepted malformed {name} model with {reason}")
    if blood:
        (path / "rejected.json").write_text(json.dumps(rejected))
    (path / f"{mode}.json").write_text(json.dumps(results))


def run():
    import upstream

    upstream.prepare()
    with TemporaryDirectory() as tmp:
        for mode in ("upstream", "blood", "reload"):
            env = os.environ.copy()
            if mode != "blood":
                env.pop("PYTHONPATH", None)
            subprocess.run([sys.executable, __file__, tmp, mode], env=env, check=True)
        summary = {
            "reference": "XGBoost 3.5.0 CPU, 1 thread",
            "formats": ["json", "ubj"],
            "rejected_without_changing_predictions": json.loads((Path(tmp) / "rejected.json").read_text()),
            "workloads": {
                "linear": "500 x 12, 16 rounds, 12% missing, weighted",
                "vector": "143 x 8, 6 rounds, 13% missing, weighted",
            },
            "absolute_max_error": {
                key: json.loads((Path(tmp) / f"{mode}.json").read_text())
                for key, mode in (("blood_loads_both", "blood"), ("upstream_loads_blood", "reload"))
            },
        }
    target = upstream.ROOT / "evidence/boosters.json"
    target.parent.mkdir(exist_ok=True)
    target.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(f"Verified 13 weighted models in both directions and both formats. See {target}.")


if __name__ == "__main__":
    if len(sys.argv) == 1:
        run()
    else:
        worker(Path(sys.argv[1]), sys.argv[2])
