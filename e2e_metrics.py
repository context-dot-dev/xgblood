"""Compare public evaluation and prediction behavior across independent CPU runtimes."""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np


def exercise():
    import xgboost as xgb

    rng = np.random.default_rng(1904)
    x = rng.integers(-8, 10, size=(512, 7)).astype("f4")
    y = np.digitize(x[:, 0] + x[:, 2], [-3, 4])
    x[rng.random(x.shape) < 0.1] = np.nan
    rows = xgb.DMatrix(x, label=y, nthread=1)
    params = dict(
        nthread=1,
        seed=107,
        learning_rate=0.3,
        max_depth=4,
        num_class=3,
        objective="multi:softprob",
        base_score=0.5,
        num_parallel_tree=3,
        subsample=0.7,
        colsample_bytree=0.8,
        colsample_bynode=0.65,
        seed_per_iteration=True,
    )

    def custom(predictions, data):
        labels = np.eye(3, dtype=np.float32)[data.get_label().astype(int)]
        return predictions - labels, np.ones_like(predictions)

    result = {}
    forest = xgb.train(params, rows, 4, obj=custom)
    result["custom_forest"] = forest.predict(rows, output_margin=True)
    result["custom_leaves"] = forest.predict(rows, pred_leaf=True)
    for name, options in [
        ("default", {}),
        ("explicit", dict(eval_metric="merror")),
        ("disabled", dict(disable_default_eval_metric=1)),
    ]:
        model = xgb.train({**params, **options}, rows, 2)
        model.set_param("eval_metric", "auc")
        result[name] = model.eval(rows)

    values = np.nan_to_num(x)
    targets = np.column_stack(
        (values[:, 1] - values[:, 2], values[:, 1] + values[:, 3], np.sin(values[:, 0]) - values[:, 2])
    )
    for name, categories, options in [
        ("monotone", 0, dict(monotone_constraints="(0,1,-1)")),
        ("onehot", 32, dict(max_cat_to_onehot=128)),
        ("partition", 64, dict(max_cat_to_onehot=1)),
    ]:
        features = x.copy()
        types = ["q"] * x.shape[1]
        if categories:
            features[:, 0] = rng.integers(categories, size=len(x))
            features[::11, 0] = np.nan
            types[0] = "c"
        data = xgb.DMatrix(features, label=targets, feature_types=types, nthread=1)
        vector = xgb.train(
            dict(nthread=1, multi_strategy="multi_output_tree", max_depth=4, **options), data, 5
        )
        result[name] = vector.predict(data)
    return xgb.build_info().get("engine", "XGBoost"), result


def run():
    import upstream

    upstream.prepare()
    with tempfile.TemporaryDirectory() as tmp:
        data = {}
        for engine in ("XGBoost", "Blood"):
            env = os.environ.copy()
            if engine == "XGBoost":
                env.pop("PYTHONPATH", None)
            path = Path(tmp) / f"{engine}.npz"
            subprocess.run([sys.executable, __file__, str(path)], env=env, check=True)
            with np.load(path) as archive:
                assert archive["engine"] == engine
                data[engine] = {name: archive[name] for name in archive.files if name != "engine"}
        report = {}
        for name, expected in data["XGBoost"].items():
            actual = data["Blood"][name]
            if expected.dtype.kind == "U":
                expected = xgb_metrics(str(expected))
                actual = xgb_metrics(str(actual))
                assert list(expected) == list(actual)
                report[name] = actual
                np.testing.assert_allclose(
                    list(expected.values()), list(actual.values()), atol=1e-5, rtol=1e-5
                )
            else:
                np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-5, err_msg=name)
                report[name] = {
                    "shape": actual.shape,
                    "max_error": float(np.max(np.abs(actual - expected))),
                }
    Path("evidence").mkdir(exist_ok=True)
    Path("evidence/metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"{len(report)} matched evaluation and prediction cases")


def xgb_metrics(message):
    return {name: float(score) for name, score in (item.rsplit(":", 1) for item in message.split()[1:])}


if __name__ == "__main__":
    if len(sys.argv) == 1:
        run()
    else:
        runtime, outputs = exercise()
        np.savez(sys.argv[1], engine=runtime, **outputs)
