"""Compare updated trees from the same upstream model in two independent runtimes."""

import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


def outputs(model, data, path):
    model.save_model(path)
    trees = json.loads(path.read_text())["learner"]["gradient_booster"]["model"]["trees"]
    stats = {
        key: np.concatenate([tree[key] for tree in trees])
        for key in (
            "base_weights",
            "loss_changes",
            "sum_hessian",
            "parents",
            "left_children",
            "right_children",
        )
    }
    return dict(
        prediction=model.predict(data),
        leaves=model.predict(data, pred_leaf=True),
        shap=model.predict(data, pred_contribs=True),
        **stats,
    )


def worker(folder, mode):
    import xgboost as xgb

    assert (xgb.build_info().get("engine") == "Blood") == (mode == "blood")
    assert xgb.__version__ == "3.5.0"
    results = {}
    for kind in ("reg:squarederror", "binary:logistic", "multi:softprob"):
        rng = np.random.default_rng(1717)
        x = rng.normal(size=(409, 6)).astype(np.float32)
        x[:, 1] = rng.integers(0, 12, size=len(x))
        y = x[:, 0] + np.sin(x[:, 1]) + x[:, 2] * x[:, 3]
        if kind.startswith("binary"):
            y = (y > 0).astype("f")
        if kind.startswith("multi"):
            y = np.digitize(y, [-0.7, 0.7])
        x[rng.random(x.shape) < 0.1] = np.nan
        options = dict(
            weight=rng.uniform(0.2, 2, size=len(x)).astype("f"),
            feature_types=["q", "c", "q", "q", "q", "q"],
            nthread=1,
        )
        data = xgb.DMatrix(x, y, **options)
        changed = xgb.DMatrix(x, np.roll(y, 2), **options)
        prefix = kind.split(":")[1]
        initial = folder / f"{prefix}.json"
        if mode == "upstream":
            params = dict(objective=kind, tree_method="hist", max_depth=4, nthread=1)
            if kind.startswith("multi"):
                params["num_class"] = 3
            xgb.train(params, data, num_boost_round=6).save_model(initial)
        source = xgb.Booster(model_file=initial)
        for variant, params in [
            ("prune", dict(updater="prune", gamma=3)),
            ("depth", dict(updater="prune", max_depth=2)),
            ("refresh", dict(updater="refresh")),
            ("stats", dict(updater="refresh", refresh_leaf=0)),
            (
                "both",
                dict(updater="refresh,prune", gamma=1, learning_rate=0.18, reg_lambda=2, reg_alpha=0.09),
            ),
        ]:
            name = f"{prefix}-{variant}"
            candidate = folder / f"{name}-blood.json"
            if mode == "reload":
                model = xgb.Booster(model_file=candidate)
            else:
                model = xgb.train(
                    dict(params, process_type="update", nthread=1),
                    changed,
                    num_boost_round=4,
                    xgb_model=source,
                )
            assert model.num_boosted_rounds() == 4 and source.num_boosted_rounds() == 6
            values = outputs(model, data, folder / f"{name}-{mode}.json")
            if mode == "upstream":
                np.savez(folder / f"{name}.npz", **values)
                continue
            with np.load(folder / f"{name}.npz") as expected:
                errors = {}
                for key, actual in values.items():
                    if key in ("leaves", "parents", "left_children", "right_children"):
                        np.testing.assert_array_equal(actual, expected[key])
                    else:
                        np.testing.assert_allclose(actual, expected[key], atol=3e-5, rtol=1e-5)
                    errors[key] = float(np.max(np.abs(actual - expected[key])))
                results[name] = errors
            if mode == "blood":
                np.testing.assert_array_equal(
                    xgb.Booster(model_file=candidate).predict(data), values["prediction"]
                )
    (folder / f"{mode}.json").write_text(json.dumps(results))


def run():
    import upstream

    upstream.prepare()
    with TemporaryDirectory() as tmp:
        for mode in ("upstream", "blood", "reload"):
            env = os.environ.copy()
            if mode != "blood":
                env.pop("PYTHONPATH", None)
            subprocess.run([sys.executable, __file__, tmp, mode], env=env, check=True)
        report = {k: json.loads((Path(tmp) / f"{k}.json").read_text()) for k in ("blood", "reload")}
    target = upstream.ROOT / "evidence/update.json"
    target.parent.mkdir(exist_ok=True)
    target.write_text(json.dumps({"absolute_max_error": report}, indent=2, sort_keys=True) + "\n")
    print(f"Verified {len(report['blood'])} updates including upstream reload. See {target}.")


if __name__ == "__main__":
    if len(sys.argv) == 1:
        run()
    else:
        worker(Path(sys.argv[1]), sys.argv[2])
