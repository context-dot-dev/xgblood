"""Exercise continuing a saved model and early stopping on unseen rows."""

import json
from pathlib import Path

import numpy as np
import xgboost as xgb

import xgblood as blood
from benchmark import compare_trees, equal


def main():
    rng = np.random.default_rng(975)
    x = rng.normal(size=(2048, 10)).astype("f")
    x[rng.random(x.shape) < 0.08] = np.nan
    y = np.nan_to_num(x[:, 0]) + rng.normal(size=len(x)).astype("f")
    result = {}
    for obj, metrics in [
        ("reg:squarederror", ["rmse", "mae"]),
        ("binary:logistic", ["logloss", "error"]),
        ("multi:softprob", ["mlogloss", "merror"]),
    ]:
        opts = dict(objective=obj, max_depth=4, learning_rate=0.25, base_score=0.5)
        target = y
        if obj == "binary:logistic":
            target = (y > 0).astype("f")
        elif obj == "multi:softprob":
            opts["num_class"] = 3
            target = np.digitize(y, [-0.5, 0.5]).astype("f")
        a, b, c, d = x[:1600], target[:1600], x[1600:], target[1600:]
        train, test = xgb.DMatrix(a, b, nthread=1), xgb.DMatrix(c, d, nthread=1)
        early = blood.train(a, b, num_boost_round=9, **opts)
        path = Path("build/early.json")
        early.save_model(path)
        for metric in metrics:
            params = dict(opts, nthread=1, tree_method="hist", eval_metric=metric)
            for source in (None, path if metric == metrics[0] else early):
                history = {}
                ref = xgb.train(
                    params,
                    train,
                    75,
                    xgb_model=None if source is None else path,
                    evals=[(test, "test")],
                    early_stopping_rounds=5,
                    evals_result=history,
                    verbose_eval=False,
                )
                got = blood.train(
                    a,
                    b,
                    **opts,
                    num_boost_round=75,
                    eval_set=(c, d),
                    xgb_model=source,
                    eval_metric=metric,
                    early_stopping_rounds=5,
                )
                assert got.best_iteration == ref.best_iteration, (
                    metric,
                    got.best_iteration,
                    ref.best_iteration,
                )
                err = equal(np.array(history["test"][metric]), got.history)
                equal(ref.predict(test), got.predict(c))
                np.testing.assert_array_equal(
                    ref.predict(test, pred_leaf=True), got.predict(c, pred_leaf=True)
                )
                key = metric if source is None else f"{metric}_resumed"
                result[key] = dict(rounds=len(got.history), best=got.best_iteration, max_error=err)
        full = blood.train(a, b, num_boost_round=23, **opts)
        resumed = blood.train(a, b, num_boost_round=14, xgb_model=blood.load_model(path), **opts)
        result[obj] = compare_trees(full, resumed)
        equal(full.predict(c), resumed.predict(c))
    Path("evidence/training.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    main()
