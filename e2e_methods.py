"""Check actual training and exported split thresholds for CPU tree methods."""

import json
from pathlib import Path

import numpy as np
import xgboost as xgb

import xgblood
from benchmark import compare_trees, equal, probes
from fixtures import datasets


def main():
    results = {}
    for name, x, y, w, z, _, _, p in datasets():
        if name not in ("diabetes", "missing", "continuous", "weighted", "missing_only", "ties", "iris"):
            continue
        for method, extra in [
            ("exact", {}),
            ("approx", {}),
            ("hist", dict(grow_policy="lossguide", max_leaves=5)),
            ("approx", dict(grow_policy="lossguide", max_leaves=6)),
            (
                "hist",
                dict(grow_policy="lossguide", max_leaves=7, colsample_bylevel=0.7, colsample_bynode=0.8),
            ),
        ]:
            params = dict(p, tree_method=method, max_depth=5 if extra else 3, max_bin=64, **extra)
            dm = xgb.DMatrix(x, label=y, weight=w, nthread=1)
            ref = xgb.train(dict(params, nthread=1), dm, 6)
            model = xgblood.train(x, y, weight=w, num_boost_round=6, **params)
            frozen = xgblood.Booster(**xgblood.io.from_doc(json.loads(ref.save_raw(raw_format="json"))))
            key = name + "_" + method + ("_lossguide_" + str(extra["max_leaves"]) if extra else "")
            print(key, flush=True)
            detail = compare_trees(frozen, model)
            test = np.vstack([z, probes(frozen.nodes, x.shape[1])])
            detail["error"] = equal(ref.inplace_predict(test), model.predict(test))
            equal(
                ref.predict(xgb.DMatrix(test, nthread=1), pred_leaf=True),
                model.predict(test, pred_leaf=True),
                True,
            )
            results[key] = detail
    Path("evidence/methods.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
