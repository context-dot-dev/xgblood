"""Compare query weighting, censoring and distributional objectives with upstream."""

import json
from pathlib import Path

import numpy as np
import xgboost as xgb

from benchmark import compare_trees, equal
from xgblood import load_model, train


def main():
    result = {}
    rng = np.random.default_rng(8042)
    x = rng.normal(size=(500, 6)).astype("f")
    z = rng.normal(size=(95, 6)).astype("f")
    for obj in ("rank:pairwise", "rank:ndcg", "rank:map", "survival:cox", "survival:aft", "reg:normal"):
        for weighted in [False, True]:
            y = rng.uniform(0.1, 3, len(x)).astype("f")
            params = dict(objective=obj, max_depth=3)
            kw = {}
            weights = rng.uniform(0.3, 1.5, len(x)).astype("f") if weighted else None
            if obj.startswith("rank"):
                y = rng.integers(0, 2 if obj == "rank:map" else 5, len(x)).astype("f")
                kw["group"] = np.repeat(25, 20)
                if weighted:
                    weights = weights[:20]
            if obj == "survival:cox":
                y[::3] *= -1
            if obj == "survival:aft":
                kw["label_lower_bound"] = y.copy()
                kw["label_upper_bound"] = y.copy()
                kw["label_upper_bound"][::3] = np.inf
                kw["label_lower_bound"][1::3] = 0
                y = None
            d = xgb.DMatrix(x, label=y, weight=weights, nthread=1, **kw)
            ref = xgb.train(dict(params, nthread=1), d, 7)
            key = obj + ("_weighted" if weighted else "_uniform")
            print(key, flush=True)
            model = train(x, y, weight=weights, num_boost_round=7, **kw, **params)
            ref.save_model("build/special.json")
            detail = compare_trees(load_model("build/special.json"), model)
            detail["error"] = equal(ref.inplace_predict(z), model.predict(z))
            model.save_model("build/special-out.json")
            back = xgb.Booster(params={"nthread": 1}, model_file="build/special-out.json")
            equal(ref.inplace_predict(z), back.inplace_predict(z))
            result[key] = detail
    Path("evidence/special.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
