"""Verify multi-output, sparse zero vs missing, per-row base margins and custom gradients."""

import json
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import xgboost as xgb

import xgblood as blood
from benchmark import compare_trees, equal


def main():
    rng = np.random.default_rng(5123)
    x = rng.normal(size=(1024, 6)).astype("f")
    x[:, 2] = 0
    y = x[:, 0] - x[:, 1] + 2 * x[:, 5]
    z = rng.normal(size=(300, 6)).astype("f")
    margin = rng.normal(size=len(y)).astype("f")
    base = rng.normal(size=len(z)).astype("f")
    a = sp.csr_matrix(x)
    a.data[::4] = 0
    b = sp.csc_matrix(z)
    b.data[::3] = 0
    results = {}
    for key, train, test, target in [
        ("multi", x, z, np.column_stack((y, 2 * y + 1, y * y))),
        ("sparse", a, b, y),
        ("margin", x, z, y),
        ("custom", x, z, y),
    ]:
        p = dict(max_depth=4, max_bin=128, learning_rate=0.15)
        options = {}
        oracle_options = {}
        if key == "custom":
            p["base_score"] = 0.5

            def objective(pred, labels):
                return (pred - labels) * 0.7, np.full_like(pred, 0.7)

            options["obj"] = objective
            oracle_options["obj"] = lambda pred, data: objective(pred, data.get_label())
        if key == "margin":
            p["base_score"] = 0.5
            options["base_margin"] = margin
        data = xgb.DMatrix(train, label=target, nthread=1, base_margin=options.get("base_margin"))
        m = xgb.train(dict(p, nthread=1, tree_method="hist"), data, 12, **oracle_options)
        h = blood.train(train, target, num_boost_round=12, **p, **options)
        m.save_model("build/input.json")
        info = compare_trees(blood.load_model("build/input.json"), h)
        test_opts = dict(base_margin=base) if key == "margin" else {}
        info["max_error"] = equal(
            m.predict(xgb.DMatrix(test, nthread=1, **test_opts)), h.predict(test, **test_opts)
        )
        h.save_model("build/output.json")
        back = xgb.Booster(model_file="build/output.json", params={"nthread": 1})
        equal(back.predict(xgb.DMatrix(test, nthread=1, **test_opts)), h.predict(test, **test_opts))
        results[key] = info
    Path("evidence/inputs.json").write_text(json.dumps(results, indent=2) + "\n")
    print(results)


if __name__ == "__main__":
    main()
