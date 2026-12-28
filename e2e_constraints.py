"""Oracle checks for split restrictions and missing sentinel conversion."""

import json
from pathlib import Path

import numpy as np
import xgboost as xgb

import xgblood as blood
from benchmark import compare_trees, equal


def main():
    rng = np.random.default_rng(1723)
    x = rng.standard_normal((1536, 6)).astype("f")
    y = (x[:, 0] - 2 * x[:, 1] + 3 * x[:, 2] * x[:, 3] + rng.normal(size=len(x))).astype("f")
    x[rng.random(x.shape) < 0.05] = -999
    initial = x.copy()
    w = rng.uniform(0.2, 1.5, len(x)).astype("f")
    z = rng.normal(size=(201, 6)).astype("f")
    z[::3, 4] = -999
    monotone = (1, -1, 0, 0, 1, 0)
    groups = [[0, 1, 2], [2, 3], [1, 4]]
    outcomes = {}
    for label, options in [
        ("monotone", dict(monotone_constraints=monotone)),
        ("interactions", dict(interaction_constraints=groups)),
        ("cap", dict(max_leaves=7)),
        ("all", dict(monotone_constraints=monotone, interaction_constraints=groups, max_leaves=13)),
    ]:
        p = dict(max_depth=5, learning_rate=0.2, max_bin=32, base_score=0.2, reg_alpha=0.1, **options)
        train = xgb.DMatrix(x, label=y, weight=w, missing=-999, nthread=1)
        ref = xgb.train(dict(p, nthread=1, tree_method="hist"), train, 12)
        ref.save_model("build/constraint.json")
        model = blood.train(x, y, num_boost_round=12, weight=w, missing=-999, **p)
        equal(x, initial, True)
        info = compare_trees(blood.load_model("build/constraint.json"), model)
        info["max_error"] = equal(ref.inplace_predict(z, missing=-999), model.predict(z, missing=-999))
        if "monotone_constraints" in p:
            for index, sign in enumerate(monotone):
                if sign:
                    grid = np.repeat(z[:16], 128, axis=0)
                    grid[:, index] = np.tile(np.linspace(-4, 4, 128), 16)
                    delta = np.diff(model.predict(grid, missing=-999).reshape(16, -1))
                    assert (delta * sign >= -1e-6).all()
        outcomes[label] = info
    Path("evidence/constraints.json").write_text(json.dumps(outcomes, indent=2) + "\n")
    print(outcomes)


if __name__ == "__main__":
    main()
