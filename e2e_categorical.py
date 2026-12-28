"""Compare native categorical training and JSON interchange against XGBoost."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import xgboost as xgb

import xgblood


def verify(root):
    results = []
    for count, onehot, cap in [
        (2, 4, 64),
        (3, 4, 64),
        (4, 4, 64),
        (7, 32, 64),
        (17, 1, 5),
        (33, 4, 64),
        (100, 1, 64),
        (101, 120, 64),
    ]:
        rng = np.random.default_rng(11 + count)
        x = rng.normal(size=(1000, 4)).astype(np.float32)
        x[:, 0] = rng.integers(count, size=len(x))
        x[:, 2] = rng.choice([0, 1, 4, 7], size=len(x))
        y = np.sin(x[:, 0]) + 2 * (x[:, 2] == 4) + x[:, 1] * 0.3
        x[rng.random(x.shape) < 0.12] = np.nan
        w = rng.uniform(0.1, 3, len(x)).astype(np.float32)
        types = ["c", "q", "c", "q"]
        p = dict(max_cat_to_onehot=onehot, max_cat_threshold=cap, max_depth=4, max_bin=16)
        ref = xgb.train(
            dict(tree_method="hist", nthread=1, **p),
            xgb.DMatrix(x, y, weight=w, feature_types=types),
            num_boost_round=6,
        )
        model = xgblood.train(x, y, weight=w, feature_types=types, num_boost_round=3, **p)
        model = xgblood.train(x, y, weight=w, feature_types=types, num_boost_round=3, xgb_model=model, **p)
        test = x[:76].copy()
        test[:5, 0] = count + 10
        d = xgb.DMatrix(test, feature_types=types)
        ref.save_model(root / "reference.json")
        model.save_model(root / "candidate.json")
        restored = xgb.Booster(model_file=root / "candidate.json")
        imported = xgblood.load_model(root / "reference.json")
        for flags in ({}, {"pred_leaf": True}, {"pred_contribs": True}):
            expected = ref.predict(d, **flags)
            for actual in (
                model.predict(test, **flags),
                imported.predict(test, **flags),
                restored.predict(d, **flags),
            ):
                np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=3e-6)
        results.append(dict(categories=count, onehot=onehot, cap=cap, nodes=len(model.nodes)))
    return results


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        report = verify(Path(tmp))
    Path("evidence").mkdir(exist_ok=True)
    Path("evidence/categorical.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Verified {len(report)} categorical models")
