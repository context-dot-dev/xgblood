"""Compare saved and live models with the upstream early-stopping boundaries."""

import json
import tempfile
from pathlib import Path

import numpy as np
import xgboost as xgb
from scipy.sparse import csr_matrix

from xgblood import load_model, prepare


def main():
    rng = np.random.default_rng(27183)
    x = rng.normal(size=(1856, 7)).astype("f")
    x[::9, 0] = np.nan
    x[::7, 1] = -999
    y = (x[:, 2] > x[:, 3]).astype("i")
    rows = x[1024:]
    report = {}
    with tempfile.TemporaryDirectory() as tmp:
        for classes in (2, 3):
            labels = y if classes == 2 else y + (x[:, 4] < 0)
            model = xgb.XGBClassifier(
                n_estimators=32,
                early_stopping_rounds=3,
                num_parallel_tree=2,
                subsample=0.75,
                n_jobs=1,
                missing=-999,
                random_state=17,
            ).fit(
                x[:832],
                labels[:832],
                eval_set=[(x[832:1024], (labels[832:1024] + 1) % classes)],
            )
            booster = model.get_booster()
            end = booster.best_iteration + 1
            assert 0 < end < booster.num_boosted_rounds()
            path = Path(tmp) / "model.json"
            binary = path.with_suffix(".ubj")
            model.save_model(path)
            model.save_model(binary)
            np.testing.assert_allclose(
                prepare(model).predict(rows),
                model.predict_proba(rows)[:, 1]
                if classes == 2
                else model.predict_proba(rows),
                rtol=1e-6,
                atol=1e-6,
            )
            for best in (True, False):
                plans = [
                    prepare(booster, early_stopping=best),
                    load_model(path, early_stopping=best),
                    load_model(binary, early_stopping=best),
                ]
                worst = 0
                for data in (rows, csr_matrix(rows)):
                    for raw in (False, True):
                        ref = booster.inplace_predict(
                            data,
                            predict_type="margin" if raw else "value",
                            missing=-999,
                            iteration_range=(0, end if best else 0),
                        )
                        for plan in plans:
                            actual = plan.predict(data, missing=-999, output_margin=raw)
                            np.testing.assert_allclose(
                                actual, ref, atol=1e-6, rtol=1e-6, equal_nan=False
                            )
                            worst = max(worst, float(np.max(np.abs(actual - ref))))
                report[f"{classes} classes, best={best}"] = {
                    "rounds": end if best else booster.num_boosted_rounds(),
                    "max_abs_error": worst,
                }
            doc = json.loads(path.read_bytes())
            for bad in ("-1", "1.5", "99", True, None):
                doc["learner"]["attributes"]["best_iteration"] = bad
                path.write_text(json.dumps(doc))
                try:
                    load_model(path)
                except ValueError as exc:
                    assert "best_iteration" in str(exc)
                else:
                    raise AssertionError(f"Accepted invalid best_iteration {bad!r}")
    target = Path("build/early-stopping.json")
    target.parent.mkdir(exist_ok=True)
    target.write_text(json.dumps(report, indent=2) + "\n")
    print("Early stopping verified", target)


if __name__ == "__main__":
    main()
