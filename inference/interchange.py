"""Exercise the live Booster and JSON paths with the existing interchange fixtures."""

import json
import tempfile
from pathlib import Path

import numpy as np
import xgboost as xgb

from benchmark import equal, probes
from e2e_interchange import fixtures, oracle
from xgblood.inference import load_model, prepare


def main():
    rng = np.random.default_rng(197)
    x = rng.normal(size=(384, 5)).astype("f4")
    x[rng.uniform(size=x.shape) < 0.12] = np.nan
    y = rng.uniform(0.01, 2, size=len(x)).astype("f4")
    results = {}
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "model.json"
        for name, obj, params in fixtures():
            booster = oracle(name, obj, params, x, y.copy(), rng)
            booster.save_model(path)
            ubj = path.with_suffix(".ubj")
            booster.save_model(ubj)
            if "rate_drop" in params:
                weights = json.loads(path.read_bytes())["learner"]["gradient_booster"][
                    "model"
                ]["weight_drop"]
                assert len(weights) and any(weight != 1 for weight in weights)
            live, saved, binary = (
                prepare(booster, threads=4),
                load_model(path),
                load_model(ubj),
            )
            rows = rng.normal(size=(2048, 5)).astype("f4")
            rows[rng.uniform(size=rows.shape) < 0.16] = np.nan
            rows = np.vstack([rows, probes(live._model.nodes, 5)])
            test = xgb.DMatrix(rows, nthread=1)
            errors = {}
            for raw in (False, True):
                expected = booster.predict(test, output_margin=raw)
                current = live.predict(rows, output_margin=raw)
                other = saved.predict(rows, output_margin=raw)
                np.testing.assert_array_equal(current, other)
                np.testing.assert_array_equal(
                    current, binary.predict(rows, output_margin=raw)
                )
                errors["margin" if raw else "prediction"] = equal(expected, current)
            results[name] = {"rows": len(rows), "max_abs_error": errors}
    target = Path(__file__).resolve().parents[1] / "evidence/inference-interchange.json"
    target.write_text(
        json.dumps({"xgboost": xgb.__version__, "cases": results}, indent=2) + "\n"
    )
    print(len(results), "models verified", target)


if __name__ == "__main__":
    main()
