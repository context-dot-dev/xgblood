"""Compare full dropout histories with the official implementation and reload the result."""

import json
from pathlib import Path

import numpy as np
import xgboost as xgb

from benchmark import equal
from xgblood import train
from xgblood.bridge import Record
from xgblood.bridge_io import _document
from xgblood.dropout import dart_step


def main():
    rng = np.random.default_rng(304)
    x = rng.normal(size=(500, 6)).astype("f")
    y = (x[:, 1] + x[:, 2] ** 2 > 1).astype("f")
    z = rng.normal(size=(120, 6)).astype("f")
    d = xgb.DMatrix(x, label=y, nthread=1)
    results = {}
    for sample in ("uniform", "weighted"):
        for norm in ("tree", "forest"):
            params = dict(objective="binary:logistic", learning_rate=0.2, max_depth=3)
            config = dict(
                params, rate_drop=0.3, skip_drop=0.1, one_drop=1, sample_type=sample, normalize_type=norm
            )
            ref = xgb.train(dict(config, nthread=1), d, 18)
            r = Record(params=config, n_features=x.shape[1])
            for i in range(18):
                r.model = dart_step(r, lambda old: train(x, y, xgb_model=old, num_boost_round=1, **params))
            expected = json.loads(ref.save_raw(raw_format="json"))["learner"]["gradient_booster"]["model"][
                "weight_drop"
            ]
            error = equal(np.array(expected), np.array(r.dart_weights))
            preds = ref.inplace_predict(z)
            diff = equal(preds, r.model.predict(z))
            file = Path("build/dropout.json")
            file.write_text(json.dumps(_document(r)))
            back = xgb.Booster(params={"nthread": 1}, model_file=file)
            equal(preds, back.inplace_predict(z))
            results[sample + "_" + norm] = dict(max_weight_error=error, max_error=diff)
    Path("evidence/dart.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
