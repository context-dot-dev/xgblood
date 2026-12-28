import hashlib
import sys
import json
from pathlib import Path
from time import perf_counter_ns

import xgboost as xgb

from fixtures import datasets

BASELINE = Path("evidence/before-linux.json" if sys.platform == "linux" else "evidence/before.json")


def fit(x, y, w, rounds, params, nthread=1):
    data = xgb.DMatrix(x, label=y, weight=w, nthread=nthread)
    return xgb.train(dict(params, nthread=nthread, tree_method="hist"), data, rounds)


def digest(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        if a is not None:
            h.update(a.tobytes())
    return h.hexdigest()


if __name__ == "__main__":
    path = Path("build/reference")
    path.mkdir(exist_ok=True, parents=True)
    results = {}
    for name, x, y, w, z, t, rounds, params in datasets():
        start = perf_counter_ns()
        m = fit(x, y, w, rounds, params)
        trained = perf_counter_ns()
        predictions = m.inplace_predict(z)
        end = perf_counter_ns()
        m.save_model(path / (name + ".json"))
        results[name] = dict(
            input_sha256=digest(x, y, w, z, t),
            output_sha256=digest(predictions),
            fit_ns=trained - start,
            first_predict_ns=end - trained,
        )
        print(name, results[name]["fit_ns"] / 1e6, flush=True)
    BASELINE.write_text(
        json.dumps(dict(xgboost=xgb.__version__, cases=results), indent=2) + "\n"
    )
