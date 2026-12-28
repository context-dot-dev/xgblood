"""Compare a two-process fit on separate shards against a single upstream fit."""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import xgboost as xgb

import upstream


def data():
    rng = np.random.default_rng(520)
    x = rng.normal(size=(1000, 6)).astype("f")
    y = x[:, 0] + x[:, 1] ** 2
    x[::10, 0] = np.nan
    return x, y, rng.normal(size=(80, 6)).astype("f")


def run():
    with xgb.collective.CommunicatorContext(**json.loads(os.environ["XGBLOOD_WORKER"])):
        idx = xgb.collective.get_rank()
        assert xgb.build_info()["engine"] == "Blood"
        x, y, z = data()
        rows = slice(None, 413) if idx == 0 else slice(413, None)
        d = xgb.DMatrix(x[rows], label=y[rows])
        model = xgb.train(dict(max_depth=4), d, 8)
        print(json.dumps(dict(rank=idx, values=model.inplace_predict(z).tolist())))


def main():
    x, y, z = data()
    model = xgb.train(dict(max_depth=4, nthread=1), xgb.DMatrix(x, label=y, nthread=1), 8)
    expected = model.inplace_predict(z)
    upstream.prepare()
    result = subprocess.check_output([sys.executable, __file__, "launch"], text=True, timeout=60)
    workers = json.loads(result)
    assert sorted(w["rank"] for w in workers) == [0, 1]
    for w in workers:
        np.testing.assert_allclose(w["values"], expected, rtol=1e-5, atol=1e-5)
    Path("evidence/workers.json").write_text(
        json.dumps(dict(workers=workers, reference=expected.tolist()), indent=2) + "\n"
    )


if __name__ == "__main__":
    if len(sys.argv) == 1:
        main()
    elif sys.argv[1] == "launch":
        tracker = xgb.RabitTracker(n_workers=2, host_ip="127.0.0.1")
        tracker.start()
        os.environ["XGBLOOD_WORKER"] = json.dumps(tracker.worker_args())
        workers = [
            subprocess.Popen([sys.executable, __file__, "fit"], stdout=subprocess.PIPE, text=True)
            for _ in range(2)
        ]
        print(json.dumps([json.loads(child.communicate(timeout=45)[0]) for child in workers]))
        tracker.wait_for()
    else:
        run()
