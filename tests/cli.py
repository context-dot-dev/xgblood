"""Run the CLI against user-style files, including a model with real early stopping."""

import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import xgboost as xgb
from scipy import sparse


def exercise(folder):
    rng = np.random.default_rng(3417)
    x = rng.standard_normal((4099, 6), dtype=np.float32)
    x[::13, 0] = np.nan
    x[::7, 1] = -999
    y = (x[:, 2] + x[:, 3] > 0).astype(np.float32)
    train = xgb.DMatrix(x[:2048], label=y[:2048], missing=-999, nthread=1)
    val = xgb.DMatrix(x[2048:], label=1 - y[2048:], missing=-999, nthread=1)
    booster = xgb.train(
        {"objective": "binary:logistic", "nthread": 1},
        train,
        20,
        evals=[(val, "val")],
        early_stopping_rounds=3,
        verbose_eval=False,
    )
    assert booster.best_iteration == 0 and booster.num_boosted_rounds() == 4
    assert not np.array_equal(booster.predict(val), booster[:1].predict(val))
    for fmt in ("json", "ubj"):
        booster.save_model(folder / f"model.{fmt}")
    rows = x[2048:]
    np.save(folder / "rows.npy", rows)
    np.save(folder / "tiny.npy", rows[:3].astype(np.float64))
    np.save(folder / "wrong.npy", rows[:, :-1])
    np.save(folder / "empty.npy", rows[:0])
    np.save(folder / "objects.npy", np.array([[None]], dtype=object))
    bad = rows.copy()
    bad[-1, -1] = np.inf
    np.save(folder / "bad.npy", bad)
    csr = sparse.csr_matrix(np.where(rows == -999, 0, rows))
    sparse.save_npz(folder / "sparse.npz", csr)
    log = []

    def run(command, model, data, *options, valid=True):
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "xgblood.cli",
                command,
                folder / model,
                "--data",
                folder / data,
                *options,
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert "Traceback" not in result.stderr, result.stderr
        assert (result.returncode == 0) == valid, (result.stdout, result.stderr)
        if valid:
            assert "predictions and raw margins" in result.stdout
            assert ("Speedup" in result.stdout) == (command == "bench")
        else:
            assert (
                result.returncode > 0
                and result.stderr
                and "Speedup" not in result.stdout
            )
        log.append(
            {
                "command": command,
                "data": data,
                "options": options,
                "status": result.returncode,
                "stdout": result.stdout,
                "stderr": result.stderr.replace(str(folder), "tmp"),
            }
        )
        return result.stdout

    text = run("bench", "model.json", "rows.npy", "--missing", "-999", "--threads", "2")
    assert "2,051 rows" in text and "1/4 rounds" in text and "1024" in text
    text = run("verify", "model.ubj", "rows.npy", "--all-trees", "--missing", "-999")
    assert "4/4 rounds" in text
    run("bench", "model.ubj", "sparse.npz")
    text = run("bench", "model.json", "tiny.npy")
    assert "3 rows" in text and "1024" not in text
    for case in ("wrong", "empty", "objects", "bad"):
        run("bench", "model.json", case + ".npy", valid=False)
    run("verify", "model.ubj", "rows.npy", "--threads", "0", valid=False)
    run("verify", "absent.json", "rows.npy", valid=False)
    return log


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        results = exercise(Path(tmp))
    report = Path("build/cli-checks.json")
    report.parent.mkdir(exist_ok=True)
    report.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Verified {len(results)} CLI cases. See {report}.")
