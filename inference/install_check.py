# /// script
# dependencies = [
#   "numpy==2.5.5",
#   "xgboost-cpu==3.5.0; sys_platform == 'linux'",
#   "xgboost==3.5.0; sys_platform == 'darwin'",
# ]
# ///
"""Run with uv against one built wheel, outside the checkout and without XGBoost."""

import hashlib
import importlib.util
import json
import platform
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


def score():
    assert importlib.util.find_spec("xgboost") is None
    assert importlib.util.find_spec("ubjson") is None
    from xgblood import inference

    package = Path(inference.__file__).resolve()
    assert package.is_relative_to(Path(sys.prefix).resolve())
    results = {}
    with np.load("heldout.npz") as data:
        for suffix in ("json", "ubj"):
            model = inference.load_model(f"model.{suffix}", threads=2)
            assert model.packed_bytes > 0
            for n in (1, len(data["rows"])):
                for output in ("prediction", "margin"):
                    expected = data[output][:n]
                    actual = model.predict(data["rows"][:n], output_margin=output == "margin")
                    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)
                    results[f"{suffix}/{n}/{output}"] = float(np.max(np.abs(actual - expected)))
    print(json.dumps({"numpy": np.__version__, "max_abs_error": results}))


def verify(wheel):
    import xgboost as xgb

    if sys.platform == "darwin":
        # A universal Python can otherwise tag an arm64 Blood build as universal2.
        assert wheel.name.endswith(f"_{platform.machine()}.whl"), wheel.name
    rng = np.random.default_rng(481)
    train = rng.standard_normal((4096, 7), dtype=np.float32)
    rows = rng.standard_normal((2049, 7), dtype=np.float32)
    rows[::9, 0] = np.nan
    data = xgb.DMatrix(train, label=train[:, 0] + train[:, 1] > 0, nthread=1)
    booster = xgb.train({"objective": "binary:logistic", "nthread": 1}, data, 24)
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        for suffix in ("json", "ubj"):
            booster.save_model(root / f"model.{suffix}")
        np.savez(
            root / "heldout.npz",
            rows=rows,
            prediction=booster.inplace_predict(rows),
            margin=booster.inplace_predict(rows, predict_type="margin"),
        )
        python = root / "env/bin/python"
        subprocess.run(["uv", "venv", "env", "--python", sys.executable], cwd=root, check=True)
        subprocess.run(["uv", "pip", "install", "--only-binary", ":all:", "--python", python, wheel], cwd=root, check=True)
        result = subprocess.check_output(
            [python, "-I", Path(__file__).resolve(), "--score"], cwd=root
        )
        report = {
            "wheel": wheel.name,
            "wheel_sha256": hashlib.sha256(wheel.read_bytes()).hexdigest(),
            "model_sha256": hashlib.sha256((root / "model.ubj").read_bytes()).hexdigest(),
            "input_sha256": hashlib.sha256(rows.tobytes()).hexdigest(),
            "python": platform.python_version(),
            "platform": platform.platform(),
            "xgboost_reference": xgb.__version__,
            **json.loads(result),
        }
        wheel.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: uv run --python 3.12 inference/install_check.py dist/*.whl")
    if sys.argv[1] == "--score":
        score()
    else:
        verify(Path(sys.argv[1]).resolve(strict=True))
