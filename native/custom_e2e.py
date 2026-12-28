"""Train from custom gradients using the installed wheel and the staged native package."""

import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def run(engine, scratch):
    import xgboost as xgb

    assert bool(xgb.build_info().get("BLOOD")) == (engine == "blood")
    rng = np.random.default_rng(6573)
    x = rng.normal(size=(2157, 4)).astype("f")
    output = {}
    for cardinality in (0, 3, 45):
        if cardinality:
            x[:, 0] = rng.integers(0, cardinality, len(x))
            x[::19, 0] = np.nan
        for width in (1, 3):
            y = np.stack(
                [
                    (np.nan_to_num(x[:, 0]) % (k + 2) == 0) * 3 + x[:, k + 1]
                    for k in range(width)
                ],
                axis=1,
            ).astype("f")

            def dmat(rows, y=y, cardinality=cardinality):
                return xgb.DMatrix(
                    x[rows],
                    y[rows],
                    feature_types=["c" if cardinality else "q"] + ["q"] * 3,
                    nthread=1,
                    enable_categorical=True,
                )

            train, test = dmat(slice(1800)), dmat(slice(1800, None))

            def obj(pred, data):
                target = data.get_label().reshape(pred.shape)
                return pred - target, np.ones_like(pred)

            params = {
                "nthread": 1,
                "max_depth": 4,
                "tree_method": "hist",
                "base_score": 0.5,
                "num_target": width,
                "max_cat_to_onehot": 4,
            }
            model = xgb.train(params, train, num_boost_round=7, obj=obj)
            key = f"categories{cardinality}_outputs{width}"
            path = scratch / (key + ".ubj")
            if engine == "upstream":
                model.save_model(path)
            else:
                assert path.is_file()
            loaded = xgb.Booster(params={"nthread": 1}, model_file=path)
            for kind, kw in [
                ("leaf", {"pred_leaf": True}),
                ("margin", {"output_margin": True}),
            ]:
                reference = scratch / f"{key}_{kind}.npy"
                if engine == "upstream":
                    np.save(reference, model.predict(test, **kw))
                expected = np.load(reference, allow_pickle=False)
                for source, candidate in [("fit", model), ("import", loaded)]:
                    values = candidate.predict(test, **kw)
                    assert values.shape == expected.shape and np.isfinite(values).all()
                    if kind == "leaf":
                        np.testing.assert_array_equal(values, expected)
                    else:
                        np.testing.assert_allclose(
                            values, expected, rtol=1e-5, atol=1e-5
                        )
                    output[f"{key}_{kind}_{source}"] = float(
                        np.max(abs(values - expected))
                    )
    library = Path(xgb.core._LIB._name)
    return {
        "library_sha256": hashlib.sha256(library.read_bytes()).hexdigest(),
        "max_errors": output,
        "version": xgb.__version__,
    }


if __name__ == "__main__":
    if len(sys.argv) > 1:
        print(json.dumps(run(sys.argv[1], Path(sys.argv[2]))))
    else:
        sys.path.insert(0, str(ROOT))
        import native_python

        native_python.prepare()
        report = {}
        with tempfile.TemporaryDirectory(dir=ROOT / "build") as folder:
            for engine in ["upstream", "blood"]:
                env = os.environ.copy()
                if engine == "upstream":
                    env.pop("PYTHONPATH", None)
                report[engine] = json.loads(
                    subprocess.check_output(
                        [sys.executable, __file__, engine, folder], env=env, text=True
                    )
                )
        assert report["blood"]["version"] == report["upstream"]["version"]
        dest = ROOT / "evidence" / f"native-custom-{sys.platform}.json"
        dest.write_text(json.dumps(report, indent=2) + "\n")
        print(dest)
