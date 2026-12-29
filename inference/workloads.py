"""Build frozen, held-out CPU inference cases from versioned data packages."""

import argparse
import hashlib
import json
from importlib.metadata import distribution
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

# Package, relative path, original file hash, rounds and maximum depth.
CASES = {
    "visits": (
        "statsmodels",
        "statsmodels/datasets/randhie/randhie.csv",
        "9f6c87d05aef087a82cc4465310c8cd3f38327be6eafa43bd81fb98c4f3d088c",
        128,
        5,
    ),
    "diamonds": (
        "plotnine",
        "plotnine/data/diamonds.csv",
        "9574730b03aba241d899c4a97511c5061b19358fab89510774fb6c24168345c4",
        256,
        7,
    ),
    "flights": (
        "nycflights13",
        "nycflights13/data/flights.csv.zip",
        "b6b5560eeae070d89916f5d6b7019179c07d97cef3a61db0887ca9cf78a7ad5d",
        1024,
        6,
    ),
}
SEED = 47231


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(name, dest):
    if xgb.__version__ != "3.5.0" or xgb.build_info().get("BLOOD"):
        raise ValueError("Requires upstream XGBoost 3.5.0")
    package, source, checksum, rounds, depth = CASES[name]
    dist = distribution(package)
    path = Path(dist.locate_file(source))
    if digest(path) != checksum:
        raise ValueError(f"Dataset checksum mismatch for {source}")
    frame = pd.read_csv(path)
    rng = np.random.default_rng(SEED)
    if name == "flights":
        frame = frame.dropna(subset=["arr_delay"])
        y = frame.arr_delay > 15
        # Only quantities known at departure. Simulate missing delay telemetry.
        frame = frame[
            [
                "month",
                "day",
                "hour",
                "minute",
                "flight",
                "distance",
                "sched_arr_time",
                "dep_delay",
            ]
        ].copy()
        frame.loc[rng.random(len(frame)) < 0.10, "dep_delay"] = np.nan
        holdout = (frame.month >= 11).to_numpy()
    else:
        holdout = rng.permutation(len(frame)) < len(frame) // 5
        if name == "diamonds":
            y = frame.pop("price")
            for col in ("cut", "color", "clarity"):
                levels = sorted(frame.loc[~holdout, col].unique())
                frame[col] = pd.Categorical(frame[col], categories=levels).codes
                assert (frame[col] >= 0).all()
        else:
            y = frame.pop("mdvis") > 0
    x = np.ascontiguousarray(frame, dtype=np.float32)
    labels = np.asarray(y, dtype=np.float32)
    test = x[holdout]
    assert len(test) >= 1024 and len(test) < len(x)
    assert np.isnan(x).any() == (name == "flights")
    params = {
        "objective": "reg:squarederror" if name == "diamonds" else "binary:logistic",
        "tree_method": "hist",
        "nthread": 1,
        "max_depth": depth,
        "seed": SEED,
        "eta": 0.05,
    }
    data = xgb.DMatrix(x[~holdout], label=labels[~holdout], nthread=1)
    model = xgb.train(params, data, num_boost_round=rounds)
    assert model.num_boosted_rounds() == rounds
    dest.mkdir(parents=True, exist_ok=True)
    model.save_model(dest / "model.json")
    np.save(dest / "rows.npy", test)
    np.save(dest / "expected.npy", model.inplace_predict(test))
    np.save(dest / "margins.npy", model.inplace_predict(test, predict_type="margin"))
    meta = {
        "name": name,
        "package": package,
        "version": dist.version,
        "source": source,
        "source_sha256": checksum,
        "params": params,
        "trees": rounds,
        "train": data.num_row(),
        "rows": len(test),
        "columns": list(frame),
        "missing": int(np.isnan(test).sum()),
        "train_sha256": hashlib.sha256(
            x[~holdout].tobytes() + labels[~holdout].tobytes()
        ).hexdigest(),
        "files": {
            f: digest(dest / f)
            for f in ("model.json", "rows.npy", "expected.npy", "margins.npy")
        },
    }
    (dest / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(name, meta["train"], len(test), meta["files"]["model.json"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=CASES)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    build(args.case, args.dest)
