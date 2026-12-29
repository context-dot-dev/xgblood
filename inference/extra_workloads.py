"""Train five held-out ensembles from packaged data, without network fetches."""

import argparse
import hashlib
import json
from importlib.metadata import distribution
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import xgboost as xgb
from sklearn.feature_extraction.text import TfidfVectorizer

from .workloads import SEED, digest

# Dataset, checksum of packaged bytes, objective, boosting rounds, depth cap.
CASES = {
    "movies": (
        "ggplot2movies/movies",
        "4b980dfedee533f6e1541f4c630bf223b9af3081a59075d8d27ab075203d0079",
        "reg:squarederror",
        512,
        12,
    ),
    "birds": (
        "openintro/birds",
        "62dc31b830f0ca9f42df768ac8455e11b9cf1782465e8208c32a40e88b0753bc",
        "multi:softprob",
        256,
        6,
    ),
    "movielens": (
        "dslabs/movielens",
        "f11eb406d322dbeff4445a4e4954b6a37b6c210af3f2142310e895d2ee15f3c5",
        "rank:ndcg",
        512,
        6,
    ),
    "reviews": (
        "modeldata/training_data",
        "6dec4b73f69bdf67c3d664dcfe28e1a5bbf01df2d94690d398ac8f4318ef4495",
        "binary:logistic",
        768,
        6,
    ),
    "births": (
        "mosaicData/Birthdays",
        "97dd6f6f38cb0f9d7caf9376f510b48309fffba3e6ec262e5df03e35c097d87a",
        "count:poisson",
        768,
        7,
    ),
}


def _split(case, df):
    rng = np.random.default_rng(SEED)
    groups = None
    if case == "movielens":
        df = df.sort_values("userId", kind="stable")
        users = df.userId.unique()
        test = df.userId.isin(rng.permutation(users)[: len(users) // 5]).to_numpy()
        groups = df.userId.to_numpy()
        features = df.genres.str.get_dummies()
        features = features.loc[:, features.loc[~test].any()]
        features["year"] = df.year
        counts = df.loc[~test, "movieId"].value_counts()
        features["popularity"] = df.movieId.map(counts).fillna(0)
        labels = df.rating * 2
        split = "Random 20% of users. Each user's rated films form one ranking group."
        limits = "Movies recur. Relevance is twice the star rating. No candidate retrieval or sorting."
    elif case == "reviews":
        reviews = df.review.drop_duplicates().to_numpy()
        test = df.review.isin(rng.permutation(reviews)[: len(reviews) // 3]).to_numpy()
        vectorizer = TfidfVectorizer(dtype=np.float32, max_features=8192, ngram_range=(1, 2))
        vectorizer.fit(df.loc[~test, "review"])
        features = vectorizer.transform(df.review).tocsr()
        features.sort_indices()
        labels = df.score == "great"
        split = "Random third of distinct review texts, grouping identical strings."
        limits = "Train-only TF-IDF. Vectorization excluded. Absent CSR entries represent missing values."
    elif case == "births":
        test = (df.year >= 1987).to_numpy()
        features = df[["year", "month", "day", "state", "wday"]]
        labels = df.births
        split = "Daily state counts, 1969–1986 for training and 1987–1988 for testing."
        limits = "States recur and only recorded state-day counts are present."
    elif case == "birds":
        classes = ["Approach", "Take-off run", "Climb", "Landing Roll"]
        df = df[df.phase_of_flt.isin(classes)]
        test = rng.permutation(len(df)) < len(df) // 5
        features = df[["height", "speed", "num_engs", "ac_mass", "time_of_day", "sky"]]
        labels = pd.Categorical(df.phase_of_flt, categories=classes).codes
        split = "Random 20% of bird strike reports from four phases of flight."
        limits = "Classifies reported incidents only. Missing measurements and repeated feature rows occur."
    else:
        test = rng.permutation(len(df)) < len(df) // 5
        features = df[
            [
                "year",
                "length",
                "budget",
                "Action",
                "Animation",
                "Comedy",
                "Drama",
                "Documentary",
                "Romance",
                "Short",
            ]
        ]
        labels = df.rating
        split = "Random 20% of films, excluding title, votes and rating breakdown from inputs."
        limits = "Budget is often missing. Different films can share the same features."
    if not sp.issparse(features):
        train_cols = pd.get_dummies(features.loc[~test]).columns
        features = pd.get_dummies(features).reindex(columns=train_cols)
        features = np.ascontiguousarray(features, dtype=np.float32)
    return features, np.asarray(labels, dtype=np.float32), test, groups, split, limits


def _depth(tree):
    depths = [0] * len(tree["left_children"])
    for i, (left, right) in enumerate(zip(tree["left_children"], tree["right_children"])):
        if left != -1:
            depths[left] = depths[right] = depths[i] + 1
    return max(depths)


def generate(case, output_dir: Path):
    if xgb.__version__ != "3.5.0" or xgb.build_info().get("BLOOD"):
        raise ValueError("Requires upstream XGBoost 3.5.0")
    source, checksum, objective, rounds, depth = CASES[case]
    dist = distribution("rdatasets")
    path = Path(dist.locate_file(f"rdatasets/_data/{source}.pkl.compress"))
    # Only deserialize the exact package assets pinned above.
    if dist.version != "0.2.10" or digest(path) != checksum:
        raise ValueError(f"Unexpected dataset for {source}")
    df = pd.read_pickle(path, compression="xz")
    x, y, test, groups, split, limits = _split(case, df)
    train, rows = x[~test], x[test]
    params = {
        "objective": objective,
        "tree_method": "hist",
        "nthread": 1,
        "seed": SEED,
        "max_depth": depth,
        "eta": 0.05,
    }
    if case == "birds":
        params["num_class"] = 4
    data = xgb.DMatrix(
        train, label=y[~test], nthread=1, qid=None if groups is None else groups[~test]
    )
    model = xgb.train(params, data, num_boost_round=rounds)
    output_dir.mkdir(exist_ok=True, parents=True)
    model.save_model(output_dir / "model.json")
    if sp.issparse(rows):
        filename = "features.npz"
        sp.save_npz(output_dir / filename, rows, compressed=False)
        arrays = [train.indptr, train.indices, train.data]
    else:
        filename = "features.npy"
        np.save(output_dir / filename, rows)
        arrays = [train]
    train_hash = hashlib.sha256()
    for arr in [*arrays, y[~test], test]:
        train_hash.update(arr.tobytes())
    if groups is not None:
        train_hash.update(groups.tobytes())
    trees = json.loads((output_dir / "model.json").read_text())["learner"]["gradient_booster"][
        "model"
    ]["trees"]
    meta = {
        "name": case,
        "package": "rdatasets",
        "version": dist.version,
        "source": source,
        "source_sha256": checksum,
        "params": params,
        "train": train.shape[0],
        "rows": rows.shape[0],
        "columns": rows.shape[1],
        "trees": len(trees),
        "max_depth_observed": max(map(_depth, trees)),
        "split": split,
        "limitations": limits,
        "train_sha256": train_hash.hexdigest(),
        "files": {f: digest(output_dir / f) for f in ("model.json", filename)},
    }
    if groups is not None:
        meta["heldout_groups"] = len(np.unique(groups[test]))
    if sp.issparse(rows):
        meta["nnz"] = rows.nnz
    (output_dir / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=CASES)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    print(json.dumps(generate(args.case, args.dest), indent=2))
