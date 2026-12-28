"""Frozen inputs shared by the reference capture and differential benchmarks."""

import numpy as np
from sklearn.datasets import load_breast_cancer, load_diabetes, load_digits, load_iris

SQUARE = "reg:squarederror"
BINARY = "binary:logistic"
MULTI = "multi:softprob"


def cases():
    rng = np.random.default_rng(7019)
    for name, loader, objective in [
        ("diabetes", load_diabetes, SQUARE),
        ("breast_cancer", load_breast_cancer, BINARY),
        ("iris", load_iris, MULTI),
        ("digits", load_digits, MULTI),
    ]:
        x, y = loader(return_X_y=True)
        perm = rng.permutation(len(y))
        yield name, x[perm], y[perm], None, objective, 24, 4, {}
    for n, d, depth, rounds, obj, name in [
        (10240, 16, 5, 40, SQUARE, "discrete"),
        (20480, 24, 6, 40, BINARY, "missing"),
        (4096, 8, 4, 20, SQUARE, "weighted"),
        (8192, 12, 5, 25, SQUARE, "continuous"),
        (65536, 32, 6, 32, BINARY, "wide"),
        (125000, 48, 6, 50, SQUARE, "large_continuous"),
    ]:
        x = rng.normal(size=(n, d)) if name.endswith("continuous") else rng.integers(-32, 32, (n, d)) / 16
        y = x[:, 0] * x[:, 1] - x[:, 2] + np.sin(x[:, 3]) + rng.normal(size=n) * 0.1
        if name == "missing":
            x[rng.random(x.shape) < 0.15] = np.nan
            y += 3 * np.isnan(x[:, 0])
        if obj == BINARY:
            y = (y > 0).astype(float)
        w = rng.integers(1, 5, n) if name == "weighted" else None
        extra = (
            dict(reg_lambda=1.7, reg_alpha=0.3, gamma=0.01, min_child_weight=2, max_delta_step=0.8)
            if w is not None
            else {}
        )
        yield name, x, y, w, obj, rounds, depth, extra
    x = np.tile([[1, 1, 0], [2, 2, 0], [3, 3, 0], [4, 4, 0]], (16, 1))
    yield "ties", x, x[:, 0] > 2, None, BINARY, 5, 4, {}
    yield "constant", x * 0, x[:, 0], None, SQUARE, 3, 4, {}
    xm = np.where(x[:, :1] > 2, np.nan, 1)
    yield "missing_only", xm, x[:, 0] > 2, None, BINARY, 5, 3, {}


def datasets():
    for name, x, y, w, obj, rounds, depth, extra in cases():
        x, y = (np.ascontiguousarray(a, dtype=np.float32) for a in (x, y))
        n = len(y) * 4 // 5
        w = None if w is None else np.asarray(w[:n], dtype=np.float32)
        p = dict(
            objective=obj,
            max_depth=depth,
            learning_rate=0.2,
            base_score=0.5,
            max_bin=256,
            reg_lambda=1.0,
            min_child_weight=1.0,
            reg_alpha=0.0,
            gamma=0.0,
            max_delta_step=0.0,
        )
        if obj == MULTI:
            p["num_class"] = int(y.max()) + 1
        p.update(extra)
        yield name, x[:n], y[:n], w, x[n:], y[n:], rounds, p
