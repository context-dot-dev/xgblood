"""Parameter conversion for the Blood CPU linear booster."""

import ctypes as c
import json
from dataclasses import dataclass

import numpy as np

from . import _check, _lib, _losses, _margin, _matrix, _Params, _slice, _slice_of
from . import model_io as io


@dataclass
class Linear:
    coef: np.ndarray
    base: np.ndarray
    objective: str
    rounds: int = 0
    converged: bool = False

    @property
    def n_features(self):
        return self.coef.shape[0] - 1

    def predict(self, x, *, output_margin=False, pred_leaf=False, pred_contribs=False, base_margin=None):
        if pred_leaf:
            raise ValueError("gblinear does not support prediction of leaf index")
        x = _matrix(x)
        if x.shape[1] != self.n_features:
            raise ValueError("Feature count mismatch")
        width = len(self.base)
        shape = (len(x), width)
        if pred_contribs:
            shape += (self.n_features + 1,)
        out = np.empty(shape, np.float32)
        initial = _margin(base_margin, len(x), width)
        fn = _lib.xgb_linear_predict
        fn.argtypes = _slice * 4 + [c.c_uint32, c.c_uint32] + _slice
        mode = 2 if pred_contribs else int(output_margin)
        _check(
            fn(
                *_slice_of(x),
                *_slice_of(self.base),
                *_slice_of(initial),
                *_slice_of(self.coef),
                io.OBJECTIVES[self.objective],
                mode,
                *_slice_of(out),
            )
        )
        if not mode and self.objective == "multi:softmax":
            return out.argmax(axis=1).astype(np.float32)
        return out[:, 0] if width == 1 else out

    def document(self):
        width = len(self.base)
        multi = self.objective.startswith("multi:")
        param = dict(
            num_feature=str(self.n_features),
            num_class=str(width if multi else 0),
            num_target=str(1 if multi else width),
            boost_from_average="0",
            base_score=io._base_score(self.base, self.objective),
        )
        model = dict(weights=self.coef.ravel().tolist(), boosted_rounds=self.rounds)
        return {
            "learner": dict(
                learner_model_param=param,
                objective=io._objective_config(self.objective, width),
                gradient_booster=dict(model=model, name="gblinear"),
            ),
            "version": [3, 5, 0],
        }

    @classmethod
    def load(cls, learner):
        objective = learner["objective"]["name"]
        cols, base, _ = io._model_layout(learner)
        model = learner["gradient_booster"]["model"]
        coef = np.asarray(model["weights"], dtype=np.float32)
        rounds = int(model["boosted_rounds"])
        if coef.shape != ((cols + 1) * len(base),) or not np.isfinite(coef).all() or rounds < 0:
            raise ValueError("Invalid linear model")
        return cls(coef.reshape(cols + 1, len(base)), base, objective, rounds)

    def dump(self, fmt):
        parts = dict(bias=self.coef[-1].tolist(), weight=self.coef[:-1].ravel().tolist())
        if fmt == "json":
            return json.dumps(parts)
        if fmt == "text":
            return "".join(
                key + ":\n" + "".join(f"{v:.6g}\n" for v in values) for key, values in parts.items()
            )
        raise ValueError("Linear models support text and JSON dump")


def linear_update(r, m, callback):
    p = r.params
    if callback or p.get("device", "cpu") != "cpu":
        raise ValueError("Linear updates require a built-in CPU objective")
    updater = p.get("updater", "shotgun")
    selector = p.get("feature_selector", "cyclic")
    if updater not in ("coord_descent", "shotgun"):
        raise ValueError("Unsupported linear updater")
    if updater == "shotgun" and selector not in ("cyclic", "shuffle"):
        raise ValueError("Shotgun supports cyclic or shuffle only")
    x = _matrix(m.x)
    rows, cols = x.shape
    y = np.ascontiguousarray(m.info.get("label", []), dtype=np.float32)
    weight = np.ascontiguousarray(m.info.get("weight", []), dtype=np.float32)
    classes = int(p.get("num_class", 0))
    width = classes or (y.shape[1] if y.ndim == 2 else 1)
    objective = p.get("objective", "multi:softmax" if classes > 1 else "reg:squarederror")
    loss = _losses.get(objective)
    if loss is None or loss > 10 or (loss == 2) != (classes > 1):
        raise ValueError("Unsupported linear objective or number of groups")
    if (
        weight.size not in (0, rows)
        or np.any(weight < 0)
        or not np.isfinite(weight).all()
        or y.size != rows * (1 if loss == 2 else width)
        or not np.isfinite(y).all()
    ):
        raise ValueError("Invalid linear labels or weights")
    automatic = r.model is None and "base_score" not in p
    if r.model is None:
        base = io._margin(np.full(width, p.get("base_score", 0.5), np.float32), objective)
        r.model = Linear(np.zeros((cols + 1, width), np.float32), base, objective)
        r.n_features = cols
    model = r.model
    if (
        not isinstance(model, Linear)
        or model.coef.shape != (cols + 1, width)
        or model.objective != objective
    ):
        raise ValueError("Incompatible linear booster")
    if model.converged:
        model.rounds += 1
        return
    order = np.arange(cols, dtype=np.uint32)
    if selector in ("shuffle", "random"):
        rng = np.random.default_rng(int(p.get("seed", 0)) + model.rounds)
        if selector == "random":
            order = rng.integers(cols, size=cols, dtype=np.uint32)
        else:
            rng.shuffle(order)
    elif selector not in ("cyclic", "thrifty", "greedy"):
        raise ValueError("Unknown linear feature selector")
    top = int(p.get("top_k", 0))
    tol = float(p.get("tolerance", 0))
    opts = np.array(
        [
            p.get("learning_rate", 0.5),
            p.get("reg_lambda", 0),
            p.get("reg_alpha", 0),
            0,
            0,
            0,
            p.get("scale_pos_weight", 1),
            p.get("huber_slope", 1),
            p.get("tweedie_variance_power", 1.5),
        ],
        dtype=np.float32,
    )
    if top < 0 or tol < 0 or not np.isfinite(opts).all() or opts.min() < 0:
        raise ValueError("Invalid linear regularization or learning rate")
    params = _Params(loss, 0, 0, *opts.view(np.uint32), 0)
    initial = _margin(m.info.get("base_margin"), rows, width)
    previous = model.coef.copy() if tol else None
    fn = _lib.xgb_linear_step
    fn.argtypes = _slice * 6 + [c.c_void_p, c.c_uint32] + _slice + [c.c_uint32, c.c_uint64]
    _check(
        fn(
            *_slice_of(x),
            *_slice_of(y),
            *_slice_of(weight),
            *_slice_of(initial),
            *_slice_of(model.base),
            *_slice_of(model.coef),
            params,
            automatic,
            *_slice_of(order),
            {"greedy": 1, "thrifty": 2}.get(selector, 0),
            top,
        )
    )
    if tol:
        model.converged = bool(np.max(np.abs(model.coef - previous)) <= tol)
    model.rounds += 1
