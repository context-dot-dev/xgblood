"""Dense CPU histogram boosting. Only NumPy and the Blood library are needed at runtime."""

import ctypes as c
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import model_io as io

_ext = "dylib" if sys.platform == "darwin" else "so"
_library = Path(__file__).resolve().with_name(f"libxgblood.{_ext}")
if not _library.is_file():
    _library = _library.parent.parent / "build" / _library.name
_lib = c.CDLL(str(_library))
_slice = [c.c_void_p, c.c_size_t]
_Params = c.c_uint32 * 25
_lib.xgb_logit.argtypes = _slice
_lib.xgb_logit.restype = None
_lib.xgb_predict.argtypes = _slice + [c.c_uint64] + _slice * 4 + [c.c_uint32] * 2 + _slice * 2
_lib.xgb_predict.restype = c.c_int32
_lib.xgb_shap.argtypes = _slice + [c.c_uint64] + _slice * 5
_lib.xgb_shap.restype = c.c_int32
_lib.xgb_explain.argtypes = _lib.xgb_shap.argtypes + [c.c_uint32]
_lib.xgb_explain.restype = c.c_int32
_lib.xgb_train.argtypes = (
    _slice * 4 + [c.c_uint32, c.c_void_p] + _slice * 8 + [c.c_uint32, c.c_uint32] + _slice * 5
)
_lib.xgb_train.restype = c.c_uint64
_lib.xgb_boost.argtypes = _slice * 4 + [c.c_void_p] + _slice * 6 + [c.c_uint64] + _slice * 2
_lib.xgb_boost.restype = c.c_uint64
_EMPTY = np.empty(0, dtype=np.float32)
_INTERACTION_ERROR = (
    "Approximate feature interactions are deprecated and no longer supported: "
    "they only produced zeros off the diagonal. Use exact interactions instead."
)
_lib.blood_last_trap_msg.restype = c.c_char_p
_losses = {
    "reg:squarederror": 0,
    "binary:logistic": 1,
    "reg:logistic": 1,
    "binary:logitraw": 1,
    "multi:softmax": 2,
    "multi:softprob": 2,
    "count:poisson": 3,
    "binary:hinge": 4,
    "reg:gamma": 5,
    "reg:pseudohubererror": 6,
    "reg:tweedie": 7,
    "reg:squaredlogerror": 8,
    "reg:squaredlog1perror": 9,
    "reg:absoluteerror": 10,
    "reg:quantileerror": 11,
    "reg:expectileerror": 12,
}


def _slice_of(a):
    return a.ctypes.data, a.size


def _check(ok):
    if not ok:
        msg = _lib.blood_last_trap_msg() if _lib.blood_last_trap_code() else None
        raise RuntimeError(msg or "Blood rejected the model or training inputs")


def _column_names(x, expected=()):
    columns = x.column_names if hasattr(type(x), "column_names") else getattr(x, "columns", None)
    if columns is None:
        return expected
    if hasattr(columns, "levels"):  # pandas MultiIndex uses space-separated labels in XGBoost.
        names = tuple(" ".join(map(str, key)) for key in columns)
    else:
        names = tuple(map(str, columns))
    if len(set(names)) != len(names):
        raise ValueError("Duplicate column names are not supported")
    if expected and names != expected:
        raise ValueError(f"feature_names mismatch: expected {expected}, got {names}")
    return names


def _matrix(x, missing=None):
    if type(x) is not np.ndarray:
        if np.ma.isMaskedArray(x):
            raise ValueError("Replace masked values with NaN before prediction or training")
        if hasattr(x, "tocoo"):
            coo = x.tocoo(copy=True)
            if np.iscomplexobj(coo.data):
                raise ValueError("Expected real-valued features")
            coo.sum_duplicates()
            x = np.full(coo.shape, np.nan, dtype=np.float32)
            x[coo.row, coo.col] = coo.data
        else:
            x = np.asarray(x)
    if x.dtype != np.float32 or not x.flags.c_contiguous or not x.flags.aligned:
        if np.iscomplexobj(x):
            raise ValueError("Expected real-valued features")
        x = np.require(x, dtype=np.float32, requirements=["C", "A"])
    if missing is not None and not np.isnan(missing):
        x = x.copy()
        x[x == np.float32(missing)] = np.nan
    if x.ndim != 2 or not x.shape[1] or np.isinf(x).any():
        raise ValueError("Expected a 2D numeric matrix without infinities")
    return x


def _margin(values, rows, width):
    if values is None:
        return _EMPTY
    a = np.require(values, dtype=np.float32, requirements=["C", "A"])
    if (a.shape != (rows, width) and not (width == 1 and a.shape == (rows,))) or not np.isfinite(a).all():
        raise ValueError("Invalid base_margin shape or values")
    return a


@dataclass(frozen=True, eq=False, slots=True)
class Booster:
    nodes: np.ndarray
    roots: np.ndarray
    base: np.ndarray
    objective: str
    n_features: int
    history: np.ndarray | None = None
    rng_state: bytes | None = None

    @property
    def feature_names(self):
        return (self.roots.dtype.metadata or {}).get("feature_names", ())

    @property
    def best_iteration(self):
        if self.history is None:
            raise ValueError("No validation history")
        parallel = (self.roots.dtype.metadata or {}).get("parallel", 1)
        rounds = len(self.roots) // (len(self.base) * parallel)
        return rounds - len(self.history) + int(self.history.argmin())

    def __post_init__(self):
        nodes, roots, base = self.nodes, self.roots, self.base
        for arr, expected in ((nodes, io.NODE), (roots, np.uint32), (base, np.float32)):
            if (
                arr.ndim != 1
                or arr.dtype != expected
                or not arr.flags.c_contiguous
                or not arr.flags.aligned
            ):
                raise ValueError("Incompatible native buffer")
        if not len(base) or bool(len(roots)) != bool(len(nodes)) or len(roots) % len(base):
            raise ValueError("Invalid output dimension")
        for arr in nodes, roots, base:
            arr.flags.writeable = False

    def save_model(self, path):
        io.save(path, self.nodes, self.roots, self.base, self.objective, self.n_features)

    def predict(
        self,
        x,
        *,
        output_margin=False,
        pred_leaf=False,
        pred_contribs=False,
        pred_interactions=False,
        approx_contribs=False,
        missing=None,
        base_margin=None,
    ):
        if type(x) is not np.ndarray:
            _column_names(x, self.feature_names)
        x = _matrix(x, missing)
        if (
            x.shape[1] != self.n_features
            or sum((output_margin, pred_leaf, pred_contribs, pred_interactions)) > 1
        ):
            raise ValueError("Feature count or prediction flags are invalid")
        initial = _margin(base_margin, len(x), len(self.base))
        masks = (self.nodes.dtype.metadata or {}).get("masks", _EMPTY)
        if pred_interactions and approx_contribs:
            raise ValueError(_INTERACTION_ERROR)
        if pred_contribs or pred_interactions:
            shape = (len(x), len(self.base)) + (self.n_features + 1,) * (2 if pred_interactions else 1)
            out = np.empty(shape, dtype=np.float32)
            mode = (4 if pred_interactions else 2) + int(approx_contribs)
            _check(
                _lib.xgb_explain(
                    *_slice_of(x),
                    self.n_features,
                    *_slice_of(self.nodes),
                    *_slice_of(self.roots),
                    *_slice_of(self.base),
                    *_slice_of(out),
                    *_slice_of(masks),
                    mode,
                )
            )
            if initial.size:
                bias = out[:, :, -1, -1] if pred_interactions else out[:, :, -1]
                bias += initial.reshape(len(x), -1) - self.base
            return out[:, 0] if len(self.base) == 1 else out
        width = len(self.roots) if pred_leaf else len(self.base)
        out = np.empty((len(x), width), dtype=np.float32)
        mode = 2 if pred_leaf else int(output_margin)
        _check(
            _lib.xgb_predict(
                *_slice_of(x),
                self.n_features,
                *_slice_of(self.nodes),
                *_slice_of(self.roots),
                *_slice_of(self.base),
                *_slice_of(initial),
                io.OBJECTIVES[self.objective],
                mode,
                *_slice_of(out),
                *_slice_of(masks),
            )
        )
        if not mode and self.objective == "multi:softmax":
            return out.argmax(axis=1).astype(np.float32)
        if pred_leaf:
            out = io.leaf_order(out, self.roots, len(self.base))
        return out[:, 0] if width == 1 else out


def load_model(path):
    return Booster(**io.load(path))


def _interleave(nodes, roots, groups, parallel):
    order = np.arange(len(roots)).reshape(-1, groups, parallel).swapaxes(1, 2).ravel()
    ends = np.append(roots[1:], len(nodes))
    packed = np.empty_like(nodes)
    result = np.empty_like(roots)
    pos = 0
    for dest, source in enumerate(order):
        start = int(roots[source])
        tree = nodes[start : int(ends[source])]
        result[dest] = pos
        sub = packed[pos : pos + len(tree)]
        sub[:] = tree
        for side in ("left", "right"):
            sub[side][sub[side] >= 0] += pos - start
        pos += len(tree)
    return packed, result


def _category_masks(x, feature_types, tree_method, xgb_model, max_cat_to_onehot, max_cat_threshold, splits):
    d = x.shape[1]
    if any(type(v) is not int or not 1 <= v < 2**31 for v in (max_cat_to_onehot, max_cat_threshold)):
        raise ValueError("Categorical split parameters must be positive integers")
    prior = (xgb_model.nodes.dtype.metadata or {}) if xgb_model is not None else {}
    if feature_types is None:
        feature_types = prior.get("types")
    categories = masks = _EMPTY
    if feature_types is not None:
        if len(feature_types) != d or not all(t in ("c", "i", "int", "float", "q") for t in feature_types):
            raise ValueError("Invalid feature types")
        if "c" in feature_types:
            if tree_method == "exact":
                raise ValueError("Categorical splits require hist or approx")
            categories = io.cardinalities(x, feature_types)
            previous = prior.get("masks", np.array([1], dtype=np.uint32))
            words = (int(categories.max()) + 31) // 32
            size = len(previous) + splits * (words + 1)
            if size >= 2**30:
                raise ValueError("Too many category masks")
            masks = np.empty(size, dtype=np.uint32)
            masks[: len(previous)] = previous
    if "types" in prior and tuple(feature_types) != prior["types"]:
        raise ValueError("Cannot change feature types during continuation")
    return categories, masks, feature_types


def _constraints(d, monotone_constraints, interaction_constraints):
    directions = np.empty(0, dtype=np.int32)
    if monotone_constraints is not None:
        raw = np.asarray(monotone_constraints)
        if raw.ndim != 1 or len(raw) > d or not np.isin(raw, [-1, 0, 1]).all():
            raise ValueError("Invalid monotone constraints")
        directions = np.zeros(d, dtype=np.int32)
        directions[: len(raw)] = raw
    interactions = np.empty(0, dtype=np.uint64)
    if interaction_constraints is not None:
        if len(interaction_constraints) > 64:
            raise ValueError("At most 64 interaction groups are supported")
        interactions = np.zeros(d, dtype=np.uint64)
        for i, group in enumerate(interaction_constraints):
            for feature in group:
                if type(feature) is not int or not 0 <= feature < d:
                    raise ValueError("Invalid interaction feature")
                interactions[feature] |= np.uint64(1 << i)
    return directions, interactions


def _sampling(
    d,
    feature_weights,
    tree_method,
    sampling_method,
    subsample,
    colsample_bytree,
    colsample_bylevel,
    colsample_bynode,
):
    if sampling_method not in ("uniform", "gradient_based"):
        raise ValueError("Unknown sampling method")
    if sampling_method == "gradient_based" and tree_method == "exact":
        raise ValueError("Only uniform sampling is supported for the exact tree method")
    fw = _EMPTY if feature_weights is None else np.ascontiguousarray(feature_weights, dtype=np.float32)
    if fw.size and (fw.shape not in ((d,), (d, 1)) or not np.isfinite(fw).all() or np.any(fw < 0)):
        raise ValueError("Expected one finite non-negative feature weight per column")
    rates = np.asarray([subsample, colsample_bytree, colsample_bylevel, colsample_bynode], np.float32)
    if not np.all((rates > 0) & (rates <= 1)):
        raise ValueError("Sampling rates must be in (0, 1]")
    return rates, fw


def train(
    x,
    y,
    *,
    weight=None,
    num_boost_round=10,
    objective="reg:squarederror",
    num_class=1,
    base_score=None,
    max_depth=6,
    max_bin=256,
    tree_method="hist",
    grow_policy="depthwise",
    learning_rate=0.3,
    reg_lambda=1.0,
    reg_alpha=0.0,
    gamma=0.0,
    min_child_weight=1.0,
    max_delta_step=0.0,
    scale_pos_weight=1.0,
    huber_slope=1.0,
    tweedie_variance_power=1.5,
    quantile_alpha=None,
    expectile_alpha=None,
    eval_set=None,
    eval_metric=None,
    early_stopping_rounds=None,
    xgb_model=None,
    feature_types=None,
    max_cat_to_onehot=4,
    max_cat_threshold=64,
    seed=0,
    seed_per_iteration=False,
    num_parallel_tree=1,
    subsample=1.0,
    sampling_method="uniform",
    feature_weights=None,
    colsample_bytree=1.0,
    colsample_bylevel=1.0,
    colsample_bynode=1.0,
    max_leaves=0,
    monotone_constraints=None,
    interaction_constraints=None,
    missing=None,
    base_margin=None,
    obj=None,
    group=None,
    qid=None,
    label_lower_bound=None,
    label_upper_bound=None,
    **loss_params,
):
    if isinstance(xgb_model, (str, Path)):
        xgb_model = load_model(xgb_model)
    if xgb_model is not None and not isinstance(xgb_model, Booster):
        raise ValueError("Continuation requires a Booster or JSON model path")
    if objective.startswith(("survival:", "rank:")):
        from .special import train_special

        return train_special({k: v for k, v in locals().items() if k != "train_special"})
    if loss_params or any(v is not None for v in (group, qid, label_lower_bound, label_upper_bound)):
        raise ValueError("Unsupported objective parameters")
    names = _column_names(x, xgb_model.feature_names if xgb_model is not None else ())
    x = _matrix(x, missing)
    n, d = x.shape
    y = np.require([] if y is None and not n else y, dtype=np.float32, requirements=["C", "A"])
    w = np.require([] if weight is None else weight, dtype=np.float32, requirements=["C", "A"])
    multi = (
        _losses.get(objective, 13) in (0, 1, 3, 4, 5, 6, 7, 8, 9, 10)
        and y.ndim == 2
        and y.shape[0] == n
        and y.shape[1] > 1
    )
    if (not multi and y.shape != (n,)) or not np.isfinite(y).all():
        raise ValueError("Need one finite label per row")
    if weight is not None and (
        w.shape != (n,) or not np.isfinite(w).all() or n and (w.min() < 0 or w.max() == 0)
    ):
        raise ValueError("Expected finite nonnegative sample weights with nonzero total")
    if objective not in _losses and objective != "reg:normal":
        raise ValueError("Unsupported training objective")
    loss = _losses.get(objective, 13)
    unlimited = type(max_depth) is int and max_depth == 0
    if unlimited:
        if tree_method == "exact":
            raise ValueError("Exact trees require a depth limit")
        max_depth = max(1, n)
    if any(type(v) is not int or v < 1 for v in (num_boost_round, num_class, max_depth, max_bin)):
        raise ValueError("Expected positive integer dimensions")
    if (max_depth > 16 and not unlimited) or not 2 <= max_bin < 2**31 or x.size >= 2**32:
        raise ValueError("Training dimensions exceed limits")
    if (loss == 2) != (num_class > 1):
        raise ValueError("Specify num_class only for multiclass")
    if loss == 13:
        num_class = 2
    if multi:
        num_class = y.shape[1]
    if n and (
        loss in (1, 4)
        and (y.min() < 0 or y.max() > 1)
        or loss == 2
        and (y.min() < 0 or y.max() >= num_class)
        or loss in (2, 4)
        and (y != np.floor(y)).any()
        or loss in (3, 7)
        and y.min() < 0
        or loss in (8, 9)
        and y.min() <= -1
        or loss == 5
        and y.min() <= 0
    ):
        raise ValueError("Labels outside the objective's domain")
    if scale_pos_weight != 1 and loss != 1 or huber_slope != 1 and loss != 6:
        raise ValueError("Inapplicable objective parameter")
    if not 1 <= tweedie_variance_power <= 2 or (loss != 7 and tweedie_variance_power != 1.5):
        raise ValueError("Invalid Tweedie variance power")
    levels = _EMPTY
    if (loss != 11 and quantile_alpha is not None) or (loss != 12 and expectile_alpha is not None):
        raise ValueError("Inapplicable quantile or expectile parameter")
    if loss in (11, 12):
        kind = "quantile" if loss == 11 else "expectile"
        levels = np.ascontiguousarray(quantile_alpha if loss == 11 else expectile_alpha, dtype=np.float32)
        if (
            levels.ndim != 1
            or not levels.size
            or not np.isfinite(levels).all()
            or levels.min() < 0
            or levels.max() > 1
        ):
            raise ValueError(f"{kind} alpha must be in the range [0.0, 1.0].")
        if (np.diff(levels) < 0).any():
            raise ValueError(f"{kind} alpha must be sorted in ascending order.")
        num_class = len(levels)
    config = np.array(
        [
            learning_rate,
            reg_lambda,
            reg_alpha,
            gamma,
            min_child_weight,
            max_delta_step,
            scale_pos_weight,
            huber_slope,
            tweedie_variance_power,
        ],
        np.float32,
    )
    if not np.isfinite(config).all() or config.min() < 0 or huber_slope <= 0:
        raise ValueError("Invalid training parameters")
    if type(max_leaves) is not int or not 0 <= max_leaves < 2**31:
        raise ValueError("Invalid leaf count")
    directions, interactions = _constraints(d, monotone_constraints, interaction_constraints)
    rates, fw = _sampling(
        d,
        feature_weights,
        tree_method,
        sampling_method,
        subsample,
        colsample_bytree,
        colsample_bylevel,
        colsample_bynode,
    )
    if type(num_parallel_tree) is not int or num_parallel_tree < 1 or type(seed) is not int:
        raise ValueError("Invalid number of parallel trees or seed")
    layer = num_class * num_parallel_tree
    capacity = max(1, 2 * min(n, 2 ** min(max_depth, 32), max_leaves or n) - 1) * layer * num_boost_round
    if capacity >= 2**31:
        raise ValueError("Too many nodes")
    if grow_policy not in ("depthwise", "lossguide"):
        raise ValueError("Invalid grow_policy")
    if tree_method not in ("auto", "hist", "exact", "approx"):
        raise ValueError("Invalid tree method")
    if tree_method == "exact":
        if colsample_bynode != 1.0:
            raise ValueError("The exact tree method does not support column sample by node")
        max_bin = 0
    if tree_method == "approx":
        max_bin |= 1 << 31
    start = len(xgb_model.roots) // layer if xgb_model is not None else 0
    config[0] /= num_parallel_tree
    params = _Params(
        loss,
        max_depth,
        max_bin,
        *config.view(np.uint32),
        max_leaves,
        num_parallel_tree,
        seed,
        int(seed_per_iteration),
        start,
        *rates.view(np.uint32),
        max_cat_to_onehot,
        max_cat_threshold,
        int(sampling_method == "gradient_based"),
        int(grow_policy == "lossguide" and tree_method != "exact"),
    )
    rng = np.zeros(625, dtype=np.uint32)
    if xgb_model is not None and xgb_model.rng_state is not None:
        rng[:] = np.frombuffer(xgb_model.rng_state, np.uint32)
    else:
        rng[624] = 625
    categories, masks, feature_types = _category_masks(
        x,
        feature_types,
        tree_method,
        xgb_model,
        max_cat_to_onehot,
        max_cat_threshold,
        (capacity - num_boost_round * layer) // 2,
    )
    if not n and base_score is None and xgb_model is None:
        if loss == 2:
            raise ValueError("Multi-class initialization requires positive total weight")
        base_score = 0.0
    base = (
        np.empty(num_class, dtype=np.float32)
        if base_score is None
        else io._margin(np.full(num_class, base_score, np.float32), objective)
    )
    nodes = np.empty(capacity, dtype=io.NODE)
    roots = np.empty(num_boost_round * layer, dtype=np.uint32)
    initial = _margin(base_margin, n, num_class)
    valid = labels = _EMPTY
    history = np.empty(0, dtype=np.float64)
    metric = 0
    if eval_set is not None:
        valid, labels = eval_set
        _column_names(valid, names)
        valid = _matrix(valid, missing)
        labels = np.require(labels, dtype=np.float32, requirements=["C", "A"])
        if (
            valid.shape != (len(labels), d)
            or labels.ndim != 1
            or not len(labels)
            or not np.isfinite(labels).all()
        ):
            raise ValueError("Invalid validation set")
        allowed = {0: ("rmse", "mae"), 1: ("logloss", "error"), 2: ("mlogloss", "merror")}
        if multi or loss not in allowed or objective == "binary:logitraw":
            raise ValueError("Unsupported validation objective")
        name = eval_metric or allowed[loss][0]
        if name not in allowed[loss]:
            raise ValueError("Incompatible objective and evaluation metric")
        if loss == 1 and (labels.min() < 0 or labels.max() > 1):
            raise ValueError("Invalid validation labels")
        metric = ("rmse", "logloss", "mlogloss", "mae", "error", "merror").index(name)
        history = np.full(num_boost_round, np.nan)
    elif early_stopping_rounds is not None or eval_metric is not None:
        raise ValueError("Validation requires eval_set")
    if early_stopping_rounds is not None and (
        type(early_stopping_rounds) is not int or not 0 < early_stopping_rounds < 2**32
    ):
        raise ValueError("Invalid patience")
    if xgb_model is not None:
        if (
            xgb_model.objective != objective
            or len(xgb_model.base) != num_class
            or (xgb_model.roots.dtype.metadata or {}).get("parallel", 1) != num_parallel_tree
        ):
            raise ValueError("Continuation requires a matching booster")
        if base_score is not None and not np.array_equal(xgb_model.base, base):
            raise ValueError("Cannot change the initial score during continuation")
        base = xgb_model.base.copy()
        initial = xgb_model.predict(x, output_margin=True, base_margin=base_margin)
        if eval_set is not None:
            initial = np.concatenate((initial, xgb_model.predict(valid, output_margin=True)))
    if obj is not None and n:
        if loss not in (0, 2) or eval_set is not None or base_score is None:
            raise ValueError(
                "Custom objectives need regression or multiclass, explicit base_score and no eval_set"
            )
        margins = initial.reshape(n, num_class).copy() if initial.size else np.tile(base, (n, 1))
        size = 0
        for i in range(num_boost_round):
            raw = margins[:, 0] if num_class == 1 else margins
            grad, hess = (np.asarray(v, dtype=np.float32) for v in obj(raw.copy(), y))
            if (
                grad.size != n * num_class
                or hess.size != n * num_class
                or not np.isfinite(grad).all()
                or not np.isfinite(hess).all()
                or hess.min() < 0
            ):
                raise ValueError("Invalid custom objective gradients")
            params[16] = start + i
            for k in range(num_class):
                g, h, m = (
                    np.ascontiguousarray(v.reshape(n, num_class)[:, k]) for v in (grad, hess, margins)
                )
                for j in range(num_parallel_tree):
                    roots[i * layer + k * num_parallel_tree + j] = size
                    params[15] = int(seed_per_iteration and k == 0 and j == 0)
                    size = _lib.xgb_boost(
                        *_slice_of(x),
                        *_slice_of(g),
                        *_slice_of(h),
                        *_slice_of(w),
                        params,
                        *_slice_of(rng),
                        *_slice_of(fw),
                        *_slice_of(directions),
                        *_slice_of(interactions),
                        *_slice_of(m),
                        *_slice_of(nodes),
                        size,
                        *_slice_of(categories),
                        *_slice_of(masks),
                    )
                    _check(size)
                margins[:, k] = m
    else:
        size = _lib.xgb_train(
            *_slice_of(x),
            *_slice_of(y),
            *_slice_of(w),
            *_slice_of(base),
            int(base_score is None and xgb_model is None),
            params,
            *_slice_of(rng),
            *_slice_of(fw),
            *_slice_of(levels),
            *_slice_of(directions),
            *_slice_of(interactions),
            *_slice_of(initial),
            *_slice_of(valid),
            *_slice_of(labels),
            metric,
            early_stopping_rounds or 0,
            *_slice_of(history),
            *_slice_of(nodes),
            *_slice_of(roots),
            *_slice_of(categories),
            *_slice_of(masks),
        )
        _check(size)
    nodes = nodes[:size]
    if eval_set is not None:
        history = history[np.isfinite(history)]
        roots = roots[: len(history) * layer]
    if num_parallel_tree > 1 and num_class > 1:
        nodes, roots = _interleave(nodes, roots, num_class, num_parallel_tree)
    if xgb_model is not None:
        offset = len(xgb_model.nodes)
        if offset + size >= 2**31:
            raise ValueError("Combined model too large")
        for side in ("left", "right"):
            nodes[side][nodes[side] >= 0] += offset
        roots = np.concatenate((xgb_model.roots, roots + offset))
        nodes = np.concatenate((xgb_model.nodes, nodes))
    if loss in (11, 12):
        spec = {"name": objective, f"{kind}_loss_param": {f"{kind}_alpha": json.dumps(levels.tolist())}}
    elif num_parallel_tree > 1 or names:
        spec = io._objective_config(objective, num_class)
    if loss in (11, 12) or num_parallel_tree > 1 or names:
        metadata = {"objective": spec, "parallel": num_parallel_tree, "feature_names": names}
        roots = roots.view(np.dtype(np.uint32, metadata=metadata))
    if masks.size:
        nodes = io.with_masks(nodes, masks[: masks[0]].copy(), feature_types)
    return Booster(nodes, roots, base, objective, d, history if len(history) else None, rng.tobytes())
