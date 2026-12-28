"""Bind the Blood ranking and survival gradients to the custom-gradient training path."""

import ctypes as c
from dataclasses import replace

import numpy as np

from . import _check, _lib, _slice, _slice_of, io, train

RANKING = ("rank:pairwise", "rank:ndcg", "rank:map")
SURVIVAL = ("survival:cox", "survival:aft")


def train_special(arguments):
    options = arguments.copy()
    x, y, weight = [options.pop(k) for k in ("x", "y", "weight")]
    n = len(x)
    objective = options.pop("objective")
    previous = options.pop("xgb_model")
    score = options.pop("base_score")
    group = options.pop("group")
    qid = options.pop("qid")
    lower = options.pop("label_lower_bound")
    upper = options.pop("label_upper_bound")
    params = options.pop("loss_params")
    if options.get("obj") is not None or options.get("eval_set") is not None:
        raise ValueError("Special objectives require built-in gradients and no validation set")
    if previous is not None and previous.objective != objective:
        raise ValueError("Inconsistent objective")
    spec = {"name": objective}
    weights = np.ascontiguousarray([] if weight is None else weight, dtype="f")
    if weights.ndim != 1 or not np.isfinite(weights).all() or np.any(weights < 0):
        raise ValueError("Invalid weights")
    grad, hess = np.empty(n, "f"), np.empty(n, "f")
    if objective in RANKING:
        if qid is not None:
            ids = np.asarray(qid)
            if group is not None or ids.shape != (n,) or np.any(ids[1:] < ids[:-1]):
                raise ValueError("Expected either sorted query IDs or group sizes")
            group = np.diff(np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1, n])
        sizes = np.asarray([n] if group is None else group)
        if sizes.ndim != 1 or sizes.dtype.kind not in "iu" or sizes.sum() != n or np.any(sizes < 0):
            raise ValueError("Invalid query groups")
        groups = np.r_[0, sizes.cumsum()].astype("uint32")
        if weights.size and weights.size != len(sizes):
            raise ValueError("Size of weights must be equal to the number of query groups")
        row_weight = None if not weights.size else np.repeat(weights, sizes.astype(np.intp))
        config = dict(
            lambdarank_pair_method="topk",
            lambdarank_normalization=True,
            lambdarank_score_normalization=True,
            lambdarank_bias_norm=1.0,
            lambdarank_unbiased=False,
            ndcg_exp_gain=True,
            lambdarank_num_pair_per_sample=4294967295,
        )
        if params.keys() - config.keys():
            raise TypeError("Unknown LambdaRank parameters")
        config.update(params)
        enabled = lambda name: str(config[name]).lower() in ("true", "1")
        mean = config["lambdarank_pair_method"] == "mean"
        if config["lambdarank_pair_method"] not in ("topk", "mean"):
            raise ValueError("Invalid pair method")
        count = int(config["lambdarank_num_pair_per_sample"])
        if count == 4294967295:
            count = 1 if mean else 32
        if count < 1 or count >= 2**32:
            raise ValueError("Invalid pair count")
        exponent = enabled("ndcg_exp_gain")
        labels = np.asarray(y, dtype="f")
        if objective == "rank:ndcg":
            if np.any(labels < 0) or np.any(labels != np.floor(labels)):
                raise ValueError("Relevance degrees must be non-negative integers")
            if exponent and np.any(labels > 31):
                raise ValueError("Set `ndcg_exp_gain` to false for relevance greater than 31")
        if objective == "rank:map" and not np.isin(labels, [0, 1]).all():
            raise ValueError("MAP requires binary relevance")
        spec["lambdarank_param"] = {
            k: str(int(v)) if isinstance(v, bool) else str(v) for k, v in config.items()
        }
        opts = np.array(
            [
                RANKING.index(objective),
                exponent,
                mean,
                count,
                enabled("lambdarank_normalization"),
                enabled("lambdarank_score_normalization"),
                0,
            ],
            dtype=np.uint32,
        )
        rng = np.random.RandomState(options.get("seed", 0))
        width = (
            (int(sizes.max()) if mean else min(int(sizes.max()), count))
            if enabled("lambdarank_unbiased")
            else 0
        )
        bias = np.ones(2 * width, dtype=np.float64)
        if previous is not None:
            if mean:
                rng.randint(2**32, size=len(previous.roots), dtype=np.uint32)
            old = (previous.roots.dtype.metadata or {}).get("objective", {})
            if width and "ti+" in old:
                bias[:] = old["ti+"] + old["tj-"]
        power = 1 / (1 + float(config["lambdarank_bias_norm"]))
        raw = 0.0 if score is None else float(score)
        fn = _lib.xgb_rank
        fn.argtypes = _slice * 6 + [c.c_double] + _slice * 2
        fn.restype = c.c_int32

        def calculate(margin, labels):
            grad.fill(0)
            hess.fill(0)
            if mean:
                opts[6] = rng.randint(2**32, dtype=np.uint32)
            _check(
                fn(
                    *_slice_of(margin),
                    *_slice_of(labels),
                    *_slice_of(weights),
                    *_slice_of(groups),
                    *_slice_of(opts),
                    *_slice_of(bias),
                    power,
                    *_slice_of(grad),
                    *_slice_of(hess),
                )
            )
            if width:
                spec["ti+"] = bias[:width].tolist()
                spec["tj-"] = bias[width:].tolist()
            return grad, hess
    else:
        row_weight = weight
        aft = objective == "survival:aft"
        default = 0.5 if aft else 1.0
        raw = io._margin(np.array([default if score is None else score], "f"), objective)[0]
        if aft:
            y = np.maximum(np.ascontiguousarray(lower, dtype="f"), 0)
            upper = np.ascontiguousarray(upper, dtype="f")
            if (
                y.shape != (n,)
                or upper.shape != (n,)
                or np.any(y < 0)
                or np.any(upper < y)
                or np.isnan(upper).any()
            ):
                raise ValueError("Invalid survival interval")
        else:
            upper = np.empty(0, dtype="f")
        name = params.pop("aft_loss_distribution", "normal")
        scale = float(params.pop("aft_loss_distribution_scale", 1.0))
        if params or scale <= 0 or not np.isfinite(scale):
            raise ValueError("Invalid survival parameters")
        distribution = ("normal", "logistic", "extreme").index(name)
        if aft:
            spec["aft_loss_param"] = dict(
                aft_loss_distribution=name, aft_loss_distribution_scale=str(scale)
            )
        fn = _lib.xgb_survival
        fn.argtypes = _slice * 4 + [c.c_float, c.c_float] + _slice * 2
        fn.restype = c.c_int32

        def calculate(margin, labels):
            _check(
                fn(
                    *_slice_of(margin),
                    *_slice_of(labels),
                    *_slice_of(upper),
                    *_slice_of(weights),
                    distribution,
                    scale,
                    *_slice_of(grad),
                    *_slice_of(hess),
                )
            )
            return grad, hess

    if previous is not None:
        raw = previous.base[0]
        previous = replace(previous, objective="reg:squarederror")
    options["obj"] = calculate
    model = train(x, y, weight=row_weight, xgb_model=previous, base_score=raw, **options)
    roots = model.roots.view(
        np.dtype("uint32", metadata={**(model.roots.dtype.metadata or {}), "objective": spec})
    )
    return replace(model, objective=objective, roots=roots)
