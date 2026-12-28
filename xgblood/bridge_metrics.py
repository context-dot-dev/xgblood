"""Metric configuration and XGBoost evaluation string encoding."""

import ctypes as c
import json

import numpy as np

from .model_io import OBJECTIVES

_NAMES = (
    "rmse",
    "mae",
    "rmsle",
    "mape",
    "error",
    "logloss",
    "merror",
    "mlogloss",
    "gamma-deviance",
    "gamma-nloglik",
    "poisson-nloglik",
    "tweedie-nloglik",
    "mphe",
    "quantile",
    "expectile",
    "normal-nloglik",
    "auc",
    "aucpr",
    "ndcg",
    "map",
    "pre",
    "ams",
    "cox-nloglik",
    "aft-nloglik",
    "interval-regression-accuracy",
)
_DEFAULT = {
    "reg:squarederror": "rmse",
    "reg:logistic": "rmse",
    "reg:absoluteerror": "mae",
    "reg:squaredlogerror": "rmsle",
    "reg:squaredlog1perror": "rmsle",
    "reg:pseudohubererror": "mphe",
    "reg:quantileerror": "quantile",
    "reg:expectileerror": "expectile",
    "survival:cox": "cox-nloglik",
    "survival:aft": "aft-nloglik",
    "reg:normal": "normal-nloglik",
    "binary:hinge": "error",
    "reg:gamma": "gamma-deviance",
    "binary:logistic": "logloss",
    "binary:logitraw": "logloss",
    "count:poisson": "poisson-nloglik",
    "multi:softmax": "mlogloss",
    "multi:softprob": "mlogloss",
}


def _enabled(value):
    return str(value).lower() in {"1", "true", "yes"}


def _metrics(params, objective):
    names = params.get("eval_metric", [])
    if isinstance(names, str):
        names = [names]
    if names or _enabled(params.get("disable_default_eval_metric", 0)):
        return names
    if objective == "reg:tweedie":
        return [f"tweedie-nloglik@{float(params.get('tweedie_variance_power', 1.5)):g}"]
    if objective.startswith("rank:"):
        name = "map" if objective == "rank:map" else "ndcg"
        if params.get("lambdarank_pair_method", "topk") == "topk":
            name += f"@{params.get('lambdarank_num_pair_per_sample', 32)}"
        return [name]
    return [_DEFAULT.get(objective, "rmse")]


def _options(raw, params, width):
    name, _, suffix = raw.rstrip("-").partition("@")
    if name not in _NAMES:
        raise ValueError(f"Unknown metric function {name}")
    args = [0.0]
    if name == "error":
        args = [float(suffix or 0.5)]
        raw = name if args[0] == 0.5 else f"error@{args[0]:g}"
    elif name == "tweedie-nloglik":
        if not suffix or not 1 <= float(suffix) < 2:
            raise ValueError("tweedie-nloglik must be in format tweedie-nloglik@rho, 1 <= rho < 2")
        args = [float(suffix)]
        raw = f"{name}@{args[0]:g}"
    elif name in ("quantile", "expectile"):
        args = params.get(name + "_alpha", 0.5)
        if isinstance(args, str):
            args = json.loads(args)
        args = np.atleast_1d(args)
        if len(args) != width:
            raise ValueError("Expected one alpha for each model output")
    elif name == "ams":
        if not suffix or not 0 <= float(suffix) <= 1:
            raise ValueError("AMS must be in format ams@k")
        args = [float(suffix)]
        raw = f"ams@{args[0]:g}"
    elif name == "aft-nloglik":
        dist = params.get("aft_loss_distribution", "normal")
        args = [
            ("normal", "logistic", "extreme").index(dist),
            float(params.get("aft_loss_distribution_scale", 1)),
        ]
        if args[1] <= 0:
            raise ValueError("AFT scale must be positive")
    elif name == "mphe":
        args = [float(params.get("huber_slope", 1))]
    elif name in ("pre", "ndcg", "map"):
        args = [int(suffix or 0), raw.endswith("-"), _enabled(params.get("ndcg_exp_gain", 1))]
    return raw, _NAMES.index(name), np.ascontiguousarray(args, dtype=np.float32)


def _evaluate(model, data, params, raw, margins):
    from . import _lib, _slice_of

    width = len(model.base)
    name, kind, args = _options(raw, params, width)
    y = np.ascontiguousarray(data.info.get("label", []), dtype=np.float32)
    w = np.ascontiguousarray(data.info.get("weight", []), dtype=np.float32)
    groups = np.ascontiguousarray(data.info.get("group_ptr", []), dtype=np.uint32)
    rows = len(data.x)
    if 18 <= kind <= 20 and groups.size < 2:
        groups = np.asarray([0, rows], dtype=np.uint32)
    if kind < 16 or kind > 20:
        groups = np.empty(0, dtype=np.uint32)
    if groups.size >= 2:
        if (
            width != 1
            or y.size != rows
            or groups[0]
            or groups[-1] != rows
            or (groups[:-1] > groups[1:]).any()
        ):
            raise ValueError("Invalid query groups for ranking")
        if kind == 17 and ((y < 0) | (y > 1)).any():
            raise ValueError("PR-AUC supports only binary relevance for learning to rank.")
    if w.size and w.size != (groups.size - 1 if groups.size > 1 else rows):
        raise ValueError("Invalid weight count")
    if kind in (23, 24):
        bounds = [
            np.asarray(data.info.get(f"label_{side}_bound", []), np.float32).ravel()
            for side in ("lower", "upper")
        ]
        if width != 1 or any(b.size != rows for b in bounds):
            raise ValueError("Expected lower and upper bounds for each row")
        y = np.concatenate(bounds)
    elif kind in (6, 7, 13, 14, 15, 16, 17):
        if y.size != rows and not (kind in (16, 17) and y.size == margins.size):
            raise ValueError("label and prediction size not match")
    elif y.size != margins.size:
        raise ValueError("label and prediction size not match")
    if kind in (21, 22) and width != 1:
        raise ValueError("Expected one prediction per row")
    if kind == 15 and width != 2:
        raise ValueError("normal-nloglik requires two outputs")
    fn = _lib.xgb_metric
    pair = [c.c_void_p, c.c_size_t]
    fn.argtypes = pair * 5 + [c.c_uint64, c.c_uint32, c.c_uint32] + pair
    fn.restype = c.c_int32
    value = np.empty(1, dtype=np.float64)
    pred = margins.copy()
    link = 0 if model.objective == "survival:aft" else OBJECTIVES[model.objective]
    if not fn(
        *_slice_of(pred),
        *_slice_of(y),
        *_slice_of(w),
        *_slice_of(groups),
        *_slice_of(args),
        width,
        link,
        kind,
        *_slice_of(value),
    ):
        raise ValueError(f"Invalid input to {name}")
    return name, float(value[0])


class MetricsMixin:
    def XGBoosterEvalOneIter(self, handle, iteration, dmats, names, count, out):
        rec = self.get(handle)
        formatted = [f"[{self.number(iteration)}]"]
        metrics = _metrics(rec.params, rec.model.objective)
        if metrics and not rec.params.get("eval_metric"):
            rec.params["eval_metric"] = metrics
        for i in range(self.number(count)):
            if not metrics:
                break
            data = self.gather_matrix(self.get(dmats[i]))
            x = self.recode(data.x, data.categories, rec.categories)
            margins = rec.model.predict(x, output_margin=True, base_margin=data.info.get("base_margin"))
            seen = set()
            for raw in metrics:
                name, value = _evaluate(rec.model, data, rec.params, raw, margins)
                if name not in seen:
                    formatted.append(f"{self.text(names[i])}-{name}:{value:.17f}")
                    seen.add(name)
        message = "\t".join(formatted).encode()
        self.keep(message)
        self.write(out, message, c.c_char_p)
