"""Update one layer of an existing scalar-leaf model through the Blood updaters."""

import ctypes as c
import json

import numpy as np

from . import (
    _EMPTY,
    Booster,
    _check,
    _lib,
    _losses,
    _margin,
    _Params,
    _slice,
    _slice_of,
)


def update_trees(record, data, x, callback=None):
    params = record.params
    source = getattr(record, "update_source", None)
    first = source is None
    if first:
        source = record.model
    operations = str(params.get("updater", "")).split(",")
    if not all(name in ("prune", "refresh") for name in operations):
        raise ValueError("Only prune and refresh can modify existing trees.")
    if not isinstance(source, Booster):
        raise ValueError("Updating requires an existing scalar-leaf tree model")
    if source.n_features != x.shape[1]:
        raise ValueError("Feature count mismatch")
    width = len(source.base)
    metadata = source.roots.dtype.metadata or {}
    parallel = metadata.get("parallel", 1)
    begin = 0 if first else len(record.model.roots)
    end = begin + width * parallel
    if end > len(source.roots):
        raise ValueError(
            "No more tree left for updating. Boosting rounds can not exceed previous training rounds"
        )
    stop = int(source.roots[end]) if end < len(source.roots) else len(source.nodes)
    nodes = source.nodes[:stop].copy()
    if begin:
        nodes[: len(record.model.nodes)] = record.model.nodes
    masks = (source.nodes.dtype.metadata or {}).get("masks", _EMPTY)
    objective = params.get("objective", source.objective)
    loss = _losses.get(objective, 13 if objective == "reg:normal" else None)
    y = weight = margins = levels = grad = hess = _EMPTY
    if "refresh" in operations:
        if params.get("monotone_constraints"):
            raise ValueError("Monotonic constraint is not supported by the `refresh` updater.")
        initial = data.info.get("base_margin")
        if first:
            margins = (
                _margin(initial, len(x), width) if initial is not None else np.tile(source.base, len(x))
            )
        else:
            margins = record.model.predict(x, output_margin=True, base_margin=initial)
        if callback:
            grad, hess = (np.ascontiguousarray(a, dtype=np.float32) for a in callback(margins, None))
            if grad.size != margins.size or hess.size != margins.size:
                raise ValueError("Gradient size mismatch")
        else:
            if loss is None:
                raise ValueError(f"Unsupported refresh objective {objective}")
            y = data.info["label"]
            weight = data.info.get("weight", _EMPTY)
            if loss in (11, 12):
                kind = "quantile" if loss == 11 else "expectile"
                key = f"{kind}_alpha"
                alpha = params.get(key)
                if alpha is None:
                    alpha = json.loads(metadata["objective"][f"{kind}_loss_param"][key])
                levels = np.ascontiguousarray(alpha, dtype=np.float32)
    depth = int(params.get("max_depth", 6))
    config = np.asarray(
        [
            params.get("learning_rate", 0.3) / parallel,
            params.get("reg_lambda", 1),
            params.get("reg_alpha", 0),
            params.get("gamma", 0),
            params.get("min_child_weight", 1),
            params.get("max_delta_step", 0),
            params.get("scale_pos_weight", 1),
            params.get("huber_slope", 1),
            params.get("tweedie_variance_power", 1.5),
        ],
        np.float32,
    )
    if depth < 0 or config.min() < 0 or not np.isfinite(config).all():
        raise ValueError("Invalid tree update parameters")
    native = _Params(loss or 0, depth, 0, *config.view(np.uint32))
    steps = np.asarray([int(name == "refresh") for name in operations], dtype=np.uint32)
    refresh = str(params.get("refresh_leaf", 1)).lower() not in ("0", "false")
    fn = _lib.xgb_update
    fn.argtypes = _slice * 11 + [c.c_void_p, c.c_uint64, c.c_uint32]
    fn.restype = c.c_int32
    arrays = (nodes, source.roots[begin:end], masks, x, y, weight, margins, levels, grad, hess, steps)
    _check(fn(*(arg for array in arrays for arg in _slice_of(array)), native, width, refresh))
    record.update_source = source
    record.model = Booster(nodes, source.roots[:end], source.base, source.objective, source.n_features)
