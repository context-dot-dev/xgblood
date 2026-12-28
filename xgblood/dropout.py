"""Select active trees before gradient calculation, then normalize the dropped and new trees."""

import ctypes as c
from dataclasses import replace

import numpy as np

from . import _check, _lib, _slice, _slice_of


def dart_step(record, step):
    model = record.model
    if model is None:
        return step(None)
    params = record.params
    n = len(model.roots)
    previous = getattr(record, "dart_weights", []) or [1.0] * n
    weights = np.array([*previous, 1.0], dtype="f")
    dropped = np.zeros(n, dtype="uint32")
    if model.rng_state is None:
        rng = np.random.RandomState(params.get("seed", 0))
        state = np.r_[rng.get_state()[1], np.uint32(624)]
        if hasattr(model, "leaves"):
            state = np.append(state, np.uint32(0))
    else:
        state = np.frombuffer(model.rng_state, dtype="uint32").copy()
    rate, skip = params.get("rate_drop", 0), params.get("skip_drop", 0)
    sample, norm = params.get("sample_type", "uniform"), params.get("normalize_type", "tree")
    if not (
        0 <= rate <= 1
        and 0 <= skip <= 1
        and sample in ("uniform", "weighted")
        and norm in ("tree", "forest")
    ):
        raise ValueError("Invalid dropout parameters")
    fn = _lib.xgb_dropout
    fn.argtypes = _slice * 3 + [c.c_float] * 3 + [c.c_uint32] * 3
    fn.restype = c.c_int32
    _check(
        fn(
            *_slice_of(state[:625]),
            *_slice_of(weights),
            *_slice_of(dropped),
            rate,
            skip,
            params.get("learning_rate", 0.3),
            sample == "weighted",
            norm == "forest",
            params.get("one_drop", 0),
        )
    )
    vector = hasattr(model, "leaves")
    order = np.arange(n)
    if not vector:
        groups = len(model.base)
        parallel = (model.roots.dtype.metadata or {}).get("parallel", 1)
        order = order.reshape(-1, groups, parallel).swapaxes(1, 2).ravel()
    extents = np.diff(np.append(model.roots, len(model.nodes)))
    mask = np.repeat(dropped[order], extents).astype(bool) & (model.nodes["left"] == -1)
    field = "leaves" if vector else "nodes"
    original = getattr(model, field)
    active = original.copy()
    scores = active if vector else active["value"]
    scores[mask] = 0
    result = step(replace(model, **{field: active}, rng_state=state.tobytes()))
    updated = getattr(result, field).copy()
    scores = updated if vector else updated["value"]
    factors = np.repeat(weights[:-1][order] / np.asarray(previous, dtype="f")[order], extents)
    old = len(active)
    source = original if vector else original["value"]
    scores[:old][mask] = source[mask] * (factors[mask, None] if vector else factors[mask])
    scores[old:][result.nodes["left"][old:] == -1] *= weights[-1]
    record.dart_weights = weights[:-1].tolist() + [float(weights[-1])] * (len(result.roots) - n)
    return replace(result, **{field: updated})
