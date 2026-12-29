"""Reusable prediction plans for direct Blood boosters."""

import ctypes as c
import io
import json
import operator
from functools import partial
from pathlib import Path

import numpy as np

import xgblood as xb

from . import _arrays

_path = Path(xb._lib._name).with_name(f"libxgblood_inference.{xb._ext}")
_lib = c.CDLL(str(_path))
_slice = (c.c_void_p, c.c_size_t)
_pack = _lib.xgb_pack
_pack.argtypes = (*_slice, *_slice, c.c_uint64, *_slice)
_pack.restype = c.c_uint64


class Predictor:
    """Snapshot of a model. Calls can share a plan, but must use separate outputs."""

    __slots__ = ("_cols", "_model", "_score", "_slots", "_softmax", "_width")

    def __init__(self, model, threads):
        threads = operator.index(threads)
        if not 1 <= threads <= 4096:
            raise ValueError("Expected 1 to 4096 threads")
        self._cols = model.n_features
        self._width = len(model.base)
        self._softmax = model.objective == "multi:softmax"
        meta = model.nodes.dtype.metadata or {}
        nodes = model.nodes.copy()
        categorical = "masks" in meta and meta["masks"].size
        if categorical:
            nodes = xb.io.with_masks(
                nodes.view(xb.io.NODE), meta["masks"].copy(), meta["types"]
            )
        self._model = xb.Booster(
            nodes, model.roots.copy(), model.base.copy(), model.objective, self._cols
        )
        self._score = None
        self._slots = None
        if categorical or not len(model.roots):
            return
        args = (*xb._slice_of(nodes), *xb._slice_of(self._model.roots), self._cols)
        count = _pack(*args, None, 0)
        if not count:
            raise ValueError("Invalid tree layout")
        slots = np.empty(count, dtype=np.uint64)
        if _pack(*args, *xb._slice_of(slots)) != count:
            raise ValueError("Packing the trees failed")
        slots.flags.writeable = False
        self._slots = slots
        self._score = partial(
            _arrays.score,
            slots,
            self._model.base,
            self._cols,
            threads,
            xb.io.OBJECTIVES[model.objective],
        )

    @property
    def packed_bytes(self):
        """Additional tree storage in bytes. Zero when using ordinary traversal."""
        return 0 if self._slots is None else self._slots.nbytes

    def predict(
        self, x, *, output_margin=False, out=None, missing=None, base_margin=None
    ):
        """Score new rows. An optional writable C-contiguous float32 output is returned by identity."""
        if (
            type(x) is not np.ndarray
            or x.dtype != np.float32
            or not x.flags.c_contiguous
            or not x.flags.aligned
            or missing is not None
        ):
            xb._column_names(x, self._model.feature_names)
            x = xb._matrix(x, missing)
        if x.ndim != 2 or x.shape[1] != self._cols:
            raise ValueError("Incorrect number of features")
        n = len(x)
        width = self._width
        classify = self._softmax and not output_margin
        shape = (n,) if width == 1 or classify else (n, width)
        fallback = self._score is None or base_margin is not None
        if out is not None and (
            type(out) is not np.ndarray
            or out.shape != shape
            or out.dtype != np.float32
            or not out.flags.carray
            or ((classify or fallback) and np.shares_memory(out, x))
        ):
            raise ValueError("Invalid or overlapping output buffer")
        if fallback:
            result = self._model.predict(
                x, output_margin=output_margin, base_margin=base_margin
            )
            if out is None:
                return result
            out[...] = result
            return out
        target = (
            np.empty((n, width), dtype=np.float32)
            if classify
            else (np.empty(shape, dtype=np.float32) if out is None else out)
        )
        status = self._score(x, target, output_margin)
        if status != 1:
            raise ValueError("Invalid input or prediction failed")
        if not classify:
            return target
        result = target.argmax(axis=1).astype(np.float32)
        if out is None:
            return result
        out[...] = result
        return out


def prepare(model, *, threads=1):
    """Pack a Blood Booster or snapshot a live xgboost.Booster via its JSON representation."""
    if not isinstance(model, xb.Booster):
        if not hasattr(model, "save_raw"):
            raise TypeError(
                "Expected a Booster. For sklearn use estimator.get_booster()."
            )
        model = xb.Booster(
            **xb.io.from_doc(json.loads(model.save_raw(raw_format="json")))
        )
    return Predictor(model, threads)


def load_model(path, *, threads=1):
    """Read an upstream JSON model or a UBJSON model with optional py-ubjson."""
    data = Path(path).read_bytes()
    if data.startswith(b"{L"):
        import ubjson

        stream = io.BytesIO(data)
        doc = ubjson.load(stream, no_bytes=True)
        if stream.tell() != len(data):
            raise ValueError("Trailing data after UBJSON model")
    else:
        doc = json.loads(data)
    return prepare(xb.Booster(**xb.io.from_doc(doc)), threads=threads)
