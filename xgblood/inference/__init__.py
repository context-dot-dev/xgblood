"""Reusable prediction plans for direct Blood boosters."""

import ctypes as c
import json
import operator
from functools import partial
from pathlib import Path

import numpy as np

from .. import _model as xb
from . import _arrays

_lib = xb._lib
_slice = (c.c_void_p, c.c_size_t)
_pack = _lib.xgb_pack
_pack.argtypes = (*_slice, *_slice, c.c_uint64, *_slice)
_pack.restype = c.c_uint64
_index = _lib.xgb_csr_index
_index.argtypes = _slice * 5
_index.restype = c.c_uint64
_sparse = _lib.xgb_score_csr
_sparse.argtypes = (
    *(_slice * 4),
    c.c_float,
    c.c_uint64,
    c.c_uint32,
    *(_slice * 4),
    c.c_bool,
)
_sparse.restype = c.c_int32


class Predictor:
    """Snapshot of a model. Calls can share a plan, but must use separate outputs."""

    __slots__ = (
        "_cols",
        "_csr",
        "_missing",
        "_model",
        "_score",
        "_slots",
        "_softmax",
        "_threads",
        "_width",
    )

    def __init__(self, model, threads, missing=None):
        threads = operator.index(threads)
        if not 1 <= threads <= 4096:
            raise ValueError("Expected 1 to 4096 threads")
        self._missing = missing
        self._csr = None
        self._threads = threads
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
        size = 0 if self._slots is None else self._slots.nbytes
        if self._csr is not None:
            size += sum(a.nbytes for a in self._csr)
        return size

    def _predict_csr(self, x, out, margin):
        if x.ndim != 2 or x.shape[1] != self._cols:
            raise ValueError("Incorrect number of features")
        buffers = (x.indptr, x.indices, x.data)
        for a, dtype in zip(buffers, (np.int32, np.int32, np.float32)):
            if (
                type(a) is not np.ndarray
                or a.ndim != 1
                or a.dtype != dtype
                or not a.flags.c_contiguous
                or not a.flags.aligned
            ):
                return None
        if out is None:
            out = np.empty(x.shape[0], dtype=np.float32)
        elif (
            type(out) is not np.ndarray
            or out.shape != (x.shape[0],)
            or out.dtype != np.float32
            or not out.flags.carray
            or any(np.shares_memory(out, a) for a in buffers)
        ):
            raise ValueError("Invalid or overlapping output buffer")
        model = self._model
        if self._csr is None:
            offsets = np.empty(self._cols + 1, dtype=np.uint32)
            defaults = np.empty(len(model.roots), dtype=np.float32)
            args = (
                *xb._slice_of(model.nodes),
                *xb._slice_of(model.roots),
                *xb._slice_of(offsets),
                *xb._slice_of(defaults),
            )
            count = _index(*args, None, 0)
            links = np.empty(count, dtype=np.uint32)
            if _index(*args, *xb._slice_of(links)) != count:
                raise ValueError("Invalid sparse tree index")
            for a in (offsets, defaults, links):
                a.flags.writeable = False
            self._csr = offsets, defaults, links
        offsets, defaults, links = self._csr
        status = _sparse(
            *xb._slice_of(model.nodes),
            *xb._slice_of(offsets),
            *xb._slice_of(defaults),
            *xb._slice_of(links),
            model.base[0],
            self._threads,
            xb.io.OBJECTIVES[model.objective],
            *xb._slice_of(buffers[0]),
            *xb._slice_of(buffers[1]),
            *xb._slice_of(buffers[2]),
            *xb._slice_of(out),
            margin,
        )
        if status == 2:
            dense = buffers[2].reshape(x.shape)
            status = self._score(dense, out, margin)
            if status != 1:
                raise ValueError("Dense prediction failed")
        if status < 0:
            raise ValueError("Invalid CSR input")
        return out if status else None

    def predict(
        self, x, *, output_margin=False, out=None, missing=None, base_margin=None
    ):
        """Score new rows. An optional writable C-contiguous float32 output is returned by identity."""
        if missing is None:
            missing = self._missing
        if (
            type(x) is not np.ndarray
            or x.dtype != np.float32
            or not x.flags.c_contiguous
            or not x.flags.aligned
            or missing is not None
        ):
            xb._column_names(x, self._model.feature_names)
            if (
                self._score is not None
                and self._width == 1
                and not self._softmax
                and self._cols <= 1_048_576
                and missing is None
                and base_margin is None
                and hasattr(x, "tocoo")
                and getattr(x, "format", None) == "csr"
            ):
                result = self._predict_csr(x, out, output_margin)
                if result is not None:
                    return result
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


def prepare(model, *, threads=1, early_stopping=True):
    """Snapshot a live Booster or sklearn estimator, respecting best_iteration by default."""
    missing = None
    if hasattr(model, "get_booster"):
        missing = getattr(model, "missing", None)
        if missing is not None and np.isnan(missing):
            missing = None
        model = model.get_booster()
    if not isinstance(model, xb.Booster):
        if not hasattr(model, "save_raw"):
            raise TypeError("Expected an XGBoost Booster or fitted estimator")
        doc = json.loads(model.save_raw(raw_format="json"))
        model = xb.Booster(**xb.io.from_doc(doc, early_stopping=early_stopping))
    return Predictor(model, threads, missing)


def load_model(path, *, threads=1, early_stopping=True):
    """Read JSON or UBJSON. Set early_stopping=False to score every tree."""
    data = Path(path).read_bytes()
    if data.startswith(b"{L"):
        from .._ubjson import loads

        doc = loads(data)
    else:
        doc = json.loads(data)
    return Predictor(
        xb.Booster(**xb.io.from_doc(doc, early_stopping=early_stopping)), threads
    )
