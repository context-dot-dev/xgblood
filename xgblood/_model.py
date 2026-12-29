"""Shared input checks and direct tree traversal for prediction fallbacks."""

import ctypes as c
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import model_io as io

_ext = "dylib" if sys.platform == "darwin" else "so"
_library = Path(__file__).resolve().with_name(f"libxgblood_inference.{_ext}")
if not _library.is_file():
    _library = _library.parent.parent / "build" / _library.name
_lib = c.CDLL(str(_library))
_slice = [c.c_void_p, c.c_size_t]
_lib.xgb_logit.argtypes = _slice
_lib.xgb_logit.restype = None
_lib.xgb_predict.argtypes = (
    _slice + [c.c_uint64] + _slice * 4 + [c.c_uint32] * 2 + _slice * 2
)
_lib.xgb_predict.restype = c.c_int32
_EMPTY = np.empty(0, dtype=np.float32)
_lib.blood_last_trap_msg.restype = c.c_char_p


def _slice_of(a):
    return a.ctypes.data, a.size


def _check(ok):
    if not ok:
        msg = _lib.blood_last_trap_msg() if _lib.blood_last_trap_code() else None
        raise RuntimeError(msg or "Blood rejected the model inputs")


def _column_names(x, expected=()):
    columns = (
        x.column_names
        if hasattr(type(x), "column_names")
        else getattr(x, "columns", None)
    )
    if columns is None:
        return expected
    if hasattr(
        columns, "levels"
    ):  # pandas MultiIndex uses space-separated labels in XGBoost.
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
            raise ValueError("Replace masked values with NaN before prediction")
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
    if (
        a.shape != (rows, width) and not (width == 1 and a.shape == (rows,))
    ) or not np.isfinite(a).all():
        raise ValueError("Invalid base_margin shape or values")
    return a


@dataclass(frozen=True, eq=False, slots=True)
class Booster:
    nodes: np.ndarray
    roots: np.ndarray
    base: np.ndarray
    objective: str
    n_features: int

    @property
    def feature_names(self):
        return (self.roots.dtype.metadata or {}).get("feature_names", ())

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
        if (
            not len(base)
            or bool(len(roots)) != bool(len(nodes))
            or len(roots) % len(base)
        ):
            raise ValueError("Invalid output dimension")
        for arr in nodes, roots, base:
            arr.flags.writeable = False

    def predict(
        self,
        x,
        *,
        output_margin=False,
        missing=None,
        base_margin=None,
    ):
        if type(x) is not np.ndarray:
            _column_names(x, self.feature_names)
        x = _matrix(x, missing)
        if x.shape[1] != self.n_features:
            raise ValueError("Incorrect number of features")
        initial = _margin(base_margin, len(x), len(self.base))
        masks = (self.nodes.dtype.metadata or {}).get("masks", _EMPTY)
        width = len(self.base)
        out = np.empty((len(x), width), dtype=np.float32)
        mode = int(output_margin)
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
        return out[:, 0] if width == 1 else out


def load_model(path):
    return Booster(**io.load(path))
