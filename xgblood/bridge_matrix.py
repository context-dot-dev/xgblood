"""CPU DMatrix ownership and array-interface adapters for the Python front end."""

import ctypes as c
import json
import struct
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import parse_qsl

import numpy as np


@dataclass
class Matrix:
    x: np.ndarray
    info: dict = field(default_factory=dict)
    names: list | None = None
    types: list | None = None
    max_bin: int | None = None
    ref: "Matrix | None" = None
    quantile: bool = False
    missing: float = np.nan
    categories: list | None = None
    cuts: tuple | None = None
    row_ptr: np.ndarray | None = None


def _set_info(m, key, data):
    n = len(m.x)
    if key in ("group", "qid"):
        values = data.astype(np.uint32).ravel()
        if key == "group":
            ptr = np.r_[0, np.cumsum(values, dtype=np.uint64)]
        else:
            if (values[1:] < values[:-1]).any():
                raise ValueError("qid must be sorted in non-decreasing order")
            ptr = np.r_[0, np.where(values[1:] != values[:-1])[0] + 1, len(values)]
        m.info["group_ptr"] = ptr.astype(np.uint32)
        return
    if key not in (
        "label",
        "weight",
        "base_margin",
        "label_lower_bound",
        "label_upper_bound",
        "feature_weights",
    ):
        raise ValueError(f"Unknown key for MetaInfo: {key}")
    a = np.array(data, dtype=np.float32, order="C", copy=True)
    if key == "label" and not np.isfinite(a).all():
        raise ValueError("Label contains NaN, infinity or a value too large.")
    if key in ("weight", "feature_weights") and (not np.isfinite(a).all() or (a < 0).any()):
        raise ValueError("Weights must be positive values.")
    if key in ("label", "base_margin") and n and a.size:
        if a.size % n:
            raise ValueError(f"Invalid size for `{key}`: {a.size} vs. {n}")
        a = a.reshape(n, -1)
    if a.ndim < 2 or a.shape[1] == 1 or not a.size:
        a = a.reshape(-1)
    m.info[key] = a


def _cuts(m):
    from . import _lib, _slice_of

    if m.cuts is not None:
        return m.cuts
    source = m.ref if m.ref is not None else m
    cols = source.x.shape[1]
    if m.max_bin is None:
        raise ValueError(
            "The quantile cut hasn't been generated yet. Quantile cut is generated during training."
        )
    weights = source.info.get("weight", np.empty(0, np.float32))
    if weights.size and "group_ptr" in source.info and weights.size != len(source.x):
        weights = np.repeat(weights, np.diff(source.info["group_ptr"]).astype(np.intp))
    if weights.size not in (0, len(source.x)):
        raise ValueError("Size of weights must equal to number of rows")
    bins = np.empty(source.x.shape, np.uint32)
    offsets = np.empty(cols + 1, np.uint64)
    cuts = np.empty(cols * min(m.max_bin, max(1, len(source.x))), np.float32)
    fn = _lib.xgb_cuts
    fn.argtypes = [c.c_void_p, c.c_size_t, c.c_uint64, c.c_uint64] + [c.c_void_p, c.c_size_t] * 4
    fn.restype = c.c_uint64
    count = fn(
        *_slice_of(source.x),
        cols,
        m.max_bin,
        *_slice_of(weights),
        *_slice_of(bins),
        *_slice_of(offsets),
        *_slice_of(cuts),
    )
    if not count:
        raise ValueError("Unable to calculate quantile cuts")
    return offsets, cuts[:count]


class MatrixMixin:
    def _register_matrix(self, matrix, out):
        if self.XGCommunicatorGetWorldSize() > 1:
            # Spark can supply a (0, 0) shard but checks num_col before the first update.
            width = matrix.x.shape[1]
            columns = len(matrix.cuts[0]) - 1 if matrix.quantile else self.max_columns(width)
            if columns > width:
                data = np.full((len(matrix.x), columns), np.nan, dtype=np.float32)
                data[:, :width] = matrix.x
                matrix.x = data
        self.register(matrix, out)

    def XGDMatrixFree(self, handle):
        self.free(handle)

    def _matrix_dense(self, data, config):
        array = self.array(data)
        if array.dtype.kind not in "iufb":
            raise ValueError("Unsupported input data type")
        if array.ndim == 2 and array.shape[1] == 0:
            return np.empty(array.shape, dtype=np.float32)
        try:
            return self.dense(data, config)
        except ValueError:
            if np.isinf(array).any():
                raise ValueError("Input data contains `inf` or a value too large") from None
            raise

    def _matrix_csr(self, ptr, indices, values, cols, config):
        if self.number(cols) == 0:
            return np.empty((len(self.array(ptr)) - 1, 0), np.float32)
        return self.csr(ptr, indices, values, cols, config)

    def XGDMatrixCreateFromMat(self, values, rows, cols, missing, out, nthread=None):
        ptr = c.cast(values, c.POINTER(c.c_float))
        shape = self.number(rows), self.number(cols)
        x = np.ctypeslib.as_array(ptr, shape).copy()
        x[x == self.number(missing)] = np.nan
        if np.isinf(x).any():
            raise ValueError("Input data contains `inf` or a value too large")
        self._register_matrix(Matrix(x), out)

    XGDMatrixCreateFromMat_omp = XGDMatrixCreateFromMat

    def XGDMatrixCreateFromDense(self, data, config, out):
        self._register_matrix(Matrix(self._matrix_dense(data, config)), out)

    def XGDMatrixCreateFromCSR(self, ptr, indices, values, cols, config, out):
        self._register_matrix(Matrix(self._matrix_csr(ptr, indices, values, cols, config)), out)

    def XGDMatrixCreateFromCSC(self, ptr, indices, values, rows, config, out):
        self._register_matrix(Matrix(self._matrix_csr(ptr, indices, values, rows, config).T.copy()), out)

    def _columnar(self, data, config):
        columns = json.loads(self.text(data))
        ref = None
        if isinstance(columns, dict):
            if columns.get("ref_categories") is not None:
                ref = self.get(columns["ref_categories"])
            columns = columns["columns"]
        arrays = []
        categories = [None] * len(columns)
        for index, col in enumerate(columns):
            if isinstance(col, list):
                names, col = col
                if "offsets" in names:
                    offsets = self.array(names["offsets"])
                    chars = self.array(names["values"]).tobytes()
                    # Object arrays preserve trailing NULs in category names.
                    categories[index] = np.array(
                        [chars[a:b].decode() for a, b in zip(offsets, offsets[1:])], dtype=object
                    )
                else:
                    categories[index] = self.array(names).copy()
                    if categories[index].dtype.kind == "f":
                        raise ValueError("Category index has floating point dtype")
            mask = col.pop("mask", None)
            values = self.array(col).astype(np.float32).reshape(-1)
            if mask:
                size = (len(values) + 7) // 8
                bits = np.ctypeslib.as_array((c.c_uint8 * size).from_address(mask["data"][0]))
                values[np.unpackbits(bits, bitorder="little")[: len(values)] == 0] = np.nan
            arrays.append(values)
        x = np.column_stack(arrays)
        missing = json.loads(self.text(config)).get("missing", np.nan)
        x[x == missing] = np.nan
        if np.isinf(x).any():
            raise ValueError("Input data contains `inf` or a value too large")
        if not any(a is not None for a in categories):
            categories = None
        if ref is not None:
            return self.recode(x, categories, ref), ref
        return x, categories

    @staticmethod
    def recode(x, categories, ref):
        if not ref or not categories or ref is categories:
            return x
        result = x
        for index, (seen, expected) in enumerate(zip(categories, ref, strict=True)):
            if (seen is None) != (expected is None):
                raise ValueError("The data type doesn't match the training data")
            if seen is None:
                continue
            if (
                seen.dtype.kind != expected.dtype.kind
                or seen.dtype.kind != "U"
                and seen.dtype != expected.dtype
            ):
                raise ValueError("Category index type must match between the training and test set")
            if np.array_equal(seen, expected):
                continue
            if result is x:
                result = x.copy()
            lookup = {key: i for i, key in enumerate(expected)}
            remap = np.array([lookup.get(key, np.nan) for key in seen], dtype=np.float32)
            observed = ~np.isnan(x[:, index])
            mapped = remap[x[observed, index].astype(np.intp)]
            if np.isnan(mapped).any():
                raise ValueError("Found a category not in the training data")
            result[observed, index] = mapped
        return result

    def columnar(self, data, config):
        return self._columnar(data, config)[0]

    def XGDMatrixCreateFromColumnar(self, data, config, out):
        x, categories = self._columnar(data, config)
        self._register_matrix(Matrix(x, categories=categories), out)

    def XGDMatrixNumRow(self, handle, out):
        self.write(out, len(self.get(handle).x), c.c_uint64)

    def XGDMatrixNumCol(self, handle, out):
        self.write(out, self.get(handle).x.shape[1], c.c_uint64)

    def XGDMatrixNumNonMissing(self, handle, out):
        x = self.get(handle).x
        ptr = self.get(handle).row_ptr
        count = int(ptr[-1]) if ptr is not None else x.size - np.count_nonzero(np.isnan(x))
        self.write(out, count, c.c_uint64)

    def XGDMatrixDataSplitMode(self, handle, out):
        self.write(out, 0, c.c_uint64)

    def XGDMatrixSetStrFeatureInfo(self, handle, key, values, count):
        m = self.get(handle)
        names = [self.text(values[i]) for i in range(self.number(count))]
        if self.text(key) == "feature_name":
            m.names = names or None
        elif self.text(key) == "feature_type":
            if any(v not in ("i", "q", "int", "float", "c") for v in names):
                raise ValueError("All feature_types must be one of {int, float, i, q, c}.")
            m.types = names or None
        else:
            raise ValueError("Unknown feature metadata")

    def XGDMatrixGetStrFeatureInfo(self, handle, key, length, out):
        m = self.get(handle)
        values = m.names if self.text(key) == "feature_name" else m.types
        self.strings(length, out, values or [])

    def XGDMatrixSetInfoFromInterface(self, handle, key, data):
        _set_info(self.get(handle), self.text(key), self.array(data))

    def XGDMatrixSetDenseInfo(self, handle, key, data, size, kind):
        types = {1: c.c_float, 2: c.c_double, 3: c.c_uint32, 4: c.c_uint64}
        if self.number(kind) not in types:
            raise ValueError("Invalid metadata type")
        a = c.cast(data, c.POINTER(types[self.number(kind)]))
        _set_info(self.get(handle), self.text(key), np.ctypeslib.as_array(a, (self.number(size),)))

    def XGDMatrixSetFloatInfo(self, handle, key, data, size):
        MatrixMixin.XGDMatrixSetDenseInfo(self, handle, key, data, size, 1)

    def XGDMatrixSetUIntInfo(self, handle, key, data, size):
        MatrixMixin.XGDMatrixSetDenseInfo(self, handle, key, data, size, 3)

    def XGDMatrixGetFloatInfo(self, handle, key, length, out):
        a = self._metadata(handle, key)
        if a.dtype != np.float32:
            raise ValueError("Invalid dtype for the requested field")
        self.write(length, a.size, c.c_uint64)
        self.write(out, self.keep(a).ctypes.data, c.c_void_p)

    def XGDMatrixGetUIntInfo(self, handle, key, length, out):
        a = self._metadata(handle, key)
        if a.dtype != np.uint32:
            raise ValueError("Invalid dtype for the requested field")
        self.write(length, a.size, c.c_uint64)
        self.write(out, self.keep(a).ctypes.data, c.c_void_p)

    def _array_output(self, out, a):
        buf = json.dumps(a.__array_interface__).encode()
        self.keep((a, buf))
        self.write(out, buf, c.c_char_p)

    def _metadata(self, handle, key):
        name = self.text(key)
        if name == "qid":
            raise ValueError("Retrieving `qid` is not supported; use `group_ptr` instead.")
        if name not in (
            "label",
            "weight",
            "base_margin",
            "label_lower_bound",
            "label_upper_bound",
            "feature_weights",
            "group_ptr",
        ):
            raise ValueError(f"Unknown field name: {name}")
        dtype = np.uint32 if name == "group_ptr" else np.float32
        return self.get(handle).info.get(name, np.empty(0, dtype))

    def XGDMatrixGetInfoRef(self, handle, key, out):
        self._array_output(out, self._metadata(handle, key))

    def XGDMatrixGetDataAsCSR(self, handle, config, ptr, indices, values):
        m = self.get(handle)
        x = m.x
        mask = ~np.isnan(x)
        rows, cols = np.nonzero(mask)
        indptr = np.ctypeslib.as_array(ptr, (len(x) + 1,))
        indptr[0] = 0
        indptr[1:] = m.row_ptr[1:] if m.row_ptr is not None else np.cumsum(mask.sum(axis=1))
        np.ctypeslib.as_array(indices, (len(rows),))[:] = cols
        data = np.ctypeslib.as_array(values, (len(rows),))
        if m.quantile:
            offsets, cuts = _cuts(m)
            x = x.copy()
            for j in range(x.shape[1]):
                if m.types and m.types[j] == "c":
                    continue
                limits = cuts[offsets[j] : offsets[j + 1]]
                idx = np.searchsorted(limits[:-1], x[:, j], side="right")
                first = np.nextafter(limits[0], np.float32(-np.inf))
                x[:, j] = np.r_[first, limits[:-1]][idx]
        data[:] = x[mask]

    def XGDMatrixGetQuantileCut(self, handle, config, ptr, values):
        m = self.get(handle)
        source = m.ref or m
        offsets, cuts = _cuts(m)
        columns = []
        for j in range(len(offsets) - 1):
            if source.types and source.types[j] == "c":
                col = source.x[:, j]
                observed = col[~np.isnan(col)]
                if (
                    (observed < 0).any()
                    or (observed >= 2**24).any()
                    or (observed != np.floor(observed)).any()
                ):
                    raise ValueError("Invalid categorical value")
                columns.append(np.arange(int(observed.max(initial=0)) + 1, dtype=np.float32))
            else:
                columns.append(np.r_[np.float32(-np.inf), cuts[offsets[j] : offsets[j + 1]]])
        self._array_output(ptr, np.cumsum([0] + [len(col) for col in columns], dtype=np.uint64))
        self._array_output(values, np.concatenate(columns))

    def XGDMatrixSliceDMatrixEx(self, handle, indexes, count, out, allow_groups):
        m = self.get(handle)
        if m.quantile:
            raise ValueError("Slicing QuantileDMatrix is not supported")
        grouped = "group_ptr" in m.info
        if grouped and not self.number(allow_groups):
            raise ValueError("slice does not support group structure")
        rows = np.ctypeslib.as_array(indexes, (self.number(count),))
        if np.any(rows < 0) or np.any(rows >= len(m.x)):
            raise ValueError("Row index out of range")
        info = {
            k: a.copy() if k == "feature_weights" or not a.size else a[rows]
            for k, a in m.info.items()
            if not grouped or k not in ("group_ptr", "weight")
        }
        self.register(Matrix(m.x[rows], info, m.names, m.types, categories=m.categories), out)

    def XGDMatrixSliceDMatrix(self, handle, indexes, count, out):
        MatrixMixin.XGDMatrixSliceDMatrixEx(self, handle, indexes, count, out, 0)

    def XGProxyDMatrixCreate(self, out):
        self.register(Matrix(np.empty((0, 0), np.float32)), out)

    def XGProxyDMatrixSetDataDense(self, handle, data):
        m = self.get(handle)
        m.x = self._matrix_dense(data, json.dumps({"missing": m.missing}).encode())

    def XGProxyDMatrixSetDataColumnar(self, handle, data):
        m = self.get(handle)
        m.x, m.categories = self._columnar(data, json.dumps({"missing": m.missing}).encode())

    def XGProxyDMatrixSetDataCSR(self, handle, ptr, indices, values, cols):
        m = self.get(handle)
        m.x = self._matrix_csr(ptr, indices, values, cols, json.dumps({"missing": m.missing}).encode())

    def _batches(self, it, proxy, reset, next_batch, config, out, quantile=False, ref=None):
        p = self.get(proxy)
        args = json.loads(self.text(config))
        p.missing = args.get("missing", np.nan)

        def frames():
            reset(it)
            while True:
                p.info = {}
                p.names = p.types = p.categories = None
                if not next_batch(it):
                    break
                yield p

        # CPU quantile iterators supply shape, sketch, row index and column data separately.
        shapes = [b.x.shape for b in frames()] if quantile else []
        batches = []
        for p in frames():
            if batches:
                first = batches[0]
                if p.x.shape[1] != first.x.shape[1]:
                    raise ValueError("Inconsistent number of features.")
                if p.types != first.types:
                    if quantile:
                        raise ValueError("Inconsistent number of categories between batches")
                    raise ValueError("Inconsistent feature types between batches")
                if p.categories and (
                    not first.categories
                    or any(not np.array_equal(a, b) for a, b in zip(p.categories, first.categories))
                ):
                    raise ValueError("Inconsistent categories between batches")
                if p.info.keys() != first.info.keys():
                    raise ValueError("Inconsistent metadata between batches")
            batches.append(Matrix(p.x, p.info, p.names, p.types, categories=p.categories))
        if not batches:
            raise ValueError("Must have at least 1 batch")
        m = batches[0]
        if len(batches) > 1:
            m.x = np.concatenate([b.x for b in batches])
            for key in m.info:
                if key == "group_ptr":
                    _set_info(m, "group", np.concatenate([np.diff(b.info[key]) for b in batches]))
                elif key != "feature_weights":
                    m.info[key] = np.concatenate([b.info[key] for b in batches])
        if quantile:
            m.quantile = True
            m.max_bin = args.get("max_bin", 256)
            if m.max_bin is None:
                m.max_bin = 256
            if m.max_bin < 2:
                raise ValueError("max_bin must be at least 2")
            if not ref and "weight" in m.info:
                expected = len(m.info["group_ptr"]) - 1 if "group_ptr" in m.info else len(m.x)
                if m.info["weight"].size not in (0, expected):
                    raise ValueError(
                        "Weight count must be equal to the number of query groups"
                        if "group_ptr" in m.info
                        else "Incorrect size of sample weight"
                    )
            if ref:
                m.ref = self.get(ref)
                if m.ref.x.shape[1] != m.x.shape[1] and not (
                    self.XGCommunicatorGetWorldSize() > 1 and (not m.x.size or not m.ref.x.size)
                ):
                    raise ValueError("Inconsistent number of features.")
                if m.ref.max_bin is not None and m.ref.max_bin != m.max_bin:
                    raise ValueError("Inconsistent max_bin with reference DMatrix")
            if self.XGCommunicatorGetWorldSize() > 1:
                # Dask can give a worker a (0, 0) shard. Use the global sketch for all workers.
                source = self.gather_matrix(m.ref if m.ref is not None else m)
                source.max_bin = m.max_bin
                m.cuts = _cuts(source)
            else:
                m.cuts = _cuts(m)
            counts = np.empty(len(m.x) + 1, np.uint64)
            counts[0] = 0
            start = 0
            for shape, block in zip(shapes, frames(), strict=True):
                if shape != block.x.shape:
                    raise ValueError("Inconsistent data shape between iterator passes")
                end = start + shape[0]
                counts[start + 1 : end + 1] = np.sum(~np.isnan(block.x), axis=1)
                start = end
            if start != len(m.x):
                raise ValueError("Inconsistent row count between iterator passes")
            m.row_ptr = np.cumsum(counts)
            start = 0
            for shape, block in zip(shapes, frames(), strict=True):
                end = start + shape[0]
                if shape != block.x.shape or not np.array_equal(
                    np.sum(~np.isnan(block.x), axis=1), counts[start + 1 : end + 1]
                ):
                    raise ValueError("Inconsistent data between iterator passes")
                m.x[start:end] = block.x
                start = end
            reset(it)
        self._register_matrix(m, out)

    def XGDMatrixCreateFromCallback(self, it, proxy, reset, next_batch, config, out):
        self._batches(it, proxy, reset, next_batch, config, out)

    def XGQuantileDMatrixCreateFromCallback(self, it, proxy, ref, reset, next_batch, config, out):
        self._batches(it, proxy, reset, next_batch, config, out, True, ref)

    XGExtMemQuantileDMatrixCreateFromCallback = XGQuantileDMatrixCreateFromCallback

    def _unsupported_matrix(self, *args):
        raise ValueError("Unsupported DMatrix input or category representation")

    XGDMatrixCreateFromDataIter = _unsupported_matrix
    XGProxyDMatrixSetDataCudaArrayInterface = XGProxyDMatrixSetDataCudaColumnar = _unsupported_matrix
    XGDMatrixCreateFromCudaColumnar = XGDMatrixCreateFromCudaArrayInterface = _unsupported_matrix

    def XGDMatrixGetCategories(self, handle, config, out):
        cats = self.get(handle).categories
        if cats:
            self.register(cats.copy(), out)
        else:
            self.write(out, None, c.c_void_p)

    def XGDMatrixGetCategoriesExportToArrow(self, handle, config, out, export):
        cats = self.get(handle).categories
        if not cats:
            self.write(out, None, c.c_void_p)
            self.write(export, None, c.c_char_p)
            return
        self.register(cats.copy(), out)
        columns, buffers = [], []
        for names in cats:
            if names is None:
                columns.append(None)
            elif names.dtype.kind in "OU":
                encoded = [v.encode() for v in names]
                offsets = np.cumsum([0] + list(map(len, encoded)), dtype=np.int32)
                chars = np.frombuffer(b"".join(encoded), np.uint8)
                buffers.extend((offsets, chars))
                columns.append(dict(offsets=offsets.__array_interface__, values=chars.__array_interface__))
            else:
                columns.append(names.__array_interface__)
        data = json.dumps(columns).encode()
        self.keep((buffers, data))
        self.write(export, data, c.c_char_p)

    def XGDMatrixSaveBinary(self, handle, path, silent):
        m = self.get(handle)
        if m.quantile:
            raise ValueError("Cannot save a quantile matrix as binary")
        _write_binary(m, Path(self.text(path)))

    def XGDMatrixCreateFromURI(self, config, out):
        uri = json.loads(self.text(config))["uri"]
        filename, _, query = uri.partition("#")[0].partition("?")
        path = Path(filename)
        args = dict(parse_qsl(query))
        fmt = args.get("format")
        if fmt == "csv":
            x = np.genfromtxt(path, delimiter=args.get("delimiter", ","), dtype=np.float32, ndmin=2)
            info = {}
            for attr in ("label", "weight"):
                if attr + "_column" in args:
                    info[attr] = x[:, int(args[attr + "_column"])].copy()
            columns = [int(args[k]) for k in ("label_column", "weight_column") if k in args]
            m = Matrix(np.ascontiguousarray(np.delete(x, columns, axis=1)), info)
        elif fmt == "libsvm":
            from sklearn.datasets import load_svmlight_file

            indexing = int(args.get("indexing_mode", 0))
            sparse, label, qid = load_svmlight_file(
                str(path),
                dtype=np.float32,
                query_id=True,
                zero_based="auto" if indexing < 0 else indexing == 0,
            )
            x = np.full(sparse.shape, np.nan, dtype=np.float32)
            x[np.repeat(np.arange(len(x)), np.diff(sparse.indptr)), sparse.indices] = sparse.data
            m = Matrix(x, {"label": label.astype(np.float32)})
            if qid.size:
                _set_info(m, "qid", qid)
        elif not fmt:
            m = _read_binary(path)
        else:
            raise ValueError("Unknown URI format")
        self._register_matrix(m, out)


_FIELDS = {
    "labels": "label",
    "group_ptr": "group_ptr",
    "weights": "weight",
    "base_margin": "base_margin",
    "labels_lower_bound": "label_lower_bound",
    "labels_upper_bound": "label_upper_bound",
    "feature_names": "names",
    "feature_types": "types",
    "feature_weights": "feature_weights",
}
_MAGIC = b"\x01\xab\xff\xffversion:"


def _write_binary(m, path):
    from .bridge_io import _cats, _ubj

    encoded = _cats(m.categories)
    encoded["sorted_idx"] = []
    categories = _ubj(encoded)
    present = ~np.isnan(m.x)
    rows, cols = m.x.shape
    indices = np.nonzero(present)[1]
    pairs = np.empty(len(indices), dtype=[("idx", "<u4"), ("val", "<f4")])
    pairs["idx"], pairs["val"] = indices, m.x[present]
    with path.open("wb") as f:

        def string(value):
            s = value.encode()
            f.write(struct.pack("<Q", len(s)) + s)

        f.write(_MAGIC + struct.pack("<IIIQ", 3, 5, 0, 13))
        for name, size in zip(("num_row", "num_col", "num_nonzero"), (rows, cols, len(indices))):
            string(name)
            f.write(struct.pack("<BBQ", 4, 1, size))
        for name, key in _FIELDS.items():
            string(name)
            if key in ("names", "types"):
                data = getattr(m, key) or []
                f.write(struct.pack("<BBQQQ", 5, 0, len(data), 1, len(data)))
                for value in data:
                    string(value)
            else:
                data = m.info.get(key, np.empty(0, np.float32))
                width = data.shape[1] if data.ndim == 2 else 1
                if not len(data) and key in ("base_margin", "label"):
                    width = 0
                f.write(
                    struct.pack("<BBQQQ", 3 if key == "group_ptr" else 1, 0, len(data), width, data.size)
                )
                f.write(data.tobytes())
        string("cats")
        f.write(struct.pack("<BBQQQ", 5, 0, len(categories), 1, len(categories)) + categories)
        f.write(struct.pack("<QQ", rows + 1, 0))
        f.write(np.cumsum(present.sum(axis=1), dtype="<u8").tobytes())
        f.write(struct.pack("<Q", len(pairs)))
        f.write(pairs.tobytes())


def _read_binary(path):
    from .bridge_io import _decode_cats, ubjson

    with path.open("rb") as f:

        def read(fmt):
            return struct.unpack(fmt, f.read(struct.calcsize(fmt)))

        def string():
            return f.read(read("<Q")[0]).decode()

        if f.read(len(_MAGIC)) != _MAGIC:
            raise ValueError("URI parameter 'format' is required for loading text data")
        major, minor, patch, fields = read("<IIIQ")
        if major != 3 or fields != 13:
            raise ValueError("Unsupported DMatrix binary version")
        sizes, info, meta = {}, {}, {}
        for _ in range(fields):
            name = string()
            kind, scalar = read("<BB")
            if scalar:
                sizes[name] = read("<Q")[0]
                continue
            n, width, size = read("<QQQ")
            if size != n * width:
                raise ValueError("Invalid metadata size")
            if name == "cats":
                meta["categories"] = _decode_cats(ubjson.loadb(f.read(size), no_bytes=True))
            elif kind == 5:
                meta[_FIELDS[name]] = [string() for _ in range(size)] or None
            elif size:
                data = np.frombuffer(f.read(4 * size), dtype="<u4" if kind == 3 else "<f4").copy()
                info[_FIELDS[name]] = data.reshape(n, width) if width > 1 else data
        ptr = np.frombuffer(f.read(read("<Q")[0] * 8), "<u8")
        entries = np.frombuffer(f.read(read("<Q")[0] * 8), dtype=[("idx", "<u4"), ("val", "<f4")])
        n, d = sizes["num_row"], sizes["num_col"]
        if len(ptr) != n + 1 or ptr[0] != 0 or ptr[-1] != len(entries) or (ptr[1:] < ptr[:-1]).any():
            raise ValueError("Invalid DMatrix row pointers")
        x = np.full((n, d), np.nan, np.float32)
        x[np.repeat(np.arange(n), np.diff(ptr).astype(np.intp)), entries["idx"]] = entries["val"]
        return Matrix(x, info, **meta)
