"""Expose the Blood engine to XGBoost's Python ctypes front end without loading libxgboost."""

import ast
import ctypes as c
import json
import socket
import threading
import warnings
from collections import deque
from dataclasses import dataclass, field, replace
from types import SimpleNamespace

import numpy as np

from . import _INTERACTION_ERROR, Booster, _lib, _matrix, model_io, train
from .bridge_collective import CollectiveMixin
from .bridge_io import IOMixin, initialize_empty
from .bridge_linear import Linear, linear_update
from .bridge_matrix import MatrixMixin
from .bridge_metrics import MetricsMixin
from .bridge_update import update_trees
from .bridge_vector import Vector, append_scalar, vector_update
from .dropout import dart_step


@dataclass
class Record:
    model: Booster | Vector | Linear | None = None
    params: dict = field(default_factory=dict)
    attrs: dict = field(default_factory=dict)
    n_features: int = 0
    names: list | None = None
    types: list | None = None
    categories: list | None = None
    cache: object | None = None

    @property
    def rounds(self):
        if self.model is None:
            return 0
        if isinstance(self.model, (Linear, Vector)):
            return self.model.rounds
        parallel = (self.model.roots.dtype.metadata or {}).get("parallel", 1)
        return len(self.model.roots) // (len(self.model.base) * parallel)


class State(threading.local):
    def __init__(self):
        self.config = dict(nthread=0, verbosity=1, use_rmm=False, use_cuda_async_pool=False)
        self.error = b""
        self.outputs = deque(maxlen=16)


class API(CollectiveMixin, MatrixMixin, IOMixin, MetricsMixin):
    path = _lib._name

    def __init__(self):
        self.state = State()
        self.handles = {}

    def __getattribute__(self, name):
        if not name.startswith("XG"):
            return object.__getattribute__(self, name)

        def dispatch(*args):
            try:
                fn = object.__getattribute__(self, name)
                result = fn(*args)
                return 0 if result is None else result
            except Exception as exc:
                self.state.error = f"{name}: {exc}".encode()
                return -1

        return dispatch

    @staticmethod
    def number(arg):
        return getattr(arg, "value", arg)

    @staticmethod
    def text(arg):
        value = getattr(arg, "value", arg)
        return value.decode() if isinstance(value, bytes) else value or ""

    @staticmethod
    def write(out, value, ctype):
        c.cast(out, c.POINTER(ctype))[0] = value

    def keep(self, obj):
        self.state.outputs.append(obj)
        return obj

    def register(self, obj, out):
        self.handles[id(obj)] = obj
        self.write(out, id(obj), c.c_void_p)

    def get(self, handle):
        return self.handles[self.number(handle)]

    def free(self, handle):
        self.handles.pop(self.number(handle), None)

    def strings(self, length, out, names):
        data = self.keep((c.c_char_p * len(names))(*(n.encode() for n in names)))
        self.write(length, len(names), c.c_uint64)
        self.write(out, c.cast(data, c.POINTER(c.c_char_p)), c.POINTER(c.c_char_p))

    def buffer(self, length, out, data):
        self.write(length, len(data), c.c_uint64)
        self.write(out, self.keep(data), c.c_char_p)

    def array(self, arg):
        spec = arg.copy() if isinstance(arg, dict) else json.loads(self.text(arg))
        if isinstance(spec, list):
            if len(spec) != 1:
                raise ValueError("Expected a single array")
            spec = spec[0]
        spec["data"] = tuple(spec["data"])
        spec["shape"] = tuple(spec["shape"])
        if spec.get("strides") is not None:
            spec["strides"] = tuple(spec["strides"])
        spec.pop("descr", None)
        if not spec["data"][0] and not np.prod(spec["shape"]):
            return np.empty(spec["shape"], dtype=spec["typestr"])
        return np.asarray(SimpleNamespace(__array_interface__=spec))

    def dense(self, data, config):
        a = self.array(data)
        if a.dtype.kind not in "biuf":
            raise ValueError("Unsupported data type")
        if a.ndim == 1:
            a = a.reshape(-1, 1)
        return _matrix(a, json.loads(self.text(config)).get("missing")).copy()

    def csr(self, ptr, index, value, cols, config):
        from scipy.sparse import csr_matrix

        p = self.array(ptr)
        a = csr_matrix((self.array(value), self.array(index), p), shape=(len(p) - 1, self.number(cols)))
        return _matrix(a, json.loads(self.text(config)).get("missing"))

    def XGBGetLastError(self):
        return self.state.error

    def XGBuildInfo(self, out):
        info = dict(
            USE_CUDA=False,
            USE_DLOPEN_NCCL=False,
            USE_NCCL=False,
            USE_OPENMP=False,
            USE_RMM=False,
            USE_THREADPOOL=False,
            DEBUG=False,
            engine="Blood",
        )
        self.write(out, self.keep(json.dumps(info).encode()), c.c_char_p)

    def XGBGetGlobalConfig(self, out):
        self.write(out, self.keep(json.dumps(self.state.config).encode()), c.c_char_p)

    def XGBSetGlobalConfig(self, data):
        new = json.loads(self.text(data))
        if unknown := new.keys() - self.state.config.keys():
            raise ValueError(f"Unknown global parameters: {unknown}")
        if new.get("verbosity", 1) not in range(4):
            raise ValueError("verbosity must be between 0 and 3")
        self.state.config.update(new)

    def XGCommunicatorGetProcessorName(self, out):
        self.write(out, self.keep(socket.gethostname().encode()), c.c_char_p)

    def XGBoosterCreate(self, cache, count, out):
        matrix = self.get(cache[0]) if self.number(count) else None
        self.register(Record(n_features=matrix.x.shape[1] if matrix else 0, cache=matrix), out)

    def XGBoosterFree(self, handle):
        self.free(handle)

    def XGBoosterReset(self, handle):
        r = self.get(handle)
        if r.model is None and r.cache is not None:
            initialize_empty(r)
        r.cache = None

    def XGBoosterSetParams(self, handle, data):
        params = self.get(handle).params
        aliases = {
            "random_state": "seed",
            "eta": "learning_rate",
            "alpha": "reg_alpha",
            "lambda": "reg_lambda",
            "min_split_loss": "gamma",
        }
        for key, value in json.loads(self.text(data))["params"]:
            if key == "eval_metric":
                metrics = params.setdefault(key, [])
                if value not in metrics:
                    metrics.append(value)
                continue
            try:
                value = ast.literal_eval(value)
            except (ValueError, SyntaxError):
                pass
            if key == "tree_method" and value not in ("hist", "exact", "approx", "auto"):
                raise ValueError("Invalid Input: " + str(value))
            if key == "updater" and value:
                warnings.warn(
                    "You have manually specified the `updater` parameter. The `tree_method` "
                    "parameter will be ignored.",
                    UserWarning,
                )
            params[aliases.get(key, key)] = value

    def XGBoosterGetNumFeature(self, handle, out):
        self.write(out, self.get(handle).n_features, c.c_uint64)

    def XGBoosterBoostedRounds(self, handle, out):
        self.write(out, self.get(handle).rounds, c.c_int)

    def _update(self, handle, matrix, callback=None):
        r = self.get(handle)
        m = self.get(matrix)
        if self.XGCommunicatorGetWorldSize() > 1:
            if r.params.get("tree_method") == "exact":
                raise ValueError("The exact tree method is not supported for distributed training")
            if callback:
                gradients, hessians = callback()
                n = len(m.x)
                g = gradients.reshape(n, -1) if n else gradients
                h = hessians.reshape(n, -1) if n else hessians
                m = replace(m, info=dict(m.info, grad=g, hess=h))
            m = self.gather_matrix(m)
            if callback:
                grad, hess = m.info.pop("grad"), m.info.pop("hess")

                def callback(*_):
                    return grad.ravel(), hess.ravel()

        p = r.params
        device = str(p.get("device", "cpu"))
        if device.split(":")[0] in ("cuda", "gpu") and (
            ":" not in device or device.partition(":")[2].isdigit()
        ):
            warnings.warn("XGBoost is not compiled with CUDA support. Setting device to CPU.", UserWarning)
            p["device"] = "cpu"
        elif device != "cpu":
            raise ValueError(f"Invalid device ordinal: {device}")
        if (
            m.types
            and "c" in m.types
            and (p.get("tree_method") == "exact" or p.get("booster") == "gblinear")
        ):
            raise ValueError("Exact trees and gblinear do not support categorical features.")
        if p.get("process_type") == "update":
            return update_trees(r, m, self.recode(m.x, m.categories, r.categories), callback)
        if p.get("booster") == "gblinear" or isinstance(r.model, Linear):
            return linear_update(r, m, callback)
        if p.get("booster", "gbtree") not in ("gbtree", "dart"):
            raise ValueError("Only CPU gbtree training is available")
        if m.quantile and p.get("tree_method", "auto") not in ("auto", "hist"):
            raise ValueError("Only the `hist` tree method is supported")
        if p.get("multi_projection_ratio", 1) != 1 and p.get("multi_strategy") != "multi_output_tree":
            raise ValueError("multi_projection_ratio requires multi_strategy=multi_output_tree")
        if isinstance(r.model, Vector) or (
            p.get("multi_strategy") == "multi_output_tree"
            and (
                p.get("num_class", 0) > 1
                or p.get("num_target", 0) > 1
                or m.info.get("label", np.empty(0)).size > len(m.x)
                or p.get("objective") in ("reg:normal", "reg:quantileerror", "reg:expectileerror")
            )
        ):
            if r.model is None:
                r.categories = m.categories
            elif isinstance(r.model, Booster):
                previous = r.model
                doc = model_io.to_doc(
                    previous.nodes, previous.roots, previous.base, previous.objective, previous.n_features
                )
                r.model = Vector.load(doc["learner"])
                if previous.rng_state is not None:
                    r.model.rng_state = previous.rng_state + bytes(4)
            if m.types and "c" in m.types:
                m = replace(m, x=self.recode(m.x, m.categories, r.categories))

            def vector_step(previous):
                if previous is not None and p.get("multi_strategy") == "one_output_per_tree":
                    if callback:
                        raise ValueError("Custom objectives with mixed topology are unsupported")
                    return append_scalar(previous, m, p)
                record = Record(model=previous, params=p)
                vector_update(record, m, callback)
                return record.model

            dropout = any(p.get(k, 0) for k in ("one_drop", "rate_drop", "skip_drop")) or getattr(
                r, "dart_weights", None
            )
            r.model = dart_step(r, vector_step) if dropout else vector_step(r.model)
            r.n_features = r.model.n_features
            return
        if r.model is None:
            r.categories = m.categories
            y = m.info.get("label")
            if y is not None and y.size and "base_score" not in p:
                if p.get("objective") in (
                    "reg:tweedie",
                    "count:poisson",
                    "binary:logistic",
                    "reg:logistic",
                ) and np.all(y == y.flat[0]):
                    r.response_intercept = [float(y.flat[0])] * max(1, y.size // len(m.x))
        fields = (
            "tree_method",
            "grow_policy",
            "max_depth",
            "objective",
            "max_bin",
            "learning_rate",
            "reg_lambda",
            "reg_alpha",
            "gamma",
            "min_child_weight",
            "max_delta_step",
            "scale_pos_weight",
            "huber_slope",
            "tweedie_variance_power",
            "quantile_alpha",
            "expectile_alpha",
            "monotone_constraints",
            "interaction_constraints",
            "max_leaves",
            "max_cat_to_onehot",
            "max_cat_threshold",
            "subsample",
            "colsample_bytree",
            "colsample_bylevel",
            "colsample_bynode",
            "num_parallel_tree",
            "seed",
            "seed_per_iteration",
            "sampling_method",
        )
        kwargs = {k: p[k] for k in fields if k in p}
        kwargs["feature_weights"] = m.info.get("feature_weights")
        if p.get("num_class", 0) > 1:
            kwargs["num_class"] = int(p["num_class"])
            kwargs.setdefault("objective", "multi:softmax")
        if kwargs.get("objective") != "reg:quantileerror":
            kwargs.pop("quantile_alpha", None)
        if kwargs.get("objective") != "reg:expectileerror":
            kwargs.pop("expectile_alpha", None)
        if isinstance(kwargs.get("quantile_alpha"), list) and len(kwargs["quantile_alpha"]) == 1:
            kwargs["quantile_alpha"] = kwargs["quantile_alpha"][0]
        if r.model is None or callback:
            kwargs["base_score"] = p.get("base_score", 0.5 if callback else None)
        if callback and "num_class" not in kwargs:
            kwargs["objective"] = "reg:squarederror"
        if r.model is None and p.get("validate_parameters", True):
            known = set(fields) | set(
                "updater objective booster verbosity nthread num_class num_target device base_score eval_metric disable_default_eval_metric validate_parameters multi_strategy multi_projection_ratio grow_policy process_type sampling_method max_cached_hist_node refresh_leaf rate_drop skip_drop one_drop sample_type normalize_type seed_per_iteration n_jobs random_state".split()
            )
            unused = [k for k in p if k not in known and not k.startswith(("lambdarank_", "ndcg_", "aft_"))]
            if unused:
                warnings.warn(f"Parameters {unused} are not used.", UserWarning)
        if m.quantile and m.max_bin != p.get("max_bin", 256):
            raise ValueError("Inconsistent max_bin between QuantileDMatrix and Booster")
        m.max_bin = p.get("max_bin", 256)
        r.n_features = m.x.shape[1]
        if p.get("objective", "").startswith("rank:"):
            kwargs.update(
                {k: v for k, v in p.items() if k.startswith("lambdarank_") or k == "ndcg_exp_gain"}
            )
            if "group_ptr" in m.info:
                kwargs["group"] = np.diff(m.info["group_ptr"])
        if p.get("objective") == "survival:aft":
            kwargs.update({k: v for k, v in p.items() if k.startswith("aft_loss_")})
            for key in ("label_lower_bound", "label_upper_bound"):
                kwargs[key] = m.info[key]
        if "group_ptr" in m.info and m.info.get("weight", np.empty(0)).size not in (
            0,
            len(m.info["group_ptr"]) - 1,
        ):
            raise ValueError("Size of weights must be equal to the number of query groups")
        x = self.recode(m.x, m.categories, r.categories)
        if len(x) == 0:
            warnings.warn("Empty dataset at worker", UserWarning)
        if len(x) and "label" not in m.info and kwargs.get("objective") != "survival:aft" and not callback:
            raise ValueError("Training requires labels")

        def step(previous):
            return train(
                x,
                m.info.get("label"),
                feature_types=m.types,
                weight=m.info.get("weight"),
                base_margin=m.info.get("base_margin"),
                num_boost_round=1,
                xgb_model=previous,
                obj=callback,
                **kwargs,
            )

        dropout = any(p.get(k, 0) for k in ("one_drop", "rate_drop", "skip_drop")) or getattr(
            r, "dart_weights", None
        )
        r.model = dart_step(r, step) if dropout else step(r.model)

    def XGBoosterUpdateOneIter(self, handle, iteration, matrix):
        self._update(handle, matrix)

    def XGBoosterTrainOneIter(self, handle, matrix, iteration, grad, hess):
        def custom(*_):
            curvature = self.array(hess).ravel()
            if not np.isfinite(curvature).all():
                raise ValueError("Invalid custom objective Hessians")
            return self.array(grad).ravel(), np.maximum(curvature, 0.0)

        self._update(handle, matrix, custom)

    def _predict(self, handle, x, config, proxy, shape, dims, result):
        r = self.get(handle)
        p = json.loads(self.text(config))
        mode = p["type"]
        strict = p.get("strict_shape", False)
        begin = p.get("iteration_begin", 0)
        end = p.get("iteration_end", 0) or r.rounds
        base = self.get(proxy).info.get("base_margin") if self.number(proxy) else None
        model = r.model
        if mode == 6 and begin:
            raise ValueError("Predict leaf does not support a nonzero first iteration")
        if not 0 <= begin <= end <= r.rounds:
            raise ValueError(f"Out of range for tree layers: {begin} to {end}")
        if mode == 5:
            raise ValueError(_INTERACTION_ERROR)
        if mode not in range(7):
            raise ValueError("Unsupported prediction type")
        groups = (
            len(model.base)
            if model
            else max(1, r.params.get("num_class", 1), r.params.get("num_target", 1))
        )
        if model is None and groups == 1 and self.number(proxy):
            info = self.get(proxy).info
            labels = info.get("label")
            if labels is not None and labels.ndim == 2:
                groups = labels.shape[1]
            if r.params.get("objective") == "reg:normal":
                groups = 2
        parallel = 1
        explain = mode in (2, 3, 4)
        interactions = mode == 4
        flags = (
            dict(pred_contribs=mode in (2, 3), pred_interactions=interactions, approx_contribs=mode == 3)
            if explain
            else {}
        )
        if model is None and mode == 6:
            parallel = r.params.get("num_parallel_tree", 1)
            out = np.empty((len(x), 0), dtype="f")
        elif model is None:
            score = r.params.get("base_score", 0.5)
            obj = r.params.get("objective", "reg:squarederror")
            start = (
                model_io._margin(np.full(groups, score, dtype="f"), obj) if mode == 1 or explain else score
            )
            out = (
                np.full((len(x), groups), start, dtype="f")
                if base is None
                else base.reshape(len(x), groups)
            )
            if explain:
                bias = out
                out = np.zeros((len(x), groups) + (x.shape[1] + 1,) * (2 if interactions else 1), dtype="f")
                if interactions:
                    out[:, :, -1, -1] = bias
                else:
                    out[:, :, -1] = bias
            if groups == 1 and not strict:
                out = out[:, 0]
        elif isinstance(model, Vector):
            if mode == 6 and strict:
                raise ValueError("Strict leaf shape is unsupported for vector leaf trees")
            parallel = model.parallel
            out = model.predict(
                x,
                output_margin=mode == 1,
                pred_leaf=mode == 6,
                base_margin=base,
                begin=begin,
                end=end,
                **flags,
            )
            if mode == 6:
                groups = 1
        elif isinstance(model, Linear):
            if begin:
                raise ValueError("Linear models do not support non-zero iteration begin")
            if interactions:
                out = np.zeros((len(x), groups, x.shape[1] + 1, x.shape[1] + 1), dtype="f")
                if groups == 1 and not strict:
                    out = out[:, 0]
            else:
                out = model.predict(
                    x, output_margin=mode == 1, pred_leaf=mode == 6, pred_contribs=explain, base_margin=base
                )
        else:
            parallel = (model.roots.dtype.metadata or {}).get("parallel", 1)
            if begin or end != r.rounds:
                lo = begin * groups * parallel
                hi = end * groups * parallel
                stop = int(model.roots[hi]) if hi < len(model.roots) else len(model.nodes)
                model = Booster(
                    model.nodes[:stop], model.roots[:hi], model.base, model.objective, model.n_features
                )
                if lo:
                    pos = int(model.roots[lo])
                    nodes = model.nodes[pos:].copy()
                    for field_name in ("left", "right"):
                        nodes[field_name][nodes[field_name] >= 0] -= pos
                    model = Booster(
                        nodes, model.roots[lo:] - pos, model.base, model.objective, model.n_features
                    )
            out = model.predict(x, output_margin=mode == 1, pred_leaf=mode == 6, base_margin=base, **flags)
        if strict:
            if mode == 6:
                out = out.reshape(len(x), end - begin, groups, parallel)
            elif mode in (2, 3):
                out = out.reshape(len(x), groups, x.shape[1] + 1)
            elif interactions:
                out = out.reshape(len(x), groups, x.shape[1] + 1, x.shape[1] + 1)
            elif out.ndim == 1:
                out = out[:, None]
        out = self.keep(np.ascontiguousarray(out, dtype="f"))
        sizes = self.keep(np.array(out.shape, dtype=np.uint64))
        self.write(shape, sizes.ctypes.data, c.c_void_p)
        self.write(dims, out.ndim, c.c_uint64)
        self.write(result, out.ctypes.data, c.c_void_p)

    def XGBoosterPredictFromDMatrix(self, h, m, config, *out):
        data = self.get(m)
        x = self.recode(data.x, data.categories, self.get(h).categories)
        cols = self.get(h).n_features
        if x.shape[1] < cols:
            x = np.pad(x, ((0, 0), (0, cols - x.shape[1])), constant_values=np.nan)
        self._predict(h, x, config, m, *out)

    def XGBoosterPredictFromDense(self, h, x, config, *out):
        self._predict(h, self.dense(x, config), config, *out)

    def XGBoosterPredictFromColumnar(self, h, x, config, *out):
        matrix, categories = self._columnar(x, config)
        self._predict(h, self.recode(matrix, categories, self.get(h).categories), config, *out)

    def XGBoosterPredictFromCSR(self, h, ptr, indices, data, ncols, config, *out):
        self._predict(h, self.csr(ptr, indices, data, ncols, config), config, *out)
