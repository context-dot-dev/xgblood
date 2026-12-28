"""Shared-topology tree marshalling for the Blood vector-leaf kernels."""

import ctypes as c
import json
from dataclasses import dataclass, field

import numpy as np

from . import (
    Booster,
    _category_masks,
    _check,
    _constraints,
    _lib,
    _losses,
    _margin,
    _matrix,
    _Params,
    _sampling,
    _slice,
    _slice_of,
)
from . import model_io as io


@dataclass
class Vector:
    nodes: np.ndarray
    roots: np.ndarray
    base: np.ndarray
    objective: str
    n_features: int
    weights: np.ndarray
    leaves: np.ndarray
    parallel: int = 1
    levels: np.ndarray | None = None
    rng_state: bytes | None = None

    scalar_targets: dict = field(default_factory=dict)

    @property
    def boundaries(self):
        ptr = [0]
        while ptr[-1] < len(self.roots):
            width = len(self.base) if ptr[-1] in self.scalar_targets else 1
            ptr.append(ptr[-1] + self.parallel * width)
        return ptr

    @property
    def rounds(self):
        return len(self.boundaries) - 1

    def predict(
        self,
        x,
        *,
        output_margin=False,
        pred_leaf=False,
        pred_contribs=False,
        base_margin=None,
        begin=0,
        end=None,
        pred_interactions=False,
        approx_contribs=False,
    ):
        x = _matrix(x)
        if x.shape[1] != self.n_features:
            raise ValueError("Feature count mismatch")
        width = len(self.base)
        initial = _margin(base_margin, len(x), width)
        stop = self.rounds if end is None else end
        ptr = self.boundaries
        roots = self.roots[ptr[begin] : ptr[stop]]
        if pred_contribs or pred_interactions:
            parts = []
            first = int(roots[0])
            last = int(self.roots[ptr[stop]]) if ptr[stop] < len(self.roots) else len(self.nodes)
            for k in range(width):
                nodes = self.nodes[first:last].copy()
                leaf = nodes["left"] == -1
                for side in ("left", "right"):
                    nodes[side][~leaf] -= first
                nodes["value"][leaf] = self.leaves[first:last, k][leaf]
                scalar = Booster(
                    nodes, roots - first, self.base[k : k + 1], "reg:squarederror", self.n_features
                )
                column = initial[:, k] if initial.size else None
                parts.append(
                    scalar.predict(
                        x,
                        pred_contribs=pred_contribs,
                        pred_interactions=pred_interactions,
                        approx_contribs=approx_contribs,
                        base_margin=column,
                    )
                )
            return np.stack(parts, axis=1)
        out = np.empty((len(x), len(roots) if pred_leaf else width), dtype=np.float32)
        fn = _lib.xgb_vector_predict
        fn.argtypes = _slice + [c.c_uint64] + _slice * 5 + [c.c_uint32] * 2 + _slice * 2
        masks = (self.nodes.dtype.metadata or {}).get("masks", np.empty(0, np.uint32))
        mode = 6 if pred_leaf else int(output_margin)
        _check(
            fn(
                *_slice_of(x),
                self.n_features,
                *_slice_of(self.nodes),
                *_slice_of(roots),
                *_slice_of(self.leaves),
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
        return out

    def document(self):
        # One shared tree per round. In 3.5 a leaf's right child indexes the packed values.
        doc = io.to_doc(self.nodes, self.roots, self.base[:1], "reg:squarederror", self.n_features)
        learner = doc["learner"]
        width = len(self.base)
        multi = self.objective.startswith("multi:")
        learner["objective"] = io._objective_config(self.objective, width)
        if self.levels is not None:
            key = "quantile" if self.objective == "reg:quantileerror" else "expectile"
            learner["objective"][key + "_loss_param"] = {key + "_alpha": json.dumps(self.levels.tolist())}
        model = learner["gradient_booster"]["model"]
        model["gbtree_model_param"]["num_parallel_tree"] = str(self.parallel)
        model["iteration_indptr"] = self.boundaries
        learner["learner_model_param"].update(
            base_score=io._base_score(self.base, self.objective),
            num_target=str(1 if multi else width),
            num_class=str(width if multi else 0),
        )
        for start, tree in zip(self.roots, learner["gradient_booster"]["model"]["trees"]):
            stop = int(start) + len(tree["left_children"])
            leaf = self.nodes["left"][start:stop] == -1
            if tree["id"] in self.scalar_targets:
                target = self.scalar_targets[tree["id"]]
                model["tree_info"][tree["id"]] = target
                tree["base_weights"] = self.weights[start:stop, target].tolist()
                values = self.nodes["value"][start:stop].copy()
                values[leaf] = self.leaves[start:stop, target][leaf]
                tree["split_conditions"] = values.tolist()
                continue
            for idx in tree["categories_nodes"]:
                tree["split_conditions"][idx] = 1e-45
            tree["parents"][0] = -1
            tree["tree_param"]["size_leaf_vector"] = str(width)
            tree["base_weights"] = self.weights[start:stop].ravel().tolist()
            tree["leaf_weights"] = self.leaves[start:stop][leaf].ravel().tolist()
            for offset, idx in enumerate(np.flatnonzero(leaf)):
                tree["right_children"][idx] = offset
                tree["split_conditions"][idx] = 1e-45
        return doc

    @classmethod
    def load(cls, learner):
        obj = learner["objective"]["name"]
        cols, base, levels = io._model_layout(learner)
        width = len(base)
        model = learner["gradient_booster"]["model"]
        count = len(model["trees"])
        spec = model["gbtree_model_param"]
        parallel = int(spec["num_parallel_tree"])
        if (
            width < 2
            or count != int(spec["num_trees"])
            or len(model["tree_info"]) != count
            or parallel < 1
            or count % parallel
            or not count
        ):
            raise ValueError("Invalid vector tree layout")
        targets, masks = {}, [1]
        nodes, roots, weights, leaves = [], [], [], []
        start = 0
        for i, tree in enumerate(model["trees"]):
            n = len(tree["left_children"])
            target = model["tree_info"][i]
            if int(tree["tree_param"]["size_leaf_vector"]) == 1:
                if not 0 <= target < width:
                    raise ValueError("Unknown tree output")
                scalar = io._read_tree(tree, cols, i, start, masks)
                w = np.zeros((n, width), np.float32)
                v = np.zeros_like(w)
                w[:, target] = scalar["weight"]
                v[:, target] = scalar["value"]
                targets[i] = target
                nodes.append(scalar)
                roots.append(start)
                weights.append(w)
                leaves.append(v)
                start += n
                continue
            if target != 0:
                raise ValueError("Shared vector trees require group zero")
            leaf = np.asarray(tree["left_children"]) == -1
            right = np.asarray(tree["right_children"]).copy()
            idx = right[leaf]
            w = np.asarray(tree["base_weights"], dtype=np.float32)
            v = np.asarray(tree["leaf_weights"], dtype=np.float32)
            if (
                w.ndim != 1
                or not n
                or not n <= w.size <= n * width
                or w.size % n
                or v.shape != (len(idx) * width,)
                or idx.dtype.kind not in "iu"
            ):
                raise ValueError("Invalid vector tree dimensions")
            w = w.reshape(n, -1)
            v = v.reshape(len(idx), width)
            if (
                int(tree["tree_param"]["size_leaf_vector"]) != width
                or tree["parents"][0] != -1
                or not np.isfinite(w).all()
                or not np.isfinite(v).all()
                or not np.array_equal(np.sort(idx), np.arange(len(idx)))
            ):
                raise ValueError("Invalid vector leaf")
            values = np.zeros((n, width), np.float32)
            values[leaf] = v[idx]
            right[leaf] = -1
            topology = dict(
                tree,
                base_weights=[0.0] * n,
                right_children=right.tolist(),
                parents=[io._ROOT] + tree["parents"][1:],
                tree_param=dict(tree["tree_param"], size_leaf_vector="1"),
            )
            nodes.append(io._read_tree(topology, cols, i, start, masks))
            weights.append(w)
            leaves.append(values)
            roots.append(start)
            start += n
        result = cls(
            np.concatenate(nodes),
            np.asarray(roots, np.uint32),
            base,
            obj,
            cols,
            np.concatenate(weights),
            np.concatenate(leaves),
            parallel,
            levels,
        )
        result.scalar_targets = targets
        types = learner.get("feature_types") or []
        if len(masks) > 1 or "c" in types:
            masks[0] = len(masks)
            result.nodes = io.with_masks(result.nodes, np.asarray(masks, np.uint32), types)
        if model.get("weight_drop"):
            drop = np.asarray(model["weight_drop"], dtype=np.float32)
            if drop.shape != (count,) or not np.isfinite(drop).all() or np.any(drop < 0):
                raise ValueError("Invalid dropout weights")
            extents = np.diff(np.append(result.roots, len(result.nodes)))
            result.leaves *= np.repeat(drop, extents)[:, None]
        for start in result.boundaries[:-1]:
            if start in targets:
                for offset in range(width * parallel):
                    if targets.get(start + offset) != offset // parallel:
                        raise ValueError("Invalid scalar output order in mixed model")
            elif any(start + i in targets for i in range(parallel)):
                raise ValueError("Mixed tree types in a single round")
        if result.boundaries != model["iteration_indptr"]:
            raise ValueError("Inconsistent boosting iteration boundaries")
        return result


def vector_update(r, m, callback):
    p = r.params
    if p.get("tree_method", "auto") not in ("auto", "hist"):
        raise ValueError("Vector trees require CPU hist training")
    x = _matrix(m.x)
    rows, cols = x.shape
    y = np.ascontiguousarray(m.info["label"], dtype=np.float32)
    weight = np.ascontiguousarray(m.info.get("weight", []), dtype=np.float32)
    classes = int(p.get("num_class", 0))
    width = classes or int(p.get("num_target", 0)) or (y.shape[1] if y.ndim == 2 else 1)
    objective = p.get("objective", "multi:softmax" if classes > 1 else "reg:squarederror")
    loss = 13 if objective == "reg:normal" else _losses.get(objective)
    levels = np.empty(0, np.float32)
    if loss in (11, 12):
        kind = "quantile" if loss == 11 else "expectile"
        levels = np.ascontiguousarray(p.get(kind + "_alpha", []), dtype=np.float32)
        if (
            levels.ndim != 1
            or not np.isfinite(levels).all()
            or np.any(levels < 0)
            or np.any(levels > 1)
            or np.any(np.diff(levels) < 0)
        ):
            raise ValueError("Invalid alpha levels")
        width = levels.size
    if loss == 13:
        width = 2
    parallel = int(p.get("num_parallel_tree", 1))
    ratio = float(np.float32(p.get("multi_projection_ratio", 1)))
    if ratio <= 0 or ratio > 1 or int(width * ratio) < 1:
        raise ValueError("Invalid multi_projection_ratio, must retain at least one target.")
    components = int(width * ratio)
    directions, interactions = _constraints(
        cols, p.get("monotone_constraints"), p.get("interaction_constraints")
    )
    if components < width and directions.size:
        raise ValueError("Monotonic constraints are not supported with projected gradients.")
    if (
        loss is None
        or (loss == 2) != (classes > 1)
        or width < 2
        or parallel < 1
        or not callback
        and y.size != rows * (1 if loss in (2, 11, 12, 13) else width)
        or not np.isfinite(y).all()
        or weight.size not in (0, rows)
        or np.any(weight < 0)
        or not np.isfinite(weight).all()
    ):
        raise ValueError("Unsupported vector objective or invalid input shape")
    if loss == 2 and (np.any(y < 0) or np.any(y >= classes) or np.any(y != np.floor(y))):
        raise ValueError("Invalid class labels")
    if loss == 1 and (np.any(y < 0) or np.any(y > 1)):
        raise ValueError("label must be in [0,1] for logistic regression")
    depth = int(p.get("max_depth", 6))
    max_leaves = int(p.get("max_leaves", 0))
    bins = int(p.get("max_bin", 256))
    if not rows or depth < 0 or max_leaves < 0 or not (depth or max_leaves) or bins < 2:
        raise ValueError("Invalid vector tree dimensions")
    depth = min(rows, depth or rows)
    options = np.asarray(
        [
            p.get("learning_rate", 0.3) / parallel,
            p.get("reg_lambda", 1),
            p.get("reg_alpha", 0),
            p.get("gamma", 0),
            p.get("min_child_weight", 1),
            p.get("max_delta_step", 0),
            p.get("scale_pos_weight", 1),
            p.get("huber_slope", 1),
            p.get("tweedie_variance_power", 1.5),
        ],
        dtype=np.float32,
    )
    if np.any(options < 0) or not np.isfinite(options).all():
        raise ValueError("Invalid tree parameters")
    method = p.get("sampling_method", "uniform")
    rates, fw = _sampling(
        cols,
        m.info.get("feature_weights"),
        "hist",
        method,
        p.get("subsample", 1.0),
        p.get("colsample_bytree", 1.0),
        p.get("colsample_bylevel", 1.0),
        p.get("colsample_bynode", 1.0),
    )
    onehot = p.get("max_cat_to_onehot", 4)
    threshold = p.get("max_cat_threshold", 64)
    if p.get("grow_policy", "depthwise") not in ("depthwise", "lossguide"):
        raise ValueError("Invalid grow_policy")
    params = _Params(
        loss,
        depth,
        bins,
        *options.view(np.uint32),
        max_leaves,
        parallel,
        int(p.get("seed", 0)),
        int(p.get("seed_per_iteration", False)),
        r.rounds,
        *rates.view(np.uint32),
        onehot,
        threshold,
        int(method == "gradient_based"),
        int(p.get("grow_policy") == "lossguide"),
    )
    automatic = not callback and r.model is None and "base_score" not in p
    initial = m.info.get("base_margin")
    if r.model is None:
        base = io._margin(np.full(width, p.get("base_score", 0.5), np.float32), objective)
        empty = np.empty((0, width), np.float32)
        model = Vector(
            np.empty(0, io.NODE),
            np.empty(0, np.uint32),
            base,
            objective,
            cols,
            np.empty((0, components), np.float32),
            empty,
            parallel,
            levels if levels.size else None,
        )
        initial = _margin(initial, rows, width)
    else:
        model = r.model
        if (
            not isinstance(model, Vector)
            or model.n_features != cols
            or model.objective != objective
            or len(model.base) != width
            or model.parallel != parallel
            or model.weights.shape[1] != components
        ):
            raise ValueError("Incompatible vector model")
        initial = model.predict(x, output_margin=True, base_margin=initial)
    capacity = min(rows, max_leaves or rows, 1 << min(depth, 32)) * 2 - 1
    categories, masks, types = _category_masks(
        x, m.types, "hist", model, onehot, threshold, parallel * (capacity // 2)
    )
    nodes = np.empty(capacity, io.NODE)
    weights = np.empty((capacity, components), np.float32)
    leaves = np.zeros((capacity, width), np.float32)
    grad = hess = np.empty(0, np.float32)
    if callback:
        grad, hess = (np.ascontiguousarray(v, dtype=np.float32) for v in callback(None, None))
        if grad.size != rows * width or hess.size != grad.size:
            raise ValueError("The number of columns in gradient must match num_target")
        if not np.isfinite(grad).all() or not np.isfinite(hess).all():
            raise ValueError("Invalid custom gradient or hessian")
    fn = _lib.xgb_vector_step
    fn.argtypes = _slice * 5 + [c.c_void_p, c.c_uint32] + _slice * 8 + [c.c_uint32] + _slice * 4
    fn.restype = c.c_uint64
    rng = np.zeros(626, np.uint32)
    if model.rng_state is None:
        rng[624] = 625
    else:
        rng[:] = np.frombuffer(model.rng_state, np.uint32)
    roots, trees, gains, outputs = [], [], [], []
    offset = len(model.nodes)
    for i in range(parallel):
        count = fn(
            *_slice_of(x),
            *_slice_of(y),
            *_slice_of(weight),
            *_slice_of(initial),
            *_slice_of(model.base),
            params,
            automatic and i == 0,
            *_slice_of(nodes),
            *_slice_of(weights),
            *_slice_of(leaves),
            *_slice_of(levels),
            *_slice_of(grad),
            *_slice_of(hess),
            *_slice_of(rng),
            *_slice_of(fw),
            i,
            *_slice_of(directions),
            *_slice_of(interactions),
            *_slice_of(categories),
            *_slice_of(masks),
        )
        _check(count)
        tree = nodes[:count].copy()
        for side in ("left", "right"):
            tree[side][tree[side] >= 0] += offset
        roots.append(offset)
        trees.append(tree)
        gains.append(weights[:count].copy())
        outputs.append(leaves[:count].copy())
        offset += count
    model.roots = np.concatenate((model.roots, np.asarray(roots, np.uint32)))
    model.nodes = np.concatenate((model.nodes, *trees))
    if masks.size:
        model.nodes = io.with_masks(model.nodes, masks[: masks[0]].copy(), types)
    model.weights = np.concatenate((model.weights, *gains))
    model.leaves = np.concatenate((model.leaves, *outputs))
    model.rng_state = rng.tobytes()
    r.model, r.n_features = model, cols


def append_scalar(model, m, params):
    """Grow an independent scalar tree for each output after a shared-topology round."""
    from inspect import signature

    from . import train

    fields = signature(train).parameters.keys() - {
        "x",
        "y",
        "base_score",
        "num_boost_round",
        "base_margin",
        "weight",
        "obj",
        "xgb_model",
        "eval_metric",
        "eval_set",
        "early_stopping_rounds",
    }
    kwargs = {k: v for k, v in params.items() if k in fields}
    y = m.info["label"]
    initial = model.predict(m.x, output_margin=True, base_margin=m.info.get("base_margin"))
    if kwargs.get("tree_method") == "auto":
        kwargs["tree_method"] = "hist"
    if model.objective.startswith("multi:"):
        kwargs["num_class"] = len(model.base)
    kwargs["objective"] = model.objective
    kwargs["feature_types"] = m.types
    doc = model.document()["learner"]
    out = doc["gradient_booster"]["model"]
    fresh = train(m.x, y, weight=m.info.get("weight"), num_boost_round=1, base_margin=initial, **kwargs)
    forest = io.to_doc(fresh.nodes, fresh.roots, fresh.base, fresh.objective, fresh.n_features)
    addition = forest["learner"]["gradient_booster"]["model"]
    for target, tree in zip(addition["tree_info"], addition["trees"]):
        tree["id"] = len(out["trees"])
        out["trees"].append(tree)
        out["tree_info"].append(target)
    out["iteration_indptr"].append(len(out["trees"]))
    out["gbtree_model_param"]["num_trees"] = str(len(out["trees"]))
    result = Vector.load(doc)
    result.rng_state = model.rng_state
    return result
