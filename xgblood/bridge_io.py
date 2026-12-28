"""Marshalling for the public XGBoost Python model and inspection interfaces."""

import copy
import ctypes as c
import json
import struct
import warnings
from dataclasses import replace
from pathlib import Path

import numpy as np
import ubjson

from . import Booster
from . import model_io as io
from .bridge_linear import Linear
from .bridge_vector import Vector


def _integer(n):
    return b"L" + struct.pack(">q", n)


def _string(s):
    data = s.encode()
    return _integer(len(data)) + data


# XGBoost requires 64-bit lengths, counted arrays and typed numeric vectors.
_VECTOR = {
    **dict.fromkeys(
        (
            "offsets",
            "feature_segments",
            "sorted_idx",
            "categories",
            "categories_nodes",
            "left_children",
            "right_children",
            "parents",
            "split_indices",
        ),
        ("l", ">i4"),
    ),
    **dict.fromkeys(("categories_segments", "categories_sizes"), ("L", ">i8")),
    **dict.fromkeys(("utf8_bytes", "default_left", "split_type"), ("U", "u1")),
    **dict.fromkeys(
        ("weights", "base_weights", "leaf_weights", "loss_changes", "split_conditions", "sum_hessian"),
        ("d", ">f4"),
    ),
}


_CAT_TYPES = {9: "i1", 10: "u1", 11: "i2", 12: "u2", 13: "i4", 14: "u4", 15: "i8", 16: "u8"}


def _cats(categories):
    if not categories:
        return dict(enc=[], feature_segments=[], sorted_idx=[])
    enc, segments, order = [], [0], []
    for col in categories:
        if col is None:
            enc.append(dict(offsets=[], utf8_bytes=[]))
        else:
            if col.dtype.kind in "UO":
                chunks = [item.encode() for item in col]
                offsets = np.cumsum([0] + list(map(len, chunks))).tolist()
                enc.append(dict(offsets=offsets, utf8_bytes=list(b"".join(chunks))))
            else:
                kind = next((i for i, dt in _CAT_TYPES.items() if col.dtype == np.dtype(dt)), None)
                if kind is None or (kind == 16 and np.any(col > np.iinfo(np.int64).max)):
                    raise ValueError("Invalid categorical dictionary type or range")
                values = col.view("i" + str(col.itemsize)) if kind in (12, 14) else col
                enc.append(dict(type=kind, values=values.tolist()))
            order.extend(np.argsort(col).tolist())
        segments.append(len(order))
    return dict(enc=enc, feature_segments=segments, sorted_idx=order)


def _decode_cats(cats):
    if not cats or not cats["enc"]:
        return None
    columns = []
    for enc in cats["enc"]:
        if "values" in enc:
            kind = enc["type"]
            dtype = np.dtype(_CAT_TYPES[kind])
            # Unsigned 16/32/64-bit dictionaries use signed UBJ integer records.
            storage = np.dtype("i" + str(dtype.itemsize)) if kind in (12, 14, 16) else dtype
            limits = np.iinfo(storage)
            values = np.asarray(enc["values"])
            if (
                values.ndim != 1
                or values.size
                and (
                    values.dtype.kind not in "iu"
                    or values.min() < limits.min
                    or values.max() > limits.max
                    or kind == 16
                    and values.min() < 0
                )
            ):
                raise ValueError("Out-of-range categorical dictionary value")
            columns.append(values.astype(storage).view(dtype))
        else:
            offsets = enc["offsets"]
            if not isinstance(enc["utf8_bytes"], (list, bytes, bytearray)) or not isinstance(offsets, list):
                raise ValueError("Invalid categorical string dictionary")
            raw = bytes(enc["utf8_bytes"])
            if not offsets and not raw:
                columns.append(None)
                continue
            if (
                offsets[0] != 0
                or offsets[-1] != len(raw)
                or any(a > b for a, b in zip(offsets, offsets[1:]))
            ):
                raise ValueError("Malformed category offsets")
            columns.append(
                np.asarray([raw[a:b].decode() for a, b in zip(offsets, offsets[1:])], dtype=object)
            )
    if (
        np.cumsum([0] + [len(c) if c is not None else 0 for c in columns]).tolist()
        != cats["feature_segments"]
    ):
        raise ValueError("Malformed category segments")
    return columns


def _ubj(value, field=None):
    if isinstance(value, dict):
        if "values" in value and value.get("type") in _CAT_TYPES:
            kind = value["type"]
            code = b"iUIIllLL"[kind - 9 : kind - 8]
            values = np.asarray(value["values"]).astype(">" + _CAT_TYPES[kind])
            return (
                b"{"
                + _string("type")
                + b"i"
                + bytes([kind])
                + _string("values")
                + b"[$"
                + code
                + b"#"
                + _integer(len(values))
                + values.tobytes()
                + b"}"
            )
        return b"{" + b"".join(_string(k) + _ubj(v, k) for k, v in value.items()) + b"}"
    if isinstance(value, list):
        length = _integer(len(value))
        if field in _VECTOR:
            code, dtype = _VECTOR[field]
            return b"[$" + code.encode() + b"#" + length + np.asarray(value, dtype=dtype).tobytes()
        return b"[#" + length + b"".join(_ubj(v) for v in value)
    if isinstance(value, str):
        return b"S" + _string(value)
    if isinstance(value, float):
        return b"d" + struct.pack(">f", value)
    return _integer(value)


def initialize_empty(r):
    """Estimate the intercept even when the training loop requests no trees."""
    from . import _EMPTY, _check, _lib, _losses, _Params, _slice, _slice_of

    matrix, params = r.cache, r.params
    classes = int(params.get("num_class", 0))
    objective = params.get("objective", "multi:softmax" if classes > 1 else "reg:squarederror")
    if objective not in io.OBJECTIVES:
        raise ValueError(f"Unsupported objective: {objective}")
    labels = matrix.info.get("label", _EMPTY)
    weight = matrix.info.get("weight", _EMPTY)
    width = classes or int(params.get("num_target", labels.shape[1] if labels.ndim == 2 else 1))
    parallel = int(params.get("num_parallel_tree", 1))
    spec = io._objective_config(objective, width)
    levels = _EMPTY
    loss = _losses.get(objective, 13 if objective == "reg:normal" else None)
    if loss in (11, 12):
        key = "quantile" if loss == 11 else "expectile"
        levels = np.ascontiguousarray(params.get(key + "_alpha", 0.5), np.float32)
        width = len(levels)
        spec[key + "_loss_param"] = {key + "_alpha": json.dumps(levels.tolist())}
    elif loss == 13:
        width = 2
    if not 0 < width < 2**31 or not 0 < parallel < 2**31:
        raise ValueError("Invalid booster dimensions")
    if "base_score" in params or loss is None or not labels.size:
        base = io._margin(np.full(width, params.get("base_score", 0.5), np.float32), objective)
    else:
        base = np.empty(width, np.float32)
        values = np.array([params.get("scale_pos_weight", 1.0), params.get("huber_slope", 1.0)], np.float32)
        native = _Params(loss)
        native[9], native[10] = values.view(np.uint32)
        fn = _lib.xgb_base
        fn.argtypes = _slice * 2 + [c.c_void_p] + _slice * 2
        fn.restype = c.c_int32
        _check(fn(*_slice_of(labels), *_slice_of(weight), native, *_slice_of(levels), *_slice_of(base)))
    roots = np.empty(0, np.dtype("uint32", metadata={"objective": spec, "parallel": parallel}))
    r.model = Booster(np.empty(0, io.NODE), roots, base, objective, r.n_features)
    r.categories = matrix.categories


def _rng_state(r):
    state = getattr(r.model, "rng_state", None)
    if state is None:
        seed = int(r.params.get("seed", 0)) % 2**32
        words = np.append(np.random.RandomState(seed).get_state()[1], np.uint32(624))
        if isinstance(r.model, Vector):
            words = np.append(words, np.uint32(0))
    else:
        words = np.frombuffer(state, dtype=np.uint32)
    return " ".join(map(str, words))


def _load_rng(r, text):
    if not text or not isinstance(r.model, (Booster, Vector)):
        return
    words = np.array(text.split(), dtype=np.uint32)
    expected = 626 if isinstance(r.model, Vector) else 625
    if len(words) != expected or words[624] > 625:
        raise ValueError("Invalid generator state")
    r.model = replace(r.model, rng_state=words.tobytes())


def _document(r, *, folded=False):
    if r.model is None and r.cache is not None:
        initialize_empty(r)
    m = r.model
    if m is None:
        raise ValueError("Model is not trained")
    doc = (
        m.document()
        if isinstance(m, (Linear, Vector))
        else io.to_doc(m.nodes, m.roots, m.base, m.objective, m.n_features)
    )
    doc["learner"].update(attributes=r.attrs, feature_names=r.names or [], feature_types=r.types or [])
    model = doc["learner"]["gradient_booster"]["model"]
    if getattr(r, "categories", None) and not isinstance(m, Linear):
        model["cats"] = _cats(r.categories)
    if not folded and getattr(r, "dart_weights", None):
        dropout = list(map(float, r.dart_weights))
        if len(dropout) != len(model["trees"]):
            raise ValueError("Invalid DART weights")
        model["weight_drop"] = dropout
        for t, w in zip(model["trees"], dropout):
            if w and w != 1:
                if "leaf_weights" in t:
                    t["leaf_weights"] = (
                        np.asarray(t["leaf_weights"], dtype=np.float32) / np.float32(w)
                    ).tolist()
                    continue
                values = np.asarray(t["split_conditions"], dtype=np.float32)
                values[np.asarray(t["left_children"]) == -1] /= np.float32(w)
                t["split_conditions"] = values.tolist()
    return doc


def _encode(r, fmt):
    doc = _document(r)
    if fmt == "json":
        return json.dumps(doc, separators=(",", ":")).encode()
    if fmt == "ubj":
        return _ubj(doc)
    raise ValueError(f"Unknown model format: {fmt}")


def _restore(r, doc):
    doc = io.upgrade(doc)
    learner = doc["learner"]
    kind = learner["gradient_booster"]["name"]
    if kind == "gblinear":
        model = Linear.load(learner)
    elif kind == "gbtree" and any(
        int(t["tree_param"]["size_leaf_vector"]) > 1 for t in learner["gradient_booster"]["model"]["trees"]
    ):
        model = Vector.load(learner)
    else:
        model = Booster(**io.from_doc(doc))
    data = learner["gradient_booster"]["model"]
    categories = _decode_cats(data.get("cats"))
    if categories and len(categories) != model.n_features:
        raise ValueError("Feature count mismatch in categorical dictionary")
    attrs = dict(learner["attributes"])
    if not all(isinstance(k, str) and isinstance(v, str) for k, v in attrs.items()):
        raise ValueError("Expected string model attributes")
    r.model, r.n_features = model, model.n_features
    r.categories, r.attrs = categories, attrs
    r.dart_weights = data.get("weight_drop", [])
    r.names, r.types = learner.get("feature_names") or None, learner.get("feature_types") or None
    r.params = {"objective": model.objective, "booster": kind}
    if isinstance(model, Vector):
        r.params.update(multi_strategy="multi_output_tree", num_parallel_tree=model.parallel)
        if model.levels is not None:
            key = "quantile_alpha" if model.objective == "reg:quantileerror" else "expectile_alpha"
            r.params[key] = model.levels.tolist()
        components = model.weights.shape[1]
        if components < len(model.base):
            r.params["multi_projection_ratio"] = components / len(model.base)
    if model.objective.startswith("multi:"):
        r.params["num_class"] = len(model.base)


def _decode(r, data, ext=None):
    fmt = "ubj" if data[:2] == b"{L" else "json"
    if ext is not None:
        if ext not in ("json", "ubj"):
            warnings.warn("Using " + ("UBJSON" if fmt == "ubj" else "JSON") + " format")
        elif fmt != ext:
            raise ValueError("Unexpected model format after '{'")
    doc = ubjson.loadb(data, no_bytes=True) if fmt == "ubj" else json.loads(data)
    _restore(r, doc)


def _names(r, fmap):
    if not fmap:
        if r.names and len(r.names) != r.n_features:
            raise ValueError("Feature name count does not match the model")
        return r.names or [f"f{i}" for i in range(r.n_features)]
    names = []
    for line in Path(fmap).read_text().splitlines():
        index, name, _ = line.split()
        if int(index) != len(names):
            raise ValueError("Non-contiguous feature map")
        names.append(name)
    if len(names) != r.n_features:
        raise ValueError("Feature map length mismatch")
    return names


def _dump(tree, names, stats, fmt):
    lines = []
    if fmt == "dot" or fmt.startswith("dot:"):
        options = json.loads(fmt[4:]) if fmt != "dot" else {}
        fmt = "dot"

        def attrs(key):
            parts = []
            for name, value in sorted(options.get(key, {}).items()):
                if not name.isidentifier():
                    raise ValueError("Invalid graph attribute name")
                parts.append(f"{name}={json.dumps(str(value), ensure_ascii=False)}")
            return parts

        lines.append("digraph {\n    graph [ rankdir=TB ]")
        for entry in attrs("graph_attrs"):
            lines.append(f"    graph [ {entry} ]")
        split_attrs = attrs("condition_node_params")
        leaf_attrs = attrs("leaf_node_params")
        edge_colors = options.get("edge", {})
    elif fmt not in ("json", "text"):
        raise ValueError(f"Unsupported dump format: {fmt}")

    categories = {
        i: tree["categories"][start : start + size]
        for i, start, size in zip(
            tree["categories_nodes"], tree["categories_segments"], tree["categories_sizes"], strict=True
        )
    }

    def walk(i, depth):
        left, right = tree["left_children"][i], tree["right_children"][i]
        v = tree["split_conditions"][i]
        item = {"nodeid": i}
        fields = []
        if left == -1:
            if "leaf_weights" in tree:
                width = int(tree["tree_param"]["size_leaf_vector"])
                v = tree["leaf_weights"][right * width : (right + 1) * width]
                label = "leaf=[" + ", ".join(f"{x:.9g}" for x in v) + "]"
            else:
                label = f"leaf={v:.9g}"
            item["leaf"] = v
        else:
            name = names[tree["split_indices"][i]]
            missing = left if tree["default_left"][i] else right
            label = json.dumps(name, ensure_ascii=False)[1:-1]
            yes, no = left, right
            if i in categories:
                v = categories[i]
                label += ":{" + ",".join(map(str, v)) + "}"
                yes, no = right, left
            else:
                label += f"<{v:.9g}"
            item.update(depth=depth, split=name, split_condition=v, yes=yes, no=no, missing=missing)
            if stats:
                fields.append(("gain", tree["loss_changes"][i]))
        if stats:
            fields.append(("cover", tree["sum_hessian"][i]))
            item.update(fields)
        if fmt == "text":
            if left != -1:
                label = f"[{label}] yes={yes},no={no},missing={missing}"
            lines.append("\t" * depth + f"{i}:{label}" + "".join(f",{k}={x:.9g}" for k, x in fields))
        if fmt == "dot":
            label += "".join(f"\n{k}={x:.9g}" for k, x in fields)
            styles = leaf_attrs if left == -1 else split_attrs
            style = "".join(" " + item for item in styles)
            lines.append(f'\n    {i} [ label="{label}"{style} ]')
            if left != -1:
                for child, edge in ((yes, "yes"), (no, "no")):
                    color = edge_colors.get("no_color", "#FF0000")
                    if child == missing:
                        edge += ", missing"
                        color = edge_colors.get("yes_color", "#0000FF")
                    lines.append(f'    {i} -> {child} [label="{edge}" color={json.dumps(str(color))}]')
        if left != -1:
            item["children"] = [walk(left, depth + 1), walk(right, depth + 1)]
        return item

    result = walk(0, 0)
    if fmt == "json":
        return json.dumps(result)
    return "\n".join(lines) + ("\n}" if fmt == "dot" else "\n")


class IOMixin:
    def XGBoosterGetCategories(self, h, config, out):
        return self.XGDMatrixGetCategories(h, config, out)

    def XGBoosterGetCategoriesExportToArrow(self, h, config, out, data):
        return self.XGDMatrixGetCategoriesExportToArrow(h, config, out, data)

    def XGBCategoriesFree(self, h):
        if self.number(h):
            self.free(h)

    def XGBoosterGetAttr(self, h, key, out, success):
        value = self.get(h).attrs.get(self.text(key))
        self.write(success, int(value is not None), c.c_int)
        if value is not None:
            data = value.encode()
            self.keep(data)
            self.write(out, data, c.c_char_p)

    def XGBoosterSetAttr(self, h, key, value):
        attrs = self.get(h).attrs
        if value is None:
            attrs.pop(self.text(key), None)
        else:
            attrs[self.text(key)] = self.text(value)

    def XGBoosterGetAttrNames(self, h, length, out):
        self.strings(length, out, sorted(self.get(h).attrs))

    def XGBoosterSetStrFeatureInfo(self, h, field, values, length):
        attr = {"feature_name": "names", "feature_type": "types"}[self.text(field)]
        setattr(self.get(h), attr, [self.text(values[i]) for i in range(length.value)] or None)

    def XGBoosterGetStrFeatureInfo(self, h, field, length, out):
        attr = {"feature_name": "names", "feature_type": "types"}[self.text(field)]
        self.strings(length, out, getattr(self.get(h), attr) or [])

    def XGBoosterSaveModel(self, h, filename):
        path = Path(self.text(filename))
        ext = path.suffix[1:].lower()
        if ext not in ("json", "ubj"):
            warnings.warn("Saving model in the UBJSON format")
            ext = "ubj"
        path.write_bytes(_encode(self.get(h), ext))

    def XGBoosterLoadModel(self, h, filename):
        path = Path(self.text(filename))
        _decode(self.get(h), path.read_bytes(), path.suffix[1:].lower())

    def XGBoosterSaveModelToBuffer(self, h, config, length, out):
        self.buffer(length, out, _encode(self.get(h), json.loads(self.text(config))["format"]))

    def XGBoosterLoadModelFromBuffer(self, h, ptr, length):
        _decode(self.get(h), c.string_at(ptr, length.value))

    def XGBoosterSerializeToBuffer(self, h, length, out):
        r = self.get(h)
        doc = {
            "model": _document(r, folded=True) if r.model else None,
            "params": r.params,
            "attrs": r.attrs,
            "names": r.names,
            "types": r.types,
            "n_features": r.n_features,
            "dart_weights": getattr(r, "dart_weights", []),
            "rng_state": _rng_state(r),
        }
        self.buffer(length, out, json.dumps(doc).encode())

    def XGBoosterUnserializeFromBuffer(self, h, ptr, length):
        state = json.loads(c.string_at(ptr, length.value))
        r = self.get(h)
        if state["model"]:
            _restore(r, state["model"])
            _load_rng(r, state.get("rng_state"))
            if "dart_weights" in state:
                r.dart_weights = state["dart_weights"]
        for key in ("params", "names", "types", "attrs", "n_features"):
            setattr(r, key, state[key])

    def XGBoosterSlice(self, h, start, stop, step, out):
        r = self.get(h)
        if isinstance(r.model, Linear):
            raise ValueError("Slicing is not supported for gblinear")
        start, stop, step = start.value, stop.value or r.rounds, step.value
        if start < 0 or stop < 0 or step < 1:
            raise ValueError("Slice bounds must be >= 0 and step >= 1")
        if stop > r.rounds or start > r.rounds:
            return -2
        if start >= stop:
            raise ValueError("Empty slice")
        # Preserve already weighted margins exactly through slicing.
        doc = _document(r, folded=True)
        model = doc["learner"]["gradient_booster"]["model"]
        ptr = model["iteration_indptr"]
        rounds = range(start, stop, step)
        ids = [j for i in rounds for j in range(ptr[i], ptr[i + 1])]
        for key in ("tree_info", "trees"):
            model[key] = [model[key][i] for i in ids]
        for i, tree in enumerate(model["trees"]):
            tree["id"] = i
        model["iteration_indptr"] = np.cumsum([0] + [ptr[i + 1] - ptr[i] for i in rounds]).tolist()
        model["gbtree_model_param"]["num_trees"] = str(len(ids))
        sliced = copy.copy(r)
        _restore(sliced, doc)
        if getattr(r, "dart_weights", None):
            sliced.dart_weights = [r.dart_weights[i] for i in ids]
        sliced.params = copy.deepcopy(r.params)
        for key in ("best_iteration", "best_score"):
            sliced.attrs.pop(key, None)
        self.register(sliced, out)

    def XGBoosterDumpModelEx(self, h, fmap, stats, fmt, length, out):
        r = self.get(h)
        names = _names(r, self.text(fmap))
        if isinstance(r.model, Linear):
            self.strings(length, out, [r.model.dump(self.text(fmt))])
            return
        trees = _document(r)["learner"]["gradient_booster"]["model"]["trees"]
        self.strings(length, out, [_dump(t, names, stats.value, self.text(fmt)) for t in trees])

    def XGBoosterFeatureScore(self, h, config, count, features, dim, shape, scores):
        options = json.loads(self.text(config))
        r = self.get(h)
        names = _names(r, options.get("feature_map"))
        kind = options["importance_type"]
        if kind not in ("weight", "gain", "cover", "total_gain", "total_cover"):
            raise ValueError("Unknown feature importance type")
        if isinstance(r.model, Linear):
            if kind != "weight":
                raise ValueError("gblinear only supports weight importance")
            cols = range(r.n_features)
            values = r.model.coef[:-1]
            if values.shape[1] == 1:
                values = values.ravel()
        else:
            nodes = r.model.nodes
            splits = nodes[nodes["left"] != -1]
            cols, keys, counts = np.unique(splits["feature"], return_inverse=True, return_counts=True)
            values = counts.astype("f4")
            if kind != "weight":
                values.fill(0)
                np.add.at(values, keys, splits[kind.removeprefix("total_")])
                if not kind.startswith("total_"):
                    values /= counts
        self.strings(count, features, [names[i] for i in cols])
        self.write(dim, values.ndim, c.c_uint64)
        sizes = (c.c_uint64 * values.ndim)(*values.shape)
        self.keep(sizes)
        self.keep(values)
        self.write(shape, c.cast(sizes, c.POINTER(c.c_uint64)), c.POINTER(c.c_uint64))
        self.write(scores, values.ctypes.data_as(c.POINTER(c.c_float)), c.POINTER(c.c_float))

    def XGBoosterSaveJsonConfig(self, h, length, out):
        r = self.get(h)
        p = r.params
        name = r.model.objective if r.model else p.get("objective", "reg:squarederror")
        nclass = int(p.get("num_class", 0))
        width = len(r.model.base) if r.model else max(nclass, 1)
        linear = isinstance(r.model, Linear) or p.get("booster") == "gblinear"
        meta = (r.model.roots.dtype.metadata or {}) if r.model and not linear else {}
        if r.model:
            score = (
                json.dumps(r.response_intercept)
                if hasattr(r, "response_intercept")
                else meta.get("score") or io._base_score(r.model.base, name)
            )
        else:
            score = json.dumps([p.get("base_score", 0.5)] * width)
        model = dict(
            num_feature=str(r.n_features),
            num_class=str(nclass),
            num_target=str(1 if nclass else width),
            base_score=score,
            boost_from_average=str(int("base_score" not in p)),
        )
        train = dict(
            booster="gbtree",
            objective=name,
            num_class=model["num_class"],
            num_target=model["num_target"],
            boost_from_average=model["boost_from_average"],
            base_score=str(p.get("base_score", "[]")),
            disable_default_eval_metric=str(int(p.get("disable_default_eval_metric", 0))),
            multi_strategy=p.get("multi_strategy", "one_output_per_tree"),
        )
        generic = dict(
            device="cpu",
            nthread=str(p.get("nthread", 1)),
            seed=str(p.get("seed", 0)),
            rng_state=_rng_state(r),
            validate_parameters="1",
        )
        tree = dict(
            max_depth=6,
            max_bin=256,
            max_leaves=0,
            gamma=0,
            reg_alpha=0,
            reg_lambda=1,
            learning_rate=0.3,
            min_child_weight=1,
            max_delta_step=0,
            subsample=1,
            grow_policy=p.get("grow_policy", "depthwise"),
            colsample_bytree=1,
            colsample_bynode=1,
            colsample_bylevel=1,
            monotone_constraints="()",
            interaction_constraints="",
        )
        tree = {k: str(p.get(k, v)) for k, v in tree.items()}
        for alias, key in (
            ("eta", "learning_rate"),
            ("alpha", "reg_alpha"),
            ("lambda", "reg_lambda"),
            ("min_split_loss", "gamma"),
        ):
            tree[alias] = tree[key] = str(p.get(alias, tree[key]))
        tree["monotone_constraints"] = tree["monotone_constraints"].replace(" ", "")
        updater = {"exact": "grow_colmaker,prune", "approx": "grow_histmaker"}.get(
            p.get("tree_method"), "grow_quantile_histmaker"
        )
        booster = dict(
            name="gbtree",
            tree_train_param=tree,
            updater=[dict(name=updater)],
            gbtree_train_param=dict(
                tree_method=p.get("tree_method", "auto"),
                updater=updater,
                updater_seq=updater,
                process_type="default",
            ),
            gbtree_model_param=dict(
                num_parallel_tree=str(meta.get("parallel", 1)),
                num_trees=str(len(r.model.roots) if r.model and not linear else 0),
            ),
        )
        defaults = dict(normalize_type="tree", one_drop=0, rate_drop=0, sample_type="uniform", skip_drop=0)
        booster["dart_train_param"] = {k: str(p.get(k, v)) for k, v in defaults.items()}
        if linear:
            train["booster"] = "gblinear"
            settings = {"updater": p.get("updater", "shotgun"), "tolerance": str(p.get("tolerance", 0))}
            params = dict(
                feature_selector=p.get("feature_selector", "cyclic"),
                reg_alpha=str(p.get("reg_alpha", 0)),
                reg_lambda=str(p.get("reg_lambda", 0)),
                learning_rate=str(p.get("learning_rate", 0.5)),
            )
            params.update(
                alpha=params["reg_alpha"], **{"lambda": params["reg_lambda"]}, eta=params["learning_rate"]
            )
            booster = dict(
                name="gblinear",
                gblinear_train_param=settings,
                updater=dict(
                    linear_train_param=params, coordinate_param=dict(top_k=str(p.get("top_k", 0)))
                ),
            )
        from .bridge_metrics import _metrics

        metrics = _metrics(p, name) if r.model else p.get("eval_metric", [])
        if isinstance(metrics, str):
            metrics = [metrics]
        learner = dict(
            generic_param=generic,
            gradient_booster=booster,
            learner_model_param=model,
            learner_train_param=train,
            objective=meta.get("objective") or io._objective_config(name, width),
            metrics=[dict(name=m) for m in metrics],
        )
        for metric in learner["metrics"]:
            if metric["name"] in ("aft-nloglik", "interval-regression-accuracy"):
                metric["aft_loss_param"] = learner["objective"].get("aft_loss_param", {})
        self.buffer(length, out, json.dumps(dict(learner=learner, version=[3, 5, 0])).encode())

    def XGBoosterLoadJsonConfig(self, h, config):
        r = self.get(h)
        learner = json.loads(self.text(config))["learner"]
        _load_rng(r, learner.get("generic_param", {}).get("rng_state"))
        booster = learner["gradient_booster"]
        if booster["name"] == "gblinear":
            settings = booster["gblinear_train_param"]
            params = booster["updater"]["linear_train_param"]
            r.params.update(
                booster="gblinear",
                objective=learner["objective"]["name"],
                updater=settings["updater"],
                tolerance=float(settings["tolerance"]),
                feature_selector=params["feature_selector"],
                reg_alpha=float(params["reg_alpha"]),
                reg_lambda=float(params["reg_lambda"]),
                learning_rate=float(params["learning_rate"]),
            )
            return
        if booster["name"] != "gbtree":
            raise ValueError("Unsupported booster")
        tree = booster["tree_train_param"]
        r.params["objective"] = learner["objective"]["name"]
        for key in ("max_bin", "max_depth", "max_leaves"):
            r.params[key] = int(tree[key])
        for key in (
            "reg_alpha",
            "reg_lambda",
            "learning_rate",
            "gamma",
            "min_child_weight",
            "max_delta_step",
        ):
            r.params[key] = float(tree[key])
        r.params["eval_metric"] = [entry["name"] for entry in learner["metrics"]]
