"""XGBoost 3.5 JSON interchange for positional gbtree prediction.

DART weights are folded into leaf scores. Training state, feature names and
user attributes are not preserved on export.
"""

import copy
import json
from pathlib import Path

import numpy as np

NODE = np.dtype(
    [(name, "<i4") for name in ("feature", "left", "right", "default_left")]
    + [(name, "<f4") for name in ("value", "cover", "gain", "weight")]
)
OBJECTIVES = {
    "reg:squarederror": 0,
    "reg:absoluteerror": 0,
    "reg:quantileerror": 7,
    "reg:normal": 0,
    "rank:pairwise": 0,
    "rank:ndcg": 0,
    "rank:map": 0,
    "reg:pseudohubererror": 0,
    "reg:squaredlogerror": 0,
    "binary:logitraw": 0,
    "binary:logistic": 1,
    "reg:logistic": 1,
    "multi:softprob": 2,
    "multi:softmax": 2,
    "count:poisson": 3,
    "reg:gamma": 3,
    "reg:tweedie": 3,
    "survival:cox": 3,
    "survival:aft": 3,
    "binary:hinge": 4,
    "reg:squaredlog1perror": 5,
    "reg:expectileerror": 6,
}
_FIELDS = dict(
    zip(
        NODE.names,
        (
            "split_indices",
            "left_children",
            "right_children",
            "default_left",
            "split_conditions",
            "sum_hessian",
            "loss_changes",
            "base_weights",
        ),
    )
)
_ROOT = 2**31 - 1


def _margin(score, objective):
    if not np.isfinite(score).all():
        raise ValueError("Nonfinite base score")
    link = OBJECTIVES[objective]
    if link == 1:
        if ((score < 0) | (score > 1)).any():
            raise ValueError("Invalid logistic base score")
        from . import _lib, _slice_of

        # NumPy's SIMD log and the training runtime's logf can round differently.
        margin = np.array(score, dtype=np.float32, order="C", copy=True)
        _lib.xgb_logit(*_slice_of(margin))
        return margin
    if link == 3:
        if objective in ("count:poisson", "reg:tweedie", "survival:cox"):
            score = np.maximum(score, 1e-6)
        if (score <= 0).any():
            raise ValueError("Expected a positive base score")
        return np.log(score)
    if link == 5:
        if (score <= -1).any():
            raise ValueError("Expected a base score above -1")
        return np.log1p(score)
    if link == 6:
        delta = np.maximum(np.diff(score) - 1e-6, 1e-6)
        return np.concatenate([score[:1], delta + np.log(-np.expm1(-delta))])
    return score


def _base_score(base, objective):
    margin = base.astype(np.float64)
    link = OBJECTIVES[objective]
    if link == 1:
        margin = 1 / (1 + np.exp(-margin))
    elif link == 3:
        margin = np.exp(margin)
    elif link == 5:
        margin = np.expm1(margin)
    elif link == 6:
        margin[1:] = np.logaddexp(0, margin[1:]) + 1e-6
        margin = margin.cumsum()
    score = margin.astype(np.float32)
    if not np.allclose(_margin(score, objective), base, rtol=1e-6, atol=1e-6):
        raise ValueError("Base margin not representable in the XGBoost model")
    return json.dumps(score.tolist(), separators=(",", ":"))


def _parents(tree, n_features):
    """Validate relative tree indices before handing them to the predictor."""
    n = len(tree)
    left, right = tree["left"], tree["right"]
    branch = left != -1
    if not n or (right[~branch] != -1).any() or (left[branch] <= np.flatnonzero(branch)).any():
        raise ValueError("Invalid child or leaf")
    children = np.column_stack((left[branch], right[branch]))
    if (children >= n).any() or (right[branch] != left[branch] + 1).any():
        raise ValueError("Invalid sibling indices")
    deleted = tree["feature"] < 0
    if deleted[0] or np.any(deleted & branch):
        raise ValueError("Invalid deleted node")
    if not np.array_equal(np.sort(children.ravel()), np.flatnonzero(~deleted)[1:]):
        raise ValueError("Unreachable or shared child")
    if (tree["feature"] >= n_features).any():
        raise ValueError("Invalid feature index")
    if not np.isin(tree["default_left"], [0, 1]).all():
        raise ValueError("Invalid missing direction")
    if np.isnan(tree["value"]).any() or not np.isfinite(tree["value"][~branch]).all():
        raise ValueError("Invalid split or leaf value")
    if any(not np.isfinite(tree[k]).all() for k in ("cover", "gain", "weight")):
        raise ValueError("Invalid node statistics")
    parents = np.full(n, _ROOT, dtype=np.int32)
    parents[children] = np.flatnonzero(branch)[:, None]
    parents[deleted] = -tree["feature"][deleted] - 1
    if (parents[deleted] >= np.flatnonzero(deleted)).any() or branch[parents[deleted]].any():
        raise ValueError("Invalid deleted parent")
    return parents.tolist()


def cardinalities(x, types):
    sizes = np.zeros(x.shape[1], dtype=np.uint32)
    for i, kind in enumerate(types):
        if kind == "c":
            column = x[:, i]
            values = column[~np.isnan(column)]
            if values.size and (
                values.min() < 0 or values.max() >= 16777216 or not np.equal(values, np.floor(values)).all()
            ):
                raise ValueError(
                    "Invalid categorical value detected. Categorical value should be non-negative "
                    "and less than 16777216."
                )
            sizes[i] = 1 + int(values.max()) if values.size else 1
    if sizes.sum() + x.size >= 2**32:
        raise ValueError("Too many categorical bins")
    return sizes


def with_masks(nodes, masks, feature_types):
    masks.flags.writeable = False
    return nodes.view(np.dtype(NODE, metadata={"masks": masks, "types": tuple(feature_types)}))


def _unpack_categories(tree, masks):
    nodes = np.flatnonzero(tree["default_left"] > 1)
    indices, segments, sizes = [], [], []
    for node in nodes:
        start = int(tree["default_left"][node]) >> 1
        length = int(masks[start])
        words = masks[start + 1 : start + length + 1]
        codes = np.flatnonzero(np.unpackbits(words.view(np.uint8), bitorder="little"))
        segments.append(len(indices))
        sizes.append(len(codes))
        indices.extend(codes.tolist())
    tree["default_left"] &= 1
    split_type = np.zeros(len(tree), np.uint8)
    split_type[nodes] = 1
    return dict(
        categories=indices,
        categories_nodes=nodes.tolist(),
        categories_segments=segments,
        categories_sizes=sizes,
        split_type=split_type.tolist(),
    )


def _pack_categories(tree, data, masks):
    nodes = data["categories_nodes"]
    codes = data["categories"]
    offset = 0
    for node, start, length in zip(
        nodes, data["categories_segments"], data["categories_sizes"], strict=True
    ):
        if offset != start or length <= 0 or start + length > len(codes):
            raise ValueError("Invalid category segment")
        segment = np.asarray(codes[start : start + length])
        if segment.dtype.kind not in "iu" or segment.min() < 0 or segment.max() >= 16777216:
            raise ValueError("Invalid categorical value")
        words = np.zeros(1 + int(segment.max()) // 32, dtype=np.uint32)
        np.bitwise_or.at(words, segment // 32, (1 << (segment % 32)).astype(np.uint32))
        tree["default_left"][node] |= len(masks) << 1
        masks.append(len(words))
        masks.extend(words.tolist())
        offset += length
    if len(codes) != offset:
        raise ValueError("Unused categories")


def _read_tree(data, n_features, index, start, masks):
    param = data["tree_param"]
    if param["size_leaf_vector"] != "1" or int(param["num_feature"]) != n_features or data["id"] != index:
        raise ValueError("Expected an ordered scalar-leaf tree")
    n = len(data["left_children"])
    if not n or n != int(param["num_nodes"]) or start + n > _ROOT:
        raise ValueError("Invalid node count")
    tree = np.empty(n, dtype=NODE)
    for field, key in _FIELDS.items():
        array = np.asarray(data[key])
        if array.shape != (n,) or array.dtype.kind not in "iuf":
            raise ValueError(f"Invalid {key} array")
        if (
            array.dtype.kind == "f"
            and (np.isfinite(array) & (np.abs(array) > np.finfo(np.float32).max)).any()
        ):
            raise ValueError(f"Out-of-range float in {key}")
        if tree[field].dtype.kind == "i" and (
            array.dtype.kind == "f" or array.min() < -1 or array.max() > _ROOT
        ):
            raise ValueError(f"Invalid integer in {key}")
        tree[field] = array
    deleted = tree["feature"] == _ROOT
    if deleted.sum() != int(param["num_deleted"]) or (tree["feature"] < 0).any():
        raise ValueError("Invalid deleted nodes")
    if deleted.any():
        parents = np.asarray(data["parents"])
        if (
            parents.shape != (n,)
            or parents.dtype.kind not in "iu"
            or ((parents[deleted] < 0) | (parents[deleted] >= np.flatnonzero(deleted))).any()
        ):
            raise ValueError("Invalid deleted parent")
        tree["feature"][deleted] = -parents[deleted].astype(np.int32) - 1
    types = np.asarray(data["split_type"])
    if (
        types.shape != (n,)
        or not np.isin(types, (0, 1)).all()
        or np.flatnonzero(types).tolist() != data["categories_nodes"]
    ):
        raise ValueError("Invalid categorical split types")
    # Pruning keeps split metadata on the parent of two deleted children.
    leaves = np.flatnonzero((types == 1) & (tree["left"] == -1))
    if len(leaves):
        counts = np.bincount(-tree["feature"][deleted] - 1, minlength=n)
        if np.any(counts[leaves] != 2):
            raise ValueError("Categorical split on an unpruned leaf")
    categorical = (types == 1) & (tree["left"] != -1)
    tree["value"][categorical] = 0
    if _parents(tree, n_features) != data["parents"]:
        raise ValueError("Incorrect parent links")
    _pack_categories(tree, data, masks)
    tree["value"][categorical] = np.nan
    for side in ("left", "right"):
        tree[side][tree[side] >= 0] += start
    return tree


def leaf_order(out, roots, width):
    """Undo the output interleaving for parallel trees in multi-output forests."""
    parallel = (roots.dtype.metadata or {}).get("parallel", 1)
    if parallel == 1 or width == 1:
        return out
    groups = len(roots) // (width * parallel)
    return out.reshape(len(out), groups, parallel, width).swapaxes(2, 3).reshape(out.shape)


def load(path):
    """Read an upstream JSON model and return contiguous arrays for Blood."""
    return from_doc(json.loads(Path(path).read_bytes()))


def upgrade(doc):
    """Normalize legacy scalar tree layouts before applying current structural checks."""
    parts = doc["version"]
    if len(parts) != 3 or any(type(part) is not int or part < 0 for part in parts):
        raise ValueError("Invalid XGBoost version")
    version = tuple(parts[:2])
    if version == (3, 5):
        return doc
    if not (1, 0) <= version < (3, 5):
        raise ValueError("Expected an XGBoost model from 1.0 through 3.5")
    doc = copy.deepcopy(doc)
    learner = doc["learner"]
    learner.setdefault("feature_types", [])
    learner.setdefault("feature_names", [])
    param = learner["learner_model_param"]
    param.setdefault("num_target", "1")
    width = int(param["num_class"]) or int(param["num_target"])
    if not 0 < width <= _ROOT:
        raise ValueError("Invalid output dimension")
    if version < (3, 1) and not param["base_score"].startswith("["):
        if learner["gradient_booster"]["name"] == "gbtree":
            trees = learner["gradient_booster"]["model"]["trees"]
            if not trees or width > max(len(trees), len(trees[0].get("base_weights", []))):
                raise ValueError("Invalid output dimension")
        param["base_score"] = json.dumps([float(param["base_score"])] * width)
    if learner["gradient_booster"]["name"] == "gbtree":
        model = learner["gradient_booster"]["model"]
        spec = model["gbtree_model_param"]
        if "num_parallel_tree" not in spec:
            # Early models store the output group of each tree but no forest size.
            parallel = 1
            if width > 1:
                groups = model["tree_info"]
                while parallel < len(groups) and groups[parallel] == groups[0]:
                    parallel += 1
            spec["num_parallel_tree"] = str(parallel)
        stride = int(spec["num_parallel_tree"]) * width
        if stride <= 0:
            raise ValueError("Invalid model dimensions")
        model.setdefault("iteration_indptr", list(range(0, len(model["trees"]) + 1, stride)))
        for tree in model["trees"]:
            tree_param = tree["tree_param"]
            if tree_param.get("size_leaf_vector") == "0":
                tree_param["size_leaf_vector"] = "1"
            tree_param.setdefault("num_deleted", "0")
            tree.setdefault("split_type", [0] * len(tree["left_children"]))
            for field in ("categories", "categories_nodes", "categories_segments", "categories_sizes"):
                tree.setdefault(field, [])
            if np.asarray(tree["default_left"]).dtype.kind == "b":
                tree["default_left"] = list(map(int, tree["default_left"]))
    doc["version"] = [3, 5, 0]
    return doc


def _model_layout(learner):
    """Validate model-wide dimensions before reshaping or passing arrays to Blood."""
    objective = learner["objective"]["name"]
    if objective not in OBJECTIVES:
        raise ValueError("Unsupported objective")
    alpha = None
    param = learner["learner_model_param"]
    n_features = int(param["num_feature"])
    classes, targets = int(param["num_class"]), int(param["num_target"])
    multi = OBJECTIVES[objective] == 2
    if (
        not 0 < n_features <= _ROOT
        or targets < 1
        or classes < 0
        or (multi and (classes < 2 or targets != 1))
        or (not multi and classes)
    ):
        raise ValueError("Invalid feature, class or target count")
    width = classes if multi else targets
    if objective == "reg:normal" and width != 2:
        raise ValueError("Normal regression requires a mean and log variance")
    if objective in ("reg:expectileerror", "reg:quantileerror"):
        kind = "expectile" if objective == "reg:expectileerror" else "quantile"
        config = learner["objective"][f"{kind}_loss_param"]
        alpha = np.asarray(json.loads(config[f"{kind}_alpha"]), dtype=np.float32)
        if (
            alpha.shape != (width,)
            or not np.isfinite(alpha).all()
            or alpha.min() < 0
            or alpha.max() > 1
            or (np.diff(alpha) < 0).any()
        ):
            raise ValueError(f"Invalid {kind} levels")
    score = np.asarray(json.loads(param["base_score"]), dtype=np.float32)
    if score.shape != (width,):
        raise ValueError("Base score does not match output count")
    base = _margin(score, objective)
    for key in ("feature_names", "feature_types"):
        items = learner.get(key, [])
        if (
            not isinstance(items, list)
            or len(items) not in (0, n_features)
            or not all(isinstance(item, str) for item in items)
            or (key == "feature_names" and len(set(items)) != len(items))
        ):
            raise ValueError("Invalid feature metadata")
    return n_features, base, alpha


def from_doc(doc):
    try:
        doc = upgrade(doc)
        learner = doc["learner"]
        booster = learner["gradient_booster"]
        objective = learner["objective"]["name"]
        if booster["name"] != "gbtree" or objective not in OBJECTIVES:
            raise ValueError(f"Unsupported booster or objective: {booster['name']}, {objective}")
        model = booster["model"]
        spec = model["gbtree_model_param"]
        parallel = int(spec["num_parallel_tree"])
        if parallel < 1:
            raise ValueError("Expected a forest with a positive parallel tree count")
        param = learner["learner_model_param"]
        n_features, base, _ = _model_layout(learner)
        width = len(base)
        trees = model["trees"]
        count = len(trees)
        stride = width * parallel
        if (
            count != int(spec["num_trees"])
            or count % stride
            or len(model["tree_info"]) != count
            or count
            and model["tree_info"] != np.repeat(np.arange(width), parallel).tolist() * (count // stride)
            or model["iteration_indptr"] != list(range(0, count + 1, stride))
        ):
            raise ValueError("Incorrect tree groups or iteration boundaries")
        weights = np.asarray(model.get("weight_drop", booster.get("weight_drop", [])), dtype=np.float32)
        if weights.shape not in ((0,), (count,)) or not np.isfinite(weights).all() or (weights < 0).any():
            raise ValueError("Invalid dropout weights")
        # XGBoost groups parallel trees by output. Blood cycles outputs at each tree.
        order = np.arange(count).reshape(-1, width, parallel).swapaxes(1, 2).ravel()
        arrays, roots, masks = [], [], [1]
        start = 0
        for i in order:
            roots.append(start)
            tree = _read_tree(trees[i], n_features, i, start, masks)
            if weights.size:
                leaf = tree["left"] == -1
                tree["value"][leaf] *= weights[i]
                if not np.isfinite(tree["value"][leaf]).all():
                    raise ValueError("Invalid weighted leaf value")
            arrays.append(tree)
            start += len(tree)
        # The C ABI only sees root indices. Metadata retains the JSON layout on export.
        metadata = {"parallel": parallel, "objective": learner["objective"], "score": param["base_score"]}
        metadata["feature_names"] = tuple(learner.get("feature_names", ()))
        dtype = np.dtype(np.uint32, metadata=metadata)
        nodes = np.concatenate(arrays) if arrays else np.empty(0, dtype=NODE)
        if len(masks) > 1 or "c" in learner["feature_types"]:
            masks[0] = len(masks)
            nodes = with_masks(nodes, np.array(masks, np.uint32), learner["feature_types"])
        return dict(
            nodes=nodes,
            roots=np.asarray(roots, dtype=dtype),
            base=base,
            objective=objective,
            n_features=n_features,
        )
    except (AttributeError, KeyError, TypeError, OverflowError) as exc:
        raise ValueError("Malformed XGBoost JSON") from exc


def _objective_config(name, width):
    config = {"name": name}
    if name in ("binary:logistic", "binary:logitraw", "reg:logistic"):
        config["reg_loss_param"] = {"scale_pos_weight": "1"}
    elif name.startswith("multi:"):
        config["softmax_multiclass_param"] = {"num_class": str(width)}
    elif name == "reg:tweedie":
        config["tweedie_regression_param"] = {"tweedie_variance_power": "1.5"}
    elif name == "reg:pseudohubererror":
        config["pseudo_huber_param"] = {"huber_slope": "1"}
    elif name == "survival:aft":
        config["aft_loss_param"] = {"aft_loss_distribution": "normal", "aft_loss_distribution_scale": "1"}
    return config


def save(path, nodes, roots, base, objective, n_features):
    doc = to_doc(nodes, roots, base, objective, n_features)
    Path(path).write_text(json.dumps(doc, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")


def to_doc(nodes, roots, base, objective, n_features):
    if objective not in OBJECTIVES or not 0 < n_features <= _ROOT:
        raise ValueError("Unsupported objective or number of features")
    width = len(base)
    multi = OBJECTIVES[objective] == 2
    count = len(roots)
    if (
        not width
        or base.shape != (width,)
        or (multi and width < 2)
        or count % width
        or bool(count) != bool(len(nodes))
        or count
        and (roots[0] != 0 or roots[-1] >= len(nodes))
        or (roots[1:] <= roots[:-1]).any()
        or nodes.dtype != NODE
    ):
        raise ValueError("Invalid model layout")
    metadata = roots.dtype.metadata or {}
    if metadata and metadata["objective"]["name"] != objective:
        raise ValueError("Cannot export an imported model with a different objective")
    parallel = metadata.get("parallel", 1)
    stride = width * parallel
    order = np.arange(count).reshape(-1, parallel, width).swapaxes(1, 2).ravel()
    trees = []
    encoding = nodes.dtype.metadata or {}
    for i, index in enumerate(order):
        start = int(roots[index])
        end = int(roots[index + 1]) if index + 1 < count else len(nodes)
        tree = nodes[start:end].copy()
        for side in ("left", "right"):
            active = tree[side] != -1
            if (tree[side][active] < start).any():
                raise ValueError("Child references a different tree")
            tree[side][active] -= start
        cats = _unpack_categories(tree, encoding.get("masks"))
        categorical = (np.asarray(cats["split_type"]) == 1) & (tree["left"] != -1)
        tree["value"][categorical] = 0
        parents = _parents(tree, n_features)
        tree["value"][categorical] = np.nan
        deleted = tree["feature"] < 0
        tree["feature"][deleted] = _ROOT
        trees.append(
            {
                "id": i,
                "parents": parents,
                "tree_param": {
                    "num_deleted": str(deleted.sum()),
                    "num_feature": str(n_features),
                    "num_nodes": str(len(tree)),
                    "size_leaf_vector": "1",
                },
                **cats,
                **{key: tree[field].tolist() for field, key in _FIELDS.items()},
            }
        )
    model = {
        "cats": {"enc": [], "feature_segments": [], "sorted_idx": []},
        "gbtree_model_param": {"num_parallel_tree": str(parallel), "num_trees": str(count)},
        "iteration_indptr": list(range(0, count + 1, stride)),
        "tree_info": np.repeat(np.arange(width), parallel).tolist() * (count // stride),
        "trees": trees,
    }
    learner = {
        "attributes": {},
        "feature_names": list(metadata.get("feature_names", ())),
        "feature_types": list(encoding.get("types", ())),
        "gradient_booster": {"model": model, "name": "gbtree"},
        "learner_model_param": {
            "base_score": metadata.get("score") or _base_score(base, objective),
            "boost_from_average": "0",
            "num_feature": str(n_features),
            "num_class": str(width if multi else 0),
            "num_target": str(1 if multi else width),
        },
        "objective": metadata.get("objective") or _objective_config(objective, width),
    }
    return {"learner": learner, "version": [3, 5, 0]}
