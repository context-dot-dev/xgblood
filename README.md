# [![XGBlood by Context.dev](docs/banner.svg)](https://context.dev)

<p align="center">
  <b>Train with XGBoost. Predict with <a href="https://blood-lang.org">Blood</a>.</b><br>
  Load a tree ensemble once and score NumPy arrays on the CPU. No retraining required.
</p>

<p align="center">
  <code>macOS arm64</code> <code>Linux x86-64</code> <code>Python 3.12</code>
</p>

<p align="center">
  <a href="#quickstart">Quickstart</a> ·
  <a href="#prediction-benchmarks">Benchmarks</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="docs/port.md">Docs</a>
</p>

## Quickstart

Load an XGBoost JSON or UBJSON file once and reuse the plan across requests. Pass a 2D float32 array with columns in training order.

```python
from xgblood.inference import load_model

plan = load_model("model.ubj", threads=4)
scores = plan.predict(rows)
```

Build from the repository root with [Blood 0.0.22](https://github.com/anomalyco/blood/tree/v0.0.22), a C compiler, Make, uv and Python 3.12 headers. On Linux we used Clang 16 (`export BLOOD_CC=clang-16`).

```sh
uv venv --python 3.12
uv pip install -r requirements.txt
uv pip install py-ubjson==0.16.1
make inference
```

<details>
<summary><b>Try it without a model file</b></summary>

Run this from the same directory. It trains a small classifier, prepares the live booster and checks the probabilities against XGBoost on 96 unseen rows.

```sh
.venv/bin/python - <<'PY'
import numpy as np
import xgboost as xgb
from xgblood.inference import prepare

x = np.random.default_rng(42).standard_normal((4096, 8), dtype=np.float32)
train, rows = x[:4000], x[4000:]
data = xgb.DMatrix(train, label=train[:, 0] > train[:, 1], nthread=1)
booster = xgb.train({"objective": "binary:logistic", "nthread": 1}, data, 32)

plan = prepare(booster, threads=4)
scores = plan.predict(rows)
np.testing.assert_allclose(scores, booster.inplace_predict(rows), rtol=1e-6, atol=1e-6)
print(scores[:3])
PY
```

</details>

## Prediction benchmarks

Median time per Python call on an Apple M5 Max, one CPU thread. Both paths score the same trained model on the same rotating inputs and allocate their output. XGBoost uses `Booster.inplace_predict` from version 3.5.0.

| Model | Rows | XGBoost | XGBlood | Speedup |
| --- | ---: | ---: | ---: | ---: |
| Binary | 1 | 20.46 µs | 1.38 µs | 14.88× |
| Deep regression | 1 | 22.83 µs | 2.67 µs | 8.56× |
| 25% missing | 1 | 21.63 µs | 1.63 µs | 13.31× |
| Multiclass | 1 | 23.04 µs | 1.83 µs | 12.57× |
| Binary | 65,536 | 16.45 ms | 9.17 ms | 1.79× |
| Deep regression | 65,536 | 29.82 ms | 15.31 ms | 1.95× |
| 25% missing | 65,536 | 73.46 ms | 19.67 ms | 3.74× |
| Multiclass | 65,536 | 25.28 ms | 14.82 ms | 1.71× |

These are warm calls on four synthetic workloads used during tuning. Timings include Python overhead and exclude loading, conversion and packing. Ratios use unrounded medians. Predictions and raw margins matched XGBoost exactly in the timed cases.

Across the four models, the median speedup at 65,536 rows was **1.87× on the Mac** and **1.41× on a Linux AMD VM** with one thread. XGBlood’s original single-threaded predictor still beat the prepared plan on large binary and multiclass batches on both hosts.

[Raw Mac timings](evidence/inference-benchmark.json) · [Raw Linux timings](evidence/inference-benchmark-linux.json) · [All batch sizes and thread counts](docs/port.md#prediction-benchmarks) · [Reproduce](docs/port.md#reproduce-prediction-benchmarks)

## How it works

The [Python API](xgblood/inference/__init__.py) takes a snapshot of the model. The [Blood scorer](inference/packed.blood) packs shallow trees into arrays and keeps explicit child links for deeper trees. It walks eight rows together, adding each tree’s contribution in the original order. A [small C extension](inference/arrays.c) passes NumPy buffers to Blood.

With `threads=4`, batches of at least 1,024 rows can use four workers. Smaller batches run serially. Use `plan.predict(rows, output_margin=True)` for raw margins or `plan.predict(rows, out=buffer)` to reuse a writable output array.

## Good to know

- **Column order matters.** The predictor reads features by position. It does not check DataFrame column names. Use a C-contiguous float32 array in training order. Sparse inputs are densified.
- **Early stopping matters.** Pass `estimator.get_booster()` to `prepare` for scikit-learn models. By default it scores every tree. To respect early stopping, prepare `booster[:booster.best_iteration + 1]`. Binary logistic scores are probabilities.
- **The fast path handles numeric splits and scalar leaves.** Categorical splits and per-call base margins use the original Blood predictor. The prepared API excludes linear models and vector leaves.
- **The wider port is experimental.** Training, GPU support and the XGBoost-compatible library have separate [benchmarks](docs/port.md#performance) and [test coverage](docs/port.md#coverage-and-limits). Parts still use C++.

## Credits

Built by [Context.dev](https://context.dev) with [Blood](https://blood-lang.org). XGBlood adapts algorithms from [XGBoost](https://github.com/dmlc/xgboost/tree/v3.5.0). See the [upstream Apache 2.0 license](XGBOOST-LICENSE).
