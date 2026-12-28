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

Download a **CPython 3.12** wheel from the [verified builds](https://github.com/context-dot-dev/xgblood/actions/runs/52383183225). Choose macOS 15+ on Apple Silicon or Linux x86-64 with glibc 2.36+. Extract the artifact outside the checkout and run these commands there. The wheel includes the Blood libraries.

```sh
uv venv --python 3.12
uv pip install ./dist/xgblood-*.whl
```

<details>
<summary><b>Build from source</b></summary>

Build from the repository root with [Blood 0.0.22](https://github.com/anomalyco/blood/tree/v0.0.22), a C compiler, Make, uv and Python 3.12 headers. On Linux we used Clang 16 (`export BLOOD_CC=clang-16`).

```sh
uv venv --python 3.12
uv pip install -r requirements.txt
uv pip install py-ubjson==0.16.1
make inference
```

</details>

<details>
<summary><b>Try it without a model file</b></summary>

This example trains a small classifier and checks predictions on 96 held-out rows. If you installed a wheel, run `uv pip install xgboost==3.5.0` first. Only the training and reference prediction need XGBoost.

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

We trained **1,024 trees** to predict whether a flight would arrive more than 15 minutes late. We trained on January through October 2013 departures from New York City and timed predictions on 53,991 November and December flights.

Each Python call allocates its output. These [first-run medians](evidence/heldout/run1/flights) compare warm calls to XGBoost 3.5.0 `inplace_predict` and XGBlood `predict` on one logical CPU of a Linux VM (AMD EPYC 9V74).

| Rows | XGBoost 3.5 | XGBlood | Speedup |
| ---: | ---: | ---: | ---: |
| 1 | 148.37 µs | 35.78 µs | 4.15× |
| 32 | 789.18 µs | 396.89 µs | 1.99× |
| 1,024 | 17.97 ms | 12.41 ms | 1.45× |

**Native calls.** Calling the native APIs directly reduced the one-row advantage to **2.41×**. XGBlood took 34.54 µs, TL2cgen 75.93 µs, XGBoost 83.16 µs and Treelite GTIL 172.04 µs. These calls include different amounts of input handling.

**Cold start.** Launching Python, loading the JSON model and scoring the first row took 470 ms with XGBlood and 314 ms with XGBoost. Reuse the plan across requests. In this run, the extra startup cost took about 1,400 single-row calls to recover.

[Three workloads and repeat runs](docs/port.md#held-out-cpu-benchmarks) · [Reproduce](docs/port.md#reproduce-the-held-out-runs) · [Raw samples](evidence/heldout) · [Earlier synthetic results](docs/port.md#prediction-benchmarks)

## How it works

The [Python API](xgblood/inference/__init__.py) takes a snapshot of the model. The [Blood scorer](inference/packed.blood) packs shallow trees into arrays and keeps explicit child links for deeper trees. It walks eight rows together, adding each tree’s contribution in the original order. A [small C extension](inference/arrays.c) passes NumPy buffers to Blood.

With `threads=4`, batches of at least 1,024 rows can use four workers. Smaller batches run serially. Use `plan.predict(rows, output_margin=True)` for raw margins or `plan.predict(rows, out=buffer)` to reuse a writable output array.

## Good to know

- **Column order matters.** If the model stores feature names, the predictor rejects mislabeled or reordered DataFrame columns. NumPy arrays and models without names use positional order. Use a C-contiguous float32 array in training order. Sparse inputs are densified.
- **Early stopping matters.** Pass `estimator.get_booster()` to `prepare` for scikit-learn models. By default it scores every tree. To respect early stopping, prepare `booster[:booster.best_iteration + 1]`. Binary logistic scores are probabilities.
- **The fast path handles numeric splits and scalar leaves.** Categorical splits and per-call base margins use the original Blood predictor. The prepared API excludes linear models and vector leaves.
- **The wider port is experimental.** Training, GPU support and the XGBoost-compatible library have separate [benchmarks](docs/port.md#performance) and [test coverage](docs/port.md#coverage-and-limits). Parts still use C++.

## License and credits

Built by [Context.dev](https://context.dev) with [Blood](https://blood-lang.org). XGBlood adapts algorithms from [XGBoost](https://github.com/dmlc/xgboost/tree/v3.5.0). XGBlood uses the [Apache 2.0 license](LICENSE). The [XGBoost](XGBOOST-LICENSE) and [Blood](BLOOD-LICENSE) notices ship with the wheels.
