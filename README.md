# [![XGBlood by Context.dev](docs/banner.svg)](https://context.dev)

<p align="center">
  <b>Train with XGBoost. Predict with <a href="https://blood-lang.org">Blood</a>.</b><br>
  Load a tree ensemble once and score NumPy arrays on the CPU. No retraining required.
</p>

<p align="center">
  <code>macOS arm64</code> <code>Linux x86-64</code> <code>Python 3.12</code>
</p>

<p align="center">
  <a href="docs/xgblood.mp4">28-second demo</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="#prediction-benchmarks">Benchmarks</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="docs/port.md#release-notes">Release notes</a> ·
  <a href="docs/port.md">Docs</a>
</p>

Across ten new models, the geometric mean speedup for **one warm Python prediction was 6.11×** versus XGBoost 3.5.0. We froze the code before the [blind benchmark](#prediction-benchmarks). XGBoost won two of the 60 comparisons, both on large hotel pricing batches.

## Quickstart

Build from source with [Blood 0.0.22](https://github.com/anomalyco/blood/tree/v0.0.22), a C compiler, Make, uv and Python 3.12 headers. We tested on Apple silicon and x86-64 Linux. On Linux, set `BLOOD_CC=clang` with Clang installed.

```sh
git clone https://github.com/context-dot-dev/xgblood.git
cd xgblood
uv venv --python 3.12
uv pip install numpy==2.5.5 py-ubjson==0.16.1
make inference
```

Run Python from the checkout with `.venv/bin/python`. Load an XGBoost JSON or UBJSON file once and reuse the plan across requests. Pass a 2D float32 array with columns in training order.

```python
from xgblood.inference import load_model

plan = load_model("model.ubj", threads=4)
scores = plan.predict(rows)
```

<details>
<summary><b>Try it without a model file</b></summary>

This example trains a small classifier and checks predictions on 96 held-out rows. Only training and the reference prediction need XGBoost.

```sh
uv pip install xgboost==3.5.0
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

We froze [the predictor](https://github.com/context-dot-dev/xgblood/commit/d38f4b0f37162e11f842378e2bb0368398ac09af) after tuning on eight workloads. We then trained ten new XGBoost models on real datasets, including electricity demand, grant applications, loan grades, lecture rankings and pet names. **Predictions and raw margins matched exactly on 56,416 held-out rows.**

| Rows per call | Original blind speedup | Faster cases | Follow-up speedup | Faster cases |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 6.11× | 20/20 | 5.75× | 20/20 |
| 32 | 4.04× | 20/20 | 4.18× | 20/20 |
| 1,024 | 1.94× | 18/20 | 1.98× | 20/20 |

Each case pairs XGBoost 3.5.0 `Booster.inplace_predict` with XGBlood `plan.predict` at the same thread budget (one or four). We took the median of three p50 ratios per case on Linux VMs, then the geometric mean across cases. Timings include Python overhead and output allocation. Loading, preprocessing and the first sparse index build are outside the timer.

**Hotel pricing.** In the [original blind test](evidence/unseen/original), XGBlood took 1% longer on hotel pricing at 1,024 rows on one thread and 18% longer on four. We changed how wide models are stored and scored. The [follow-up](evidence/unseen/followup) used those same ten models, so it measures familiar workloads. At 1,024 rows hotel pricing reached 1.38× on one thread and 1.03× on four. The four-thread result was a near tie, with one slower repeat. The [eight earlier tuning workloads](docs/port.md#wide-model-follow-up) won 48/48 medians in the final run.

**Cold start and native calls.** In an [earlier flight-delay experiment](docs/port.md#held-out-cpu-benchmarks), starting Python, loading a model and predicting the first row took 470 ms with XGBlood and 314 ms with XGBoost. Once warm, the single-row speedup was 4.15× in Python and 2.41× through the native APIs. The two APIs do different amounts of input handling.

### Reproduce the benchmarks

From a checkout with the [build prerequisites](#quickstart), run any of these commands. The first run downloads dependencies and datasets.

```sh
make verify-unseen                         # Audit the recorded ten-model runs from raw samples
make reproduce-unseen                      # Train and time the ten models with this checkout
make reproduce BENCH_ARGS="--repeat 3"     # Rerun the eight tuning workloads
```

[Methods, results and limitations](docs/port.md#ten-model-blind-benchmark) · [Wide model comparison](docs/port.md#wide-model-follow-up) · [Interactive charts and demo](docs/index.html) (open locally) · [Earlier synthetic results](docs/port.md#prediction-benchmarks)

## How it works

The [Python API](xgblood/inference/__init__.py) takes a snapshot of the model. The [Blood scorer](inference/packed.blood) packs shallow trees into arrays and stores adjacent children with a single index on deeper trees. It walks eight rows together. The [sparse scorer](inference/sparse.blood) follows a subtree only when a stored feature changes the default path. Both add tree contributions in model order. A [small C extension](inference/arrays.c) passes NumPy buffers to Blood.

With `threads=4`, batches of at least 1,024 rows can use four workers. Smaller batches run serially. Use `plan.predict(rows, output_margin=True)` for raw margins or `plan.predict(rows, out=buffer)` to reuse a writable output array.

## Good to know

- **Column order matters.** If the model stores feature names, the predictor rejects mislabeled or reordered DataFrame columns. NumPy arrays and models without names use positional order. Use a C-contiguous float32 array in training order.
- **Sparse inputs.** Single-output numeric trees can score canonical float32 CSR with int32 indices directly. The first call builds a reusable index. Other sparse formats and [unsupported layouts](docs/port.md#run-an-existing-model) use dense conversion.
- **Early stopping matters.** Pass `estimator.get_booster()` to `prepare` for scikit-learn models. By default it scores every tree. To respect early stopping, prepare `booster[:booster.best_iteration + 1]`. Binary logistic scores are probabilities.
- **The fast path handles numeric splits and scalar leaves.** Categorical splits and per-call base margins use the original Blood predictor. The prepared API excludes linear models and vector leaves.
- **The wider port is experimental.** Training, GPU support and the XGBoost-compatible library have separate [benchmarks](docs/port.md#performance) and [test coverage](docs/port.md#coverage-and-limits). Parts still use C++.

## License and credits

Built by [Context.dev](https://context.dev) with [Blood](https://blood-lang.org). XGBlood adapts algorithms from [XGBoost](https://github.com/dmlc/xgboost/tree/v3.5.0). XGBlood uses the [Apache 2.0 license](LICENSE). See the [XGBoost](XGBOOST-LICENSE) and [Blood](BLOOD-LICENSE) notices.
