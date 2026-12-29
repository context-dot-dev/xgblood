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

On a **1,024-tree** flight delay model, warm single-row Python calls were **4.01–4.15× faster** across the three original Linux runs, before the deep-tree and sparse changes. We trained on January through October 2013 departures from New York City. All 53,991 predictions on November and December flights matched XGBoost in the first run.

Each Python call allocates its output. These [first-run medians](evidence/heldout/run1/flights) compare warm calls to XGBoost 3.5.0 `inplace_predict` and XGBlood `predict` on one logical CPU of a Linux VM (AMD EPYC 9V74).

| Rows | XGBoost 3.5 | XGBlood | Speedup |
| ---: | ---: | ---: | ---: |
| 1 | 148.37 µs | 35.78 µs | 4.15× |
| 32 | 789.18 µs | 396.89 µs | 1.99× |
| 1,024 | 17.97 ms | 12.41 ms | 1.45× |

**Native calls.** Calling the native APIs directly reduced the one-row advantage to **2.41×**. XGBlood took 34.54 µs, TL2cgen 75.93 µs, XGBoost 83.16 µs and Treelite GTIL 172.04 µs. These calls include different amounts of input handling.

**Cold start.** Launching Python, loading the JSON model and scoring the first row took 470 ms with XGBlood and 314 ms with XGBoost. Reuse the plan across requests. In this run, the extra startup cost took about 1,400 single-row calls to recover.

**Eight models on an M5 Max.** XGBlood had lower median latency in all 48 warm Python comparisons across three batch sizes and two thread budgets. At 1,024 rows with four threads, it was 2.98× faster on depth-12 trees and 2.36× faster on sparse reviews. See [all eight models and thread budgets](docs/port.md#eight-model-replication).

**Linux replication.** On each of [three AMD EPYC VMs](docs/port.md#linux-replication-on-boat), all 48 median speedups exceeded 1×. XGBoost won one of the 432 individual comparisons, a four-thread batch of 1,024 diamond prices.

Run `make reproduce` from the checkout to build, train and compare eight CPU workloads against XGBoost 3.5.0. The first run downloads Python dependencies and datasets. Results go to `build/replication/run1.json`. Open [docs/index.html](docs/index.html) locally for the interactive charts and [video](docs/xgblood.mp4).

[Linux results and repeat runs](docs/port.md#held-out-cpu-benchmarks) · [Native benchmark commands](docs/port.md#reproduce-the-held-out-runs) · [Raw samples](evidence/heldout) · [Earlier synthetic results](docs/port.md#prediction-benchmarks)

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
