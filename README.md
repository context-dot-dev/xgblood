# [![XGBlood by Context.dev](docs/banner.svg)](https://xgblood.context.dev)

<p align="center">
  <b>Train with XGBoost. Predict with Blood.</b><br>
  Run saved trees on CPU without retraining.<br>
  <a href="#prediction-benchmarks">5.54× faster than XGBoost for warm single-row calls</a> across ten models (original GitHub v0.1.0 Linux wheel).
</p>

<p align="center">
  <a href="LICENSE"><img alt="Apache 2.0" src="docs/readme/license.svg"></a>
  <a href="#quickstart"><img alt="CPython 3.12" src="docs/readme/python.svg"></a>
  <a href="#quickstart"><img alt="Linux · macOS" src="docs/readme/platform.svg"></a>
  <a href="https://blood-lang.org"><img alt="Written in Blood" src="docs/readme/blood.svg"></a>
  <a href="https://pypi.org/project/xgblood/"><img alt="PyPI 0.1.0" src="docs/readme/pypi.svg"></a>
  <a href="https://www.npmjs.com/package/xgblood"><img alt="npm 0.1.0" src="docs/readme/npm.svg"></a>
</p>

<p align="center">
  <a href="https://link.context.dev/linkedingh"><picture><source media="(max-width: 500px)" srcset="docs/readme/linkedin-small.svg"><img alt="Follow us on LinkedIn" src="docs/readme/linkedin.svg"></picture></a>
  <a href="https://link.context.dev/xgh"><picture><source media="(max-width: 500px)" srcset="docs/readme/x-small.svg"><img alt="Follow us on X" src="docs/readme/x.svg"></picture></a>
  <a href="https://link.context.dev/contextgh"><picture><source media="(max-width: 500px)" srcset="docs/readme/context-small.svg"><img alt="Visit Context.dev" src="docs/readme/context.svg"></picture></a>
</p>

<p align="center">
  <a href="https://xgblood.context.dev">Website</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="#check-your-model">Verify</a> ·
  <a href="#prediction-benchmarks">Benchmarks</a> ·
  <a href="#supported-models">Models</a> ·
  <a href="docs/xgblood.mp4">28-second demo</a> ·
  <a href="docs/port.md">Docs</a>
</p>

## Quickstart

**Python** · Use CPython 3.12 on Apple silicon (macOS 15+) or Linux x86-64 (glibc 2.34+).

```sh
pip install xgblood
```

**Node.js 20+** · Explore the CLI without Python.

```sh
npx xgblood --help
```

### Serve predictions

Use your own trusted `model.json` or `model.ubj` and a 2D array of `rows` in training column order.

```python
from xgblood import load_model

plan = load_model("model.json")
scores = plan.predict(rows)
```

Reuse the plan across requests. For the fastest dense path, pass C-contiguous NumPy `float32` rows. Serving needs no compiler or XGBoost installation. If you have a fitted estimator or Booster in memory, use `from xgblood import prepare` and `plan = prepare(model)`.

### Try it without your own model

Install the comparison extra in your Python 3.12 environment. On macOS, run `brew install libomp` first for XGBoost.

```sh
pip install 'xgblood[verify]'
```

Run this in an empty directory to train a small classifier and benchmark it on 4,096 held-out rows. The benchmark checks predictions and raw margins before timing either engine.

```sh
python3.12 - <<'PY'
import numpy as np
import xgboost as xgb

x = np.random.default_rng(42).standard_normal((8192, 8), dtype=np.float32)
train, rows = x[:4096], x[4096:]
data = xgb.DMatrix(train, label=train[:, 0] > train[:, 1], nthread=1)
model = xgb.train({"objective": "binary:logistic", "nthread": 1}, data, 32)
model.save_model("model.json")
np.save("test.npy", rows)
PY
xgblood bench model.json --data test.npy
```

## Check your model

Use the [comparison extra](#try-it-without-your-own-model) and save representative, preprocessed rows with `np.save("test.npy", rows)`. Use the same feature order and missing values you use in production. Both commands run locally.

```sh
xgblood verify model.json --data test.npy
xgblood bench model.json --data test.npy
```

Node.js 20+ users can run the same commands via the [launcher](npm/README.md). Help needs no Python installation. For verify and bench, activate a CPython 3.12 environment with `xgblood[verify]==0.1.0` or install [uv](https://docs.astral.sh/uv/). When no compatible install is found, uv can download CPython 3.12 and `xgblood[verify]==0.1.0` with its dependencies into an isolated environment. Set `XGBLOOD_PYTHON` to an absolute Python executable path to disable automatic setup. On macOS, run `brew install libomp` first.

```sh
npx xgblood verify model.json --data test.npy
npx xgblood bench model.json --data test.npy
```

**Bench includes verification.** Both commands compare predictions and raw margins with XGBoost on every row. A mismatch outside `rtol=atol=1e-6` stops the command before it reports a speedup. Bench also times 40 paired warm calls per batch size at 1, 32 and 1,024 rows, capped to the input size. Values below 1× mean XGBoost was faster.

| Your model or data | What to do |
| --- | --- |
| Early stopping | Both APIs honor the saved `best_iteration`. Use `--all-trees` and `load_model(path, early_stopping=False)` to match the raw Booster default. |
| Missing values | NaNs work automatically. For a sentinel use `--missing -999` and `plan.predict(rows, missing=-999)`. |
| Sparse rows | Use `scipy.sparse.save_npz("test.npz", csr)` and `--data test.npz`. Absent entries are missing. Stored zeros are values. |
| Multiple threads | Use `--threads 4` for both engines and `load_model(path, threads=4)` for serving. Small batches run serially. |
| Classification | Scores follow the model objective. Binary logistic returns probabilities. Compare with `predict_proba(rows)[:, 1]` for an XGBClassifier. |

## Prediction benchmarks

The 5.54× single-row speedup is the geometric mean across ten models for warm Python calls. Cold starts can be slower, as the flight-delay experiment below illustrates. The final column reports the original [GitHub v0.1.0 Linux wheel](https://github.com/context-dot-dev/xgblood/releases/tag/v0.1.0). Registry builds are tested separately and fall outside these measurements.

We froze [the predictor](https://github.com/context-dot-dev/xgblood/commit/d38f4b0f37162e11f842378e2bb0368398ac09af) after tuning on eight workloads. We then trained ten new XGBoost models on real datasets, including electricity demand, grant applications, loan grades, lecture rankings and pet names. **Predictions and raw margins matched exactly on 56,416 held-out rows.**

| Rows per call | [Original blind run](evidence/unseen/original) | [After tuning](evidence/unseen/followup) | [Earlier draft](evidence/unseen/release) | [v0.1.0 Linux wheel](evidence/unseen/final) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 6.11× | 5.75× | 5.13× | **5.54×** |
| 32 | 4.04× | 4.18× | 4.00× | **3.89×** |
| 1,024 | 1.94× | 1.98× | 2.02× | **2.13×** |
| Faster cases | 58/60 | 60/60 | 58/60 | **60/60** |

Only the first run was blind. The [release wheel](docs/port.md#linux-wheel) won 178 of 180 individual comparisons on fresh Linux VMs using the same models and inputs. Use `xgblood bench` to measure your workload.

Each case pairs XGBoost 3.5.0 `Booster.inplace_predict` with XGBlood `plan.predict` at the same thread budget (one or four). We took the median of three p50 ratios per case on Linux VMs, then the geometric mean across cases. Timings include Python overhead and output allocation. Loading, preprocessing and the first sparse index build are outside the timer.

**Large batches.** At 1,024 rows with four threads, the earlier draft lost on grants (0.90×) and storm wind speed (0.88×). The release wheel scored 1.84× and 1.44× respectively. Hotel pricing reached 1.41× on one thread and 1.59× on four. Storms fell to 0.79× in a [separate test with three processes sharing four CPUs](docs/port.md#linux-wheel).

**Cold start and native calls.** In an [earlier flight-delay experiment](docs/port.md#held-out-cpu-benchmarks), starting Python, loading a model and predicting the first row took 470 ms with XGBlood and 314 ms with XGBoost. Once warm, the single-row speedup was 4.15× in Python and 2.41× through the native APIs. The two APIs do different amounts of input handling.

### Reproduce the benchmarks

Repository members can install the original GitHub wheel in a fresh environment. Run these commands in the directory containing the matching wheel.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install ./xgblood-*.whl
```

From a checkout with the [build prerequisites](#build-from-source), run any of these commands. The first run downloads dependencies and datasets.

```sh
make verify-unseen                         # Audit the recorded ten-model runs from raw samples
make reproduce-unseen                      # Train and time the ten models with this checkout
make reproduce BENCH_ARGS="--repeat 3"     # Rerun the eight tuning workloads
```

[Methods, results and limitations](docs/port.md#ten-model-blind-benchmark) · [Wide model comparison](docs/port.md#wide-model-follow-up) · [Interactive charts and demo](docs/index.html) (open locally) · [Earlier synthetic results](docs/port.md#prediction-benchmarks)

## Supported models

XGBlood targets scalar-leaf XGBoost tree ensembles, including regression, ranking, multiclass and parallel trees. The fast paths score numeric splits. Categorical splits with pre-encoded inputs and per-call base margins use ordinary Blood traversal. Linear boosters, vector leaves, training and GPU inference are outside this release.

Only load trusted model files. Named models validate DataFrame column order. Arrays are positional. The CLI cannot detect swapped columns in a NumPy file or incorrect preprocessing shared by both engines. [See input requirements, sparse fallbacks and thread safety](docs/port.md#run-an-existing-model).

## Build from source

Install [Blood 0.0.22](https://github.com/anomalyco/blood/tree/v0.0.22), Make, a C compiler, uv and Python 3.12 headers. On Linux, set `export BLOOD_CC=clang` with Clang installed.

```sh
git clone https://github.com/context-dot-dev/xgblood.git
cd xgblood
uv venv --python 3.12
uv pip install -r requirements-inference.txt
make verify
.venv/bin/python -m xgblood.cli --help
```

The [Python API](xgblood/inference/__init__.py) loads models, the [C extension](inference/arrays.c) checks buffers and the [Blood kernels](src) score rows. See [how it works](docs/port.md#run-an-existing-model) and [wheel builds](docs/port.md#build-and-verify).

[Contributing](CONTRIBUTING.md) · [Security](SECURITY.md) · [Roadmap](ROADMAP.md) · [Third-party notices](THIRD-PARTY.md)

## License and credits

Built by [Context.dev](https://context.dev) with [Blood](https://blood-lang.org). XGBlood adapts algorithms from [XGBoost](https://github.com/dmlc/xgboost/tree/v3.5.0). XGBlood uses the [Apache 2.0 license](LICENSE). See the [XGBoost](XGBOOST-LICENSE) and [Blood](BLOOD-LICENSE) notices.
