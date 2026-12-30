# [![XGBlood by Context.dev](docs/banner.svg)](https://context.dev)

<p align="center">
  <b>Fast CPU inference for XGBoost models, written in <a href="https://blood-lang.org">Blood</a>.</b><br>
  Train with XGBoost. Predict with Blood. No retraining required.
</p>

<p align="center">
  <a href="https://xgblood.context.dev">Website</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="#check-your-model">Benchmark your model</a> ·
  <a href="#prediction-benchmarks">Results</a> ·
  <a href="docs/xgblood.mp4">28-second demo</a> ·
  <a href="docs/port.md">Docs</a>
</p>

XGBlood loads a saved XGBoost tree ensemble and prepares it once for repeated predictions. The original GitHub v0.1.0 Linux wheel was **5.54× faster for one row** across ten models (geometric mean of warm Python calls). [See all batch sizes](#prediction-benchmarks).

## Quickstart

Use **CPython 3.12** on Apple silicon with macOS 15+ or x86-64 Linux with glibc 2.34+. Once published to [PyPI](https://pypi.org/project/xgblood/), install the serving wheel in a fresh environment.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install xgblood==0.1.0
```

Until publication, repository members can download the matching [GitHub release wheel](https://github.com/context-dot-dev/xgblood/releases/tag/v0.1.0) and substitute `python -m pip install ./xgblood-*.whl` for the last command. Registry builds are tested separately, not the binaries used for the archived measurements.

No compiler or XGBoost installation is needed for serving. You can also [build from source](#build-from-source).

```python
from xgblood import load_model

plan = load_model("model.ubj")  # or model.json
scores = plan.predict(rows)
```

Pass a 2D array in training column order. For the fastest dense path use C-contiguous NumPy `float32`. Keep the plan between requests. If you already have a fitted XGBoost estimator or Booster in memory, use `from xgblood import prepare` and `plan = prepare(model)`.

## Check your model

After publication, install the comparison extra with `python -m pip install 'xgblood[verify]==0.1.0'` (on macOS first run `brew install libomp`). In an environment with XGBoost installed, save representative, preprocessed rows with `np.save("test.npy", rows)`. Use the same feature order and missing values you use in production. Both commands run locally.

```sh
xgblood verify model.json --data test.npy
xgblood bench model.json --data test.npy
```

After npm publication, Node 20+ users can run the same commands via the [launcher](npm/README.md). Help needs no Python installation. For verify and bench, activate a matching Python environment or install [uv](https://docs.astral.sh/uv/). When no compatible install is found, uv can download CPython 3.12 and `xgblood[verify]==0.1.0` with its dependencies into an isolated environment. Set `XGBLOOD_PYTHON` to an absolute Python executable path to disable automatic setup. No GitHub login is needed.

```sh
npx xgblood@0.1.0 --help
npx xgblood@0.1.0 verify model.json --data test.npy
npx xgblood@0.1.0 bench model.json --data test.npy
```

**Bench includes verification.** Both commands compare predictions and raw margins with XGBoost on every row. A mismatch outside `rtol=atol=1e-6` stops the command before it reports a speedup. Bench also times 40 paired warm calls per batch size at 1, 32 and 1,024 rows, capped to the input size. Values below 1× mean XGBoost was faster.

| Your model or data | What to do |
| --- | --- |
| Early stopping | Both APIs honor the saved `best_iteration`. Use `--all-trees` and `load_model(path, early_stopping=False)` to match the raw Booster default. |
| Missing values | NaNs work automatically. For a sentinel use `--missing -999` and `plan.predict(rows, missing=-999)`. |
| Sparse rows | Use `scipy.sparse.save_npz("test.npz", csr)` and `--data test.npz`. Absent entries are missing. Stored zeros are values. |
| Multiple threads | Use `--threads 4` for both engines and `load_model(path, threads=4)` for serving. Small batches run serially. |
| Classification | Scores follow the model objective. Binary logistic returns probabilities. Compare with `predict_proba(rows)[:, 1]` for an XGBClassifier. |

<details>
<summary><b>Try it without your own model</b></summary>

After installing the wheel, run this in a fresh directory with the same environment active. Skip the install line if you installed the comparison extra.

```sh
python -m pip install "xgboost-cpu==3.5.0 ; sys_platform == 'linux'" "xgboost==3.5.0 ; sys_platform == 'darwin'"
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

</details>

## Prediction benchmarks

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
