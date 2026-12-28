# XGBlood implementation and verification

[Back to XGBlood](../README.md) · [Prediction benchmarks](#prediction-benchmarks) · [Build](#build-and-run) · [Test coverage](#coverage-and-limits) · [Training and prediction](#performance)

Run commands from the repository root. In addition to the [prepared CPU predictor](#run-an-existing-model), the partial Blood port of [XGBoost 3.5.0](https://github.com/dmlc/xgboost/tree/v3.5.0) has two entry points.

* **Native XGBoost API.** `make native` builds a shared library named `libxgboost` for the unmodified upstream Python package and C clients. [Blood](../native) handles computation, matrix formats, model serialization and tree dumps. The [C++17 layer](../native/abi.cpp) owns foreign handles and buffers, validates and translates parameters, manages caches, coordinates training, and implements the CPU transport. It uses json-c. Neither Python nor the original XGBoost engine is linked into the library.
* **Direct Blood API.** `make` builds [the numerical core](../src) with a smaller ABI. The [NumPy package](../xgblood) supplies a direct training API and an optional Python adapter for the upstream frontend. The direct runtime needs only NumPy and the compiled Blood library. Blood calls the system math library's single-precision `expf` for upstream-compatible rounding.

The [coverage report](../evidence/native-coverage-linux.json) separates CPU, CUDA and SYCL builds. The native API, direct API and private C++ bridge share the Blood kernels. The C++ bridge, host utilities, device runtimes and language bindings still contain substantial non-Blood code. No benchmark reached the 1,000× goal.

## Run an existing model

For repeated CPU predictions, run `make inference` after installing the build prerequisites and Python headers. This builds a [Blood scorer](../inference/packed.blood) and a small [CPython buffer bridge](../inference/arrays.c). The Linux run used `BLOOD_CC=clang-16 make inference`. UBJSON input also requires `py-ubjson`. The original APIs remain available.

```python
from xgblood.inference import prepare

# booster is a trained xgboost.Booster or xgblood.Booster.
plan = prepare(booster, threads=4)
scores = plan.predict(X)
margins = plan.predict(X, output_margin=True)
plan.predict(X, out=scores)  # reuse a writable float32 output
```

For a file, use `from xgblood.inference import load_model` and `plan = load_model("model.ubj", threads=4)`. JSON works too. With scikit-learn, pass `estimator.get_booster()` to `prepare`. This scores every tree. If early stopping selected a shorter prefix, slice the booster before preparing it. Predictions follow the booster objective, so a binary logistic model returns probabilities. The plan owns a snapshot. Prepare it again after changing the model.

Use C-contiguous float32 rows in training column order. The plan does not validate column names. Reordering a DataFrame can silently change the result. Sparse inputs are densified. The plan handles scalar-leaf tree ensembles, including multiclass, parallel trees and dropout weights. It reuses the direct predictor for categorical masks, per-call base margins and empty ensembles. The native API remains the broader choice for vector leaves, linear models, explanations and GPU execution.

The scorer packs shallow trees into arrays once, keeps child links for deep or sparsely populated trees, and preserves the model's floating-point addition order. It traverses eight rows together. A thread budget above one allows Blood workers to score disjoint row ranges for batches of at least 1,024 rows. Small batches stay serial. Concurrent callers can share the plan with separate output buffers.

### Prediction benchmarks

Each entry is the median of four per-model speedups over XGBoost 3.5.0 `inplace_predict` with the same CPU thread budget. Each speedup divides the upstream median latency by the prepared median latency including output allocation. The [summary](../evidence/inference-summary.json) also compares the original single-threaded Blood predictor. The four models cover binary classification, depth-ten regression, regression with 25% missing inputs, and multiclass classification.

| Platform and threads | One row | 32 rows | 4,096 rows | 65,536 rows |
| --- | ---: | ---: | ---: | ---: |
| [M5 Max, 1](../evidence/inference-benchmark.json) | 12.94× | 5.32× | 2.00× | 1.87× |
| [M5 Max, 4](../evidence/inference-benchmark-threads4.json) | 13.25× | 6.19× | 2.07× | 1.85× |
| [Linux AMD, 1](../evidence/inference-benchmark-linux.json) | 28.37× | 10.15× | 1.57× | 1.41× |
| [Linux AMD, 4](../evidence/inference-benchmark-threads4-linux.json) | 34.31× | 10.51× | 1.91× | 1.61× |

For the binary model on the Mac, one thread took 20.46 µs upstream, 7.54 µs with the original Blood API and 1.38 µs with the prepared plan. With four threads and 65,536 rows, time fell from 4.33 ms upstream to 2.46 ms. At one thread, the original Blood API still beat the prepared plan on large binary and multiclass batches on both hosts. With four threads the prepared plan beat both baselines in every measured case. Single-row ratios include Python dispatch and buffer handling.

The [harness](../inference/benchmark.py) times warmed calls over rotating input arrays in randomized engine order. It checks outputs and raw margins against new upstream predictions and records the individual samples, p50 and p95. Across the four batch sizes it measured 257, 129, 61 and 41 calls per engine. All timed model comparisons matched exactly. The one-time packing step took 0.047–0.839 ms after loading a direct model, with 32–768 KiB of extra tree storage plus the model snapshot. Converting a live upstream model through JSON also incurs serialization and parsing costs.

The Linux host was an eight-vCPU Context Modal sandbox. Inputs and models match across thread budgets within each platform. Each platform trained its own models, and some model hashes differ across platforms. The workloads informed tuning. Timing used the direct Booster input to `prepare`. The live Booster overload and UBJSON loader were added afterward and verified separately with the same scoring code and binaries.

The [Mac](../evidence/inference-verify.json) and [Linux](../evidence/inference-verify-linux.json) verification runs checked 16 models at split boundaries, with NaNs, repeated rows, concurrent callers, custom margins, output buffers and changes to the source arrays. The [Mac](../evidence/inference-interchange.json) and [Linux](../evidence/inference-interchange-linux.json) interchange runs checked 31 live models and their JSON and UBJSON files. Maximum absolute error versus upstream was 1.20e-7 or less.

### Reproduce prediction benchmarks

Install the [quickstart dependencies](../README.md#quickstart). On an unchanged checkout, check the archived library and input hashes across thread counts and regenerate the summary from the recorded samples.

```sh
.venv/bin/python -m inference.report
git diff --exit-code -- evidence/inference-summary.json
```

Run fresh measurements in a separate copy. Both platforms write the same filenames, and the summary script treats unsuffixed files as macOS. On Linux with Clang 16, set `export BLOOD_CC=clang-16` before building.

```sh
(
  set -eu
  scratch=$(mktemp -d)
  py="$PWD/.venv/bin/python"
  git archive HEAD | tar -x -C "$scratch"
  cd "$scratch"
  make inference PYTHON="$py"
  "$py" -m inference.verify
  "$py" -m inference.interchange
  "$py" -m inference.benchmark
  "$py" -m inference.benchmark --threads 4
  echo "$scratch/evidence"
)
```

Read the new `inference-benchmark.json` and `inference-benchmark-threads4.json` in the printed directory. The copy also contains the original Linux archives and summary. To generate a new cross-platform summary, collect the four new files from each host (verify, interchange and both benchmarks) together in one scratch copy’s `evidence/` directory. Add `-linux` before `.json` on the four Linux files and run `"$py" -m inference.report` from that copy with `py` set to the absolute path of the virtual environment’s Python.

## Build and run

Use [Blood 0.0.22](https://github.com/anomalyco/blood/tree/v0.0.22), a system linker, Make and Python 3.12. Run from the repository root. The build generates a shared library and C header in `build/`.

```sh
uv venv --python 3.12
uv pip install numpy==2.5.5
make
.venv/bin/python - <<'PY'
import numpy as np
import xgblood

x = np.arange(40, dtype=np.float32).reshape(20, 2)
model = xgblood.train(x, x[:, 0] ** 2, num_boost_round=24, max_depth=3)
model.save_model("build/example.json")
restored = xgblood.load_model("build/example.json")
print(restored.predict(x[:3]))
PY
```

The direct API supports scalar-leaf ensembles, including multiple output groups. For the broader upstream Python API, use the native build. Install a C++17 compiler, pkg-config and the json-c development headers. The first build fetches the pinned upstream source and checks its revision. This stages a separate Python package under `build/` and leaves the installed reference wheel intact.

```sh
uv pip install -r requirements.txt -r requirements-upstream.txt
make native
.venv/bin/python -c 'import native_python; native_python.prepare()'
PYTHONPATH=build/native-python .venv/bin/python -c 'import xgboost as xgb; assert xgb.build_info()["BLOOD"]'
```

## Verify

The [acceptance criteria](../correctness.md) distinguish training from importing a trained model. Install Graphviz with `dot` on PATH for the plotting tests. The first upstream run clones the v3.5.0 tag and checks its commit against the pin in [upstream.py](../upstream.py).

```sh
uv pip install -r requirements.txt -r requirements-upstream.txt
make verify-native
.venv/bin/python native_python.py
uv pip install --target .work/extras --no-deps -r requirements-extras.txt
XGBLOOD_EXTRAS=1 .venv/bin/python native_python.py --full
.venv/bin/python native_benchmark.py --repeats 5 --output build/native-local.json
.venv/bin/python native_benchmark.py --repeats 5 --threads 4 --output build/native-local-threads4.json

# Distributed Python suites on Linux, Java 21 for Spark
uv pip install --target .work/extras --no-deps -r requirements-dask.txt
XGBLOOD_EXTRAS=1 .venv/bin/python native_python.py --dask
uv pip install -r requirements-spark.txt
.venv/bin/python native_python.py --spark

# Separate direct API and adapter checks
make verify
make upstream
XGBLOOD_EXTRAS=1 make upstream
make benchmark

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 XGBLOOD_EXTRAS=1 .venv/bin/python upstream.py --dask
```

* `make verify-native` checks all 99 declarations in the public header against exported symbols. Six CUDA entry points report a CPU-only error. It compiles the upstream basic, inference and external-memory C demos unchanged. A separate [C exchange test](../native/e2e.c) trains independently, exchanges JSON and UBJSON in both directions and compares six prediction modes including leaf IDs, contributions and interactions. The binaries and oracle run in separate processes. See [macOS](../evidence/native.json) and [Linux](../evidence/native-linux.json).
* [native_python.py](../native_python.py) checks every Python source file against the pinned package. Each pytest worker [checks the loaded shared object](../native/audit.py) and rejects the adapter. The default nine-file run has 225 cases, already included in the full Python suite. Run the full suite with extras to include Modin and SHAP.
* On Linux with CMake, GoogleTest and GoogleMock development packages, run `.venv/bin/python native/public_tests.py --upstream` and `.venv/bin/python native/public_tests.py`. [Eight cases](../evidence/native-public-linux.json) from the upstream C API GoogleTest file can run against opaque handles. The runner extracts those test bodies unchanged and checks engine imports. Six use only the public API and two also exercise a C++ error helper. The other eight require internal types, helper code or CUDA.
* [Cross-platform checks](../cross_verify.py) use the upstream model script. Run `.venv/bin/python cross_verify.py --cuda train build/interop-gpu.ubj` with the [Linux CUDA library](../evidence/cuda-cross-train-linux.json), transfer the trusted UBJ and pickle files along with the training report to macOS, then run `.venv/bin/python cross_verify.py --cuda inference build/interop-gpu.ubj` with the [macOS CPU library](../evidence/cuda-cross-inference-darwin.json). Compare both artifact hashes.

* `make verify` trains independent models and compares splits, thresholds, leaf assignments, raw margins, predictions and model round trips. It also exercises sampling, weighting, custom objectives, callbacks, metrics, loss-guided growth, local workers, categorical data, ranking, survival, SHAP and invalid inputs. The [randomized run](../evidence/random.json) covers 1,000 reproducible seeds and three objectives. All results are written under [evidence](../evidence).
* `make upstream` runs the complete upstream `tests/python` directory. The staged package changes only the native loader assignment in `_c_api.py`. Every pytest worker [checks the backend](../xgblood/audit.py). The tests themselves are unchanged. The extras use a separate pandas version for Modin and enable Dask and SHAP. The all-reduce test needs substantial memory across four worker processes. Use 16 GB or more on Linux.
* `make benchmark` checks the frozen inputs and upstream output hashes in [before.json](../evidence/before.json) before timing. Those hashes depend on the platform and library versions. To establish a new baseline on a different machine, save the existing file elsewhere and run `.venv/bin/python reference.py` first. The output includes individual samples, first-call timings, setup, model conversion and import costs. Run benchmarks without concurrent tests.

The full CPU Python suite contains 803 tests with extras enabled. Each report includes the tested source hash. Two tests marked as expected failures passed on both systems, one for Modin and one for SHAP.

| Upstream Python suite | Passed | Unexpected pass | Skipped | Failed or error |
| --- | ---: | ---: | ---: | ---: |
| [Native Linux x86-64](../evidence/native-python-full-linux.json) | 801 | 2 | 0 | 0 |
| [Native macOS arm64](../evidence/native-python-full.json) | 797 | 2 | 4 | 0 |
| [Adapter Linux x86-64](../evidence/upstream-extras-linux.json) | 801 | 2 | 0 | 0 |
| [Adapter macOS arm64](../evidence/upstream-extras.json) | 797 | 2 | 4 | 0 |

Linux ran the float128 view, IPv6 tracker, socket error, and tracker timeout cases skipped on macOS. The native Linux run used two pytest workers, 8 vCPUs, 16 GB RAM and `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`. Each worker checked the shared library hash. An earlier 8 GB machine ran out of memory. For the Linux performance comparisons, install `xgboost-cpu==3.5.0` in place of the full wheel.

The optional adapter is sensitive to resource contention. [Earlier adapter runs](../evidence/adapter-retries-linux.json) hit the unchanged 60-second parallel grid-search timeout twice on one Linux VM. An all-reduce worker received SIGKILL on the 8 GB VM with both two and four pytest workers. The grid-search demo passed in 32.41 seconds when run alone. Two fresh 16 GB VMs passed the full Linux adapter suite with identical results, one using four pytest workers and one using two. The Python adapter can use fewer concurrent pytest workers with `XGBLOOD_TEST_WORKERS=2 XGBLOOD_EXTRAS=1 make upstream`. This changes test scheduling only.

The native library passed [81 Dask cases](../evidence/native-python-dask-linux.json) and [48 Spark cases](../evidence/native-python-spark-linux.json). The separate adapter runs passed [81 Dask cases](../evidence/dask-extras-linux.json) and [48 Spark cases](../evidence/spark-extras-linux.json), including Spark Connect. Upstream unconditionally skips two Dask worker-loss and restart tests. Both passed in a [separate run](../evidence/native-worker-loss-linux.json) with just those skip markers removed at collection. Run `PYTHONPATH=.work/extras XGBLOOD_EXTRAS=1 .venv/bin/python native_worker_loss.py` to reproduce it. The [CUDA Spark run](../evidence/cuda-spark.json) passed all seven GPU-only cases. The [GPU Dask run](../evidence/cuda-dask.json) passed 36 cases. These tests use local processes, so they do not establish multi-host reliability.

The [custom objective check](../native/custom_e2e.py) compares independent fits and imported models on numeric and categorical inputs with one and three targets. All six cases matched upstream leaf assignments and margins exactly on [Mac](../evidence/native-custom-darwin.json) and [Linux](../evidence/native-custom-linux.json). Run `.venv/bin/python native/custom_e2e.py` after building the native library.

### Reproduce the large parity run

The [Linux comparison](../evidence/random-linux.json) covers 100,000 independent fits across seeds 98,761 through 198,760. Across 32,706,340 nodes, every checked split feature, threshold, default direction, child and held-out leaf ID matched. The largest absolute prediction difference was 1.20 × 10⁻⁷ or less. The first 24,000 cases informed rounding fixes. The latest four-shard run reused the same 100,000 seeds, so it is a regression check. These randomized cases cover squared error, logistic and multiclass soft probabilities with variations in weights, cardinality, missingness, row count, depth and bin count.

Run `.venv/bin/python e2e_random.py --count 100000 --workers 4` locally, or use `.venv/bin/python boat_verify.py --machines 4 --count 100000` with an authenticated Boat CLI. The latter creates temporary Linux machines with four worker processes each, consumes Boat starts, uploads the port and harness without user environment secrets, verifies contiguous seed coverage, writes the result and requests shutdown. The recorded run used four shards of 25,000 seeds each.

The [R run](../evidence/r-linux.json) passed all 174 testthat cases with 1,909 assertions, no skips and one warning when reading `best_iteration` after zero-round training. Run `.venv/bin/python r_verify.py` on Linux after `make native`, with R 4.3 or later, development headers, the R package dependencies and RhpcBLASctl. The [R bridge](../r/bridge.cc) links the R frontend and its upstream JSON and array helpers to the port.

The [documentation run](../evidence/docs-linux.json) passed 44 Sphinx doctests across five tutorials using the same native library for Python and five R sessions. The build emitted nine warnings about missing Doxygen targets and R vignette links. Install the pinned checkout’s `doc/requirements.txt` and the R dependencies above plus DirichletReg and testthat, then run `.venv/bin/python doc_verify.py`. The recorded run used Sphinx 9.1.1 and R 4.3.3.

All 174 JVM cases passed, including 67 Java, 18 Scala, 83 Spark and six examples covering Spark and Flink. The [JVM harness](../jvm_verify.py) builds the JNI frontend on Linux x86-64 with JDK 21, Maven, CMake, g++ and binutils. Run `.venv/bin/python jvm_verify.py` after `make native`. It replaces one private learner cast in the staged JNI code with a CPU context for custom gradients. Test sources are unchanged. See the [JVM report](../evidence/jvm-linux.json).

## Coverage and limits

Run `.venv/bin/python native_coverage.py` to reconcile the [reports](../evidence/native-coverage-linux.json) with the pinned source revision. The Linux CPU Python, Dask, Spark, R, JVM, C API and private C++ suites used the same native library. Device suites use different libraries and overlap with CPU cases. A file counts as represented when a case in it ran. This check alone cannot establish coverage of every configuration.

Across the CPU, SYCL, CUDA and CUDA with NCCL profiles, 1,489 of 1,492 distinct GoogleTest names passed at least once. [Three GPU host-memory tests](https://github.com/context-dot-dev/xgblood/issues/1) remain skipped. The coverage check rejects additional missing cases and test source files without a collected case.

The private [CPU GoogleTest build](../evidence/cpp-private-linux.json) passed the same 819 enabled tests as [upstream](../evidence/cpp-reference-linux.json). The [disabled exhaustive JSON check](../evidence/cpp-exhaustive-linux.json) passed separately using upstream host utilities. The eight public cases and [154-case subset](../evidence/cpp-linux.json) overlap with the full suite. The [TCP check](../evidence/cpp-workers-linux.json) uses three independent worker processes. The [projected-gradient comparison](../evidence/cpp-projected-linux.json) checks 14 trees against upstream.

The [instrumented build](../evidence/cpp-observed-linux.json) recorded calls into 127 Blood functions from 449 of the 819 enabled tests. This includes calls from fixture setup. The other 370 had no observed parent-process entry. The test executable links the [private bridge](../private_api) and 25 upstream host support and test sources, including JSON, networking and threading. Many tests directly instantiate upstream C++ headers.

To reproduce on Linux, install Ninja, CMake, g++, GoogleTest, GoogleMock, json-c and the build prerequisites above. Use a clean checkout of the pinned upstream source. The reference executable and port link separately.

```sh
make native
.venv/bin/python private_verify.py --reference
.venv/bin/python private_verify.py
.venv/bin/python private_verify.py --observe
OMP_NUM_THREADS=8 .venv/bin/python private_verify.py --exhaustive
.venv/bin/python cpp_verify.py --worker-probe
.venv/bin/python cpp_projected.py
```

Blood implements histogram, approximate and exact tree building, split constraints, row and feature sampling, linear updates, scalar and vector leaves, DART dropout, objectives, metrics, tree prediction and explanations. The adapter supplies Python-side support for DMatrix, estimators, callbacks, JSON and UBJSON, plus local tracker and collective operations. Loss-guided histogram growth uses a priority queue ordered by gain and node ID.

CPU training is serial. Explicit thread budgets above one allow large batches to use parallel row ranges for prediction. Sparse inputs become dense and memory-mapped external data still requires in-memory training buffers. The loopback transport uses a private protocol and gathers row partitions on each worker. It cannot interoperate with upstream distributed workers. Some accelerator paths stage data on the host. Multi-host operation, all legacy formats and exact sampling streams across standard libraries remain unverified. The direct API limits explicit positive depths to 16 and supports 0 for unrestricted depth.

## Performance

### Native XGBoost API

The [three-way comparison](../evidence/native-comparison.json) uses the XGBoost 3.5.0 wheel, [the previous port](https://github.com/context-dot-dev/xgblood/commit/a7e83eb0f5b6a81e09d2a477eff28e12b4e6d617) and this build. Each runs in a separate Python process. The [harness](../native_benchmark.py) verifies the input hashes and fitted predictions, raw margins, and leaf IDs before timing. All three engines predict from the same upstream UBJ model. A training trial includes matrix creation and binning. A fresh prediction trial excludes matrix construction, and a warm prediction can use cached results. The held-out fifth supplies the prediction inputs. These datasets informed tuning.

Each engine ran 12 warmed samples per workload covering all six timing orders twice. Each Mac row uses one run. Each Linux row uses three separate Boat VMs with eight vCPUs and 16 GB each. For each workload, take the ratio of median times on each machine, then the median ratio across machines. The table gives the median across 13 equally weighted workloads. Ratios above one favor the current port. Raw sample times, counts of workloads won and ranges across machines are in the linked reports.

| Machine and thread budget | Training vs upstream | Training vs previous | In-place batch vs upstream | In-place batch vs previous | Batch wins vs upstream |
| --- | ---: | ---: | ---: | ---: | ---: |
| [M5 Max, 1](../evidence/native-benchmark.json) | 2.19× | 1.01× | 1.68× | 1.22× | 12/13 |
| [M5 Max, 4](../evidence/native-benchmark-threads4.json) | 4.02× | 0.99× | 1.70× | 1.10× | 12/13 |
| Linux, 1 ([1](../evidence/native-benchmark-linux.json), [2](../evidence/native-benchmark-linux-run2.json), [3](../evidence/native-benchmark-linux-run3.json)) | 2.44× | 1.03× | 1.23× | 1.32× | 13/13 |
| Linux, 4 ([1](../evidence/native-benchmark-linux-threads4.json), [2](../evidence/native-benchmark-linux-threads4-run2.json), [3](../evidence/native-benchmark-linux-threads4-run3.json)) | 1.92× | 1.01× | 1.14× | 1.47× | 9/13 |

The largest workload trains 50 rounds on 100,000 rows and 48 columns, then predicts 25,000 rows. Times in milliseconds are medians per engine, including Python dispatch. Both four-thread training runs lost to upstream. The current CPU trainer runs serially. Batched prediction uses eight-row traversal and can borrow contiguous float32 inputs during synchronous calls.

| Machine and threads | Train upstream | Train previous | Train current | Batch upstream | Batch previous | Batch current |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| M5 Max, 1 | 728.26 | 448.83 | 444.06 | 6.85 | 6.26 | 3.58 |
| M5 Max, 4 | 325.63 | 545.40 | 552.27 | 2.67 | 2.68 | 1.42 |
| Linux, 1 | 1105.00 | 555.60 | 549.17 | 7.69 | 10.68 | 6.42 |
| Linux, 4 | 422.22 | 633.43 | 630.80 | 2.72 | 5.63 | 2.67 |

### Three workloads added after CPU tuning

I froze the CPU code before generating these workloads. The first generator produced different input hashes across platforms. The measurements below use seeded integers scaled by a power of two, and the coverage script verifies matching input hashes across all four runs. Each workload trains 24 rounds and predicts on an additional 25% as many rows. Fitted predictions, raw margins and leaf IDs matched upstream exactly on each machine. Each cell shows training speedup followed by in-place batch speedup versus upstream. Each machine ran 12 trials per workload.

| Machine and threads | Binary, 20,000 × 96 | Regression, 150,000 × 12 | Three classes, 40,000 × 40, 35% missing |
| --- | ---: | ---: | ---: |
| [M5 Max, 1](../evidence/native-benchmark-holdout-comparison.json) | 1.91× / 1.94× | 1.31× / 1.85× | 0.75× / 3.79× |
| [M5 Max, 4](../evidence/native-benchmark-threads4-holdout-comparison.json) | 0.65× / 1.14× | 0.49× / 1.72× | 0.32× / 3.49× |
| [Linux, 1](../evidence/native-benchmark-linux-holdout-comparison.json) | 1.81× / 1.03× | 1.18× / 1.28× | 1.03× / 3.46× |
| [Linux, 4](../evidence/native-benchmark-linux-threads4-holdout-comparison.json) | 0.66× / 0.41× | 0.47× / 1.00× | 0.39× / 2.00× |

All six four-thread training comparisons favored upstream. The current port trains serially. Four-thread Linux prediction on the wide binary model took 0.887 ms, down from 1.487 ms in the previous port. Upstream took 0.363 ms.

### Matrix construction and reproduction

The [quantile benchmark](../evidence/native-quantile-comparison.json) measures just matrix construction on the Mac. It uses 65,536 × 16 float32 data with missing values, weighted groups of 64 rows, 128 bins and one thread. All three engines produced identical cuts. Medians across 30 trials were 86.74, 42.79 and 38.77 ms for fresh cuts, in upstream, previous and current order. With a reference matrix built on the same input outside the timer, they took 25.09, 6.45 and 3.47 ms. The 7.24× ratio applies only to reference reuse.

To reproduce, start in a Git checkout with the native build prerequisites above. Runs with `--previous` write files ending in `-comparison.json`. Save each run under a separate name before repeating. The final command summarizes the three archived one-thread Linux runs. For a Linux comparison use the CPU wheel. The optional [16-row experiment](../native_tuning.py) uses a separate build and [passed the same Linux Python inventory](../evidence/native-lanes16-python-linux.json).

```sh
git worktree add --detach .work/before a7e83eb0f5b6a81e09d2a477eff28e12b4e6d617
make -C .work/before native PYTHON="$PWD/.venv/bin/python"
make native
previous=$(find .work/before/build/native -name 'libxgboost.*' -type f)
.venv/bin/python native_benchmark.py --previous "$previous" --repeats 12
.venv/bin/python native_benchmark.py --previous "$previous" --repeats 12 --threads 4
.venv/bin/python native_benchmark.py --previous "$previous" --repeats 12 --holdout --output build/holdout.json
.venv/bin/python native_benchmark.py --previous "$previous" --repeats 12 --holdout --threads 4 --output build/holdout-threads4.json
.venv/bin/python native/quantile_benchmark.py --previous "$previous" --cycles 5
.venv/bin/python native_benchmark.py --summarize evidence/native-benchmark-linux{,-run2,-run3}.json
```

### Direct API

Each row uses one machine and nine warmed trials per workload. All 13 workloads carry equal weight. Ratios above one favor Blood.

| One thread, 13 cases | Training | Batch vs in-place | Batch vs resident DMatrix | One row vs in-place |
| --- | ---: | ---: | ---: | ---: |
| [M5 Max](../evidence/benchmark.json) | 2.32× | 2.19× | 1.84× | 3.64× |
| [Linux VM](../evidence/benchmark-linux.json) | 2.78× | 2.58× | 1.64× | 4.46× |

The two largest cases use 32 and 50 rounds respectively. Batch times use the held-out fifth of each dataset and upstream in-place prediction.

| Time in ms | Training rows × features | XGBoost train | Blood train | XGBoost batch | Blood batch |
| --- | --- | ---: | ---: | ---: | ---: |
| M5 Max | 52,428 × 32 | 146.61 | 71.40 | 2.26 | 1.20 |
| M5 Max | 100,000 × 48 | 735.80 | 438.43 | 6.58 | 3.44 |
| Linux VM | 52,428 × 32 | 449.78 | 226.13 | 5.42 | 3.96 |
| Linux VM | 100,000 × 48 | 2043.65 | 1466.41 | 15.69 | 11.98 |

Excluding the three small edge cases, median training speedups were 2.22× on the Mac and 2.61× on Linux. Median batch speedups versus in-place prediction were 1.99× and 1.85× respectively. The [earlier eight-VM comparison](../evidence/benchmark-replicates-linux.json) measures the previous build. The [Linux baseline](../evidence/before-linux.json) and Mac baseline have identical input hashes. Upstream output hashes are checked separately on each platform.

The Mac used an Apple M5 Max, Python 3.12.14, NumPy 2.5.5 and Blood 0.0.22 at release optimization level 3. Both Python APIs start training from raw arrays. Upstream constructs a DMatrix and calls train. Both include binning. Prediction uses identical upstream-trained trees and held-out rows. The in-place comparison includes API overhead. The resident DMatrix comparison supplies the equivalent base margin to force fresh computation. Trial order alternates. The [13 workloads](../fixtures.py) include three small edge cases. Their ratios carry equal weight in the median. See [raw measurements](../evidence/benchmark.json).

### FTLC

[FTLC](https://rysana.com/ftlc) compiles C and C++. The [separate experiment](../ftlc_experiment.py) emitted C++ tree predictors and compiled identical source with Apple Clang 21 and FTLC 0.4.28 on macOS arm64. All three predictors reproduced upstream raw margins bit for bit. FTLC built and linked them 8.2–30.7× faster. Prediction took 42–53% more CPU time with FTLC. On [Linux x86-64](../evidence/ftlc-linux.json), FTLC built the predictors 8.0–13.3× faster than Clang 18.1.3 and took 9–79% more CPU time to predict. This makes it interesting for short-lived model compilation. FTLC 0.4.28 rejected the shared-library link on macOS, so these results apply only to standalone predictors. Run `FTLC=/path/to/ftlc make ftlc` to reproduce the [measurements](../evidence/ftlc.json).

## Research and attribution

[50 searches](../research/queries.txt) returned 499 results covering 434 distinct URLs. [DeepSeek reports](../research/reports.json) used search excerpts, so they are leads to check against the implementation. DeepSeek V4.1 Flash ran through Morph and OpenCode. Neon and Carbon were unavailable in the authenticated OpenCode session. The [synthesis](../research/synthesis.md) used GPT-6.3 Astra at xhigh, with an additional [OpenCode review](../research/opencode-review.txt). Useful sources include the [XGBoost paper](https://arxiv.org/abs/1603.02754v3), [FastBDT](https://arxiv.org/abs/1609.06119v1), [histogram boundaries](https://github.com/dmlc/xgboost/discussions/11207) and [lleaves](https://siboehm.com/articles/21/lleaves).

The port adapts algorithms and behavior from XGBoost contributors. See [XGBOOST-LICENSE](../XGBOOST-LICENSE) for the upstream Apache 2.0 license.

## SYCL CPU

The Linux build uses AdaptiveCpp's OpenMP CPU device with system USM. Its SYCL kernels call Blood directly. Columns are sketched in parallel, rows are binned and predicted in parallel, and tree growth within each boosting round stays serial. Select `device="sycl"`, `"sycl:cpu"`, or `"sycl:cpu:0"`. GPU requests fail on this backend. The upstream GPU-ID test only exercises its training branch if `sycl-ls` reports an OpenCL GPU, which the CPU test machine lacks.

Install the native build dependencies, Boost.Context, Boost.Fiber, CMake, Ninja, and the Python test dependencies including Dask. The tested AdaptiveCpp revision was `883b0e11b11fc59f37fa69e40c18446fcad03c50`. From the repository root run

```sh
git clone --depth 1 --branch v25.02.0 https://github.com/AdaptiveCpp/AdaptiveCpp.git build/acpp
cmake -S build/acpp -B build/acpp-build -G Ninja -DCMAKE_INSTALL_PREFIX="$PWD/build/acpp-install" \
  -DACPP_COMPILER_FEATURE_PROFILE=none -DWITH_CUDA_BACKEND=OFF -DWITH_ROCM_BACKEND=OFF
cmake --build build/acpp-build --parallel 6
cmake --install build/acpp-build
export PATH="$PWD/build/acpp-install/bin:$PATH"
make -f sycl/Makefile verify-sycl
.venv/bin/python native_benchmark.py --sycl
```

All 11 upstream Python SYCL tests passed on the OpenMP CPU device. The [verification record](../evidence/sycl-linux.json) includes additional checks for actual queue submissions and CPU equivalence. The [benchmark](../evidence/sycl-benchmark-linux.json) uses four threads for both the upstream CPU wheel and the SYCL build, with the same held-out inputs and upstream-trained UBJ models. Across 13 workloads with three trials each, median speedups were 1.24× for training and 0.62× for in-place batch prediction on a Context Modal CPU sandbox.

The [private SYCL build](../evidence/sycl-cpp.json) passed 904 enabled GoogleTests, including the 819 CPU cases. The [upstream executable](../evidence/sycl-cpp-reference.json) passed 902 and failed the two tree expansion tests for loss-guided and depth-wise growth. Both executables ran the same test sources. The candidate links no upstream SYCL plugin objects. [Its DPC++ adapters](../sycl/private) use queue operations and host transfers to run Blood calculations on the CPU. The atomic and block histogram settings use the same deterministic host implementation.

Use the Linux GoogleTest dependencies, Intel DPC++ 2026.3, oneDPL, Intel OpenMP and an OpenCL CPU device. Put `icpx` on PATH and the Intel runtime libraries on LD_LIBRARY_PATH. The reference command records failures so the next command can check the entire case inventory.

```sh
OMP_NUM_THREADS=2 .venv/bin/python sycl_cpp_verify.py --reference
OMP_NUM_THREADS=2 .venv/bin/python sycl_cpp_verify.py
```

## CUDA

The [CUDA library](../cuda/Makefile) uses the CUDA driver to run PTX compiled from [Blood kernels](../cuda/kernels/main.blood). It accelerates histogram construction and reduction, prediction, leaf caching and explanations. Model orchestration, portions of data preparation and some numerical paths still execute on the CPU. [The launch check](../cuda_verify.py) verifies kernel calls on device inputs. Passing a CUDA test alone does not establish GPU execution for every operation.

For the CUDA Python runs, install the Python dependencies above, CuPy, cuDF and the LLVM binding described under Distributed CUDA. The [benchmark](../cuda/benchmark.py) additionally needs the CUDA XGBoost wheel installed into `.work/wheel`. The following commands build the library, check CUDA execution, replay each recorded pytest invocation, then benchmark the two libraries in separate processes.

```sh
NCCL_HOME=$(python -c 'import nvidia.nccl; print(nvidia.nccl.__path__[0])')
PYTHONPATH="$PWD/build/llvm" make -f cuda/Makefile native-cuda PYTHON=python NCCL_HOME="$NCCL_HOME"
python cuda_verify.py
python cuda_verify.py --full
python cuda_verify.py --check-reports
python -m pip install --target .work/wheel --no-deps xgboost==3.5.0
python cuda/benchmark.py
```

All 374 [independently collected cases](../evidence/cuda-collection.json) passed on CUDA library `09d65fafb3ca`. The nine groups ran across two pairs of L4 GPUs with Hypothesis seed 2026 and the visible device order reversed for the second process on each pair. On an earlier build, a [separate generated input](../evidence/cuda-linear-replay.json) broke the monotone MAE expectation of the GPU linear coordinate test on both the unmodified wheel and Blood. That counterexample remains reproducible.

On one NVIDIA L4, [the same Python build](../evidence/cuda-benchmark.json) took 95.01 ms to train 16 rounds of depth-five trees on a prebuilt 16,384 × 24 matrix, compared with 21.59 ms upstream. Training RMSE was 0.386 for Blood and 0.394 upstream. For 262,144 × 24 CuPy inputs and the same upstream model, median synchronized in-place prediction took 0.722 ms versus 0.814 ms upstream. Predictions matched exactly. The medians use five fits and 21 predictions after one warm-up call each.

### CUDA GoogleTests

Use a CUDA 12.9 development environment with two visible devices, CMake, Ninja, g++, GoogleTest and GoogleMock. The L4 runs used compute capability 8.9. The NCCL profile also needs the shared NCCL library and development headers. Run the two `--oom` commands only on an idle GPU. They exercise an upstream disabled allocator test that deliberately requests four times the available device memory and checks that allocation fails.

```sh
python cuda_cpp_verify.py --reference --arch 89
python cuda_cpp_verify.py --arch 89
python cuda_cpp_verify.py --reference --nccl --arch 89
python cuda_cpp_verify.py --nccl --arch 89
python cuda_cpp_verify.py --oom
python cuda_cpp_verify.py --nccl --oom
```

The [candidate](../evidence/cuda-cpp.json) and [reference](../evidence/cuda-cpp-reference.json) each registered 1,365 cases including CPU tests, passed 1,358, skipped five and disabled two. The CPU run covers the two IPv6 socket cases. Three ELLPACK cases need HMM or ATS. [Driver probes](../evidence/cuda-pageable.json) reported no pageable memory support on the available T4, A10, L4, L40S, A100, H100, B200 and B300 instances. Both disabled cases passed separately in [CUDA allocation](../evidence/cuda-cpp-oom.json) and [CPU exhaustive JSON](../evidence/cpp-exhaustive-linux.json) runs.

The [NCCL build](../evidence/cuda-cpp-nccl.json) adds 42 cases to that same inventory and exercises the distributed bodies of the quantile checks. It passed 1,400 of 1,407 cases with the same five skips and two disabled tests. The [reference](../evidence/cuda-cpp-nccl-reference.json) matched all 1,407 statuses using the same shared NCCL 2.25.1 library. The [allocator check](../evidence/cuda-cpp-nccl-oom.json) also passed on this pair. The NCCL profile links upstream NCCL transport objects, uses device channels for variable-length gathers and keeps the worker’s per-operation deadline separate from the tracker control connection. The control connection uses the upstream default timeout, which can extend waits during teardown.

The CUDA C++ profiles use library `9d6137c1e684` built without the Python profile’s NCCL option. They compile the pinned test files unchanged. [Private Blood kernels](../cuda/private/kernels/main.blood) handle quantisation, row IDs, sampling, histogram updates, split prefixes, categorical scores, interaction masks, class histograms and leaf calculations. [The C++ adapter](../cuda/private) stages device descriptors, applies the upstream header rules for gain and constraints, and marshals results. This executable still links upstream device containers, ELLPACK, sketching, matrix, utility and host support objects listed in its report. No upstream `src/tree/` object is linked into the candidate. The production library is built separately from the GoogleTest executable.

## Distributed CUDA

The [GPU Maven profile](../evidence/jvm-gpu-linux.json) covers four Java and 21 Scala cases in `xgboost4j-spark-gpu` in addition to the 168 shared Java, Scala and Spark cases. It omits the six CPU example tests. The [JNI adapter](../cuda/jvm.cc) stages cuDF batches before closing each Java batch and keeps host copies for quantile replay, including external-memory iterators. Large iterators can therefore require RAM proportional to the input.

The [PySpark run](../evidence/cuda-spark.json) passed the four cuDF matrix constructor tests and three local-cluster tests skipped on CPU. The [Dask run](../evidence/cuda-dask.json) passed all 36 cases in the GPU directory. `--runxfail` treats the upstream dataframe compatibility case as an ordinary test. Both reports record process ID, logical device and kernel family on the first launch of each family per thread. The family numbers are 0 for prediction, 1 for histograms, 2 for explanations and 3 for reductions. Dask workers can each see their assigned GPU as device 0.

The Python runs use two NVIDIA L4s on one Linux host, CUDA 12.8, Python 3.12 and JDK 21. Use the native build and JVM prerequisites above. Install the compiler's LLVM binding separately because RAPIDS needs a different version.

```sh
python -m pip install -r requirements-upstream.txt scikit-learn==1.10.0
python -m pip install 'pyspark[connect]==4.1.4' cupy-cuda12x==14.3.0 cudf-cu12==26.12.0 \
  dask-cuda==26.12.0 dask-cudf-cu12==26.12.0 dask-ml==2025.1.0 nvidia-nccl-cu12==2.32.7
python -m pip install --target build/llvm llvmlite==0.50.0
PYTHONPATH="$PWD/build/llvm" make -f cuda/Makefile native-cuda PYTHON=python
python jvm_verify.py --gpu
NCCL_HOME=$(python -c 'import nvidia.nccl; print(nvidia.nccl.__path__[0])')
PYTHONPATH="$PWD/build/llvm" make -f cuda/Makefile native-cuda NCCL_HOME="$NCCL_HOME" PYTHON=python
python cuda_verify.py spark
DASK_CUDA_TEST_DISABLE_DEVICE_SPECIFIC=1 python cuda_verify.py dask
```

The test host cannot report NVML CPU affinity. The Dask setting disables device-specific affinity, RMM setup and spill storage in the cluster launcher. cuDF, CuPy, CUDA kernels and NCCL still run. The JVM build uses socket collectives. With `NCCL_HOME`, distributed GPU shards use dynamically loaded NCCL for row and metadata broadcasts. Each worker retains a complete training matrix, reused across rounds after a collective check for changes. This checks single-host behavior and does not measure multi-host scaling.

The [Dask benchmark](../evidence/cuda-dask-benchmark.json) times the pinned `sklearn_gpu_training.py` demo on two L4s. Run `python -m pip install --target build/reference --no-deps xgboost==3.5.0` followed by `XGBLOOD_REFERENCE="$PWD/build/reference" python cuda_dask_benchmark.py`. Each trial uses a fresh two-worker cluster. Timing starts after cluster setup and input verification and includes data generation, 100 rounds of training on 262,144 rows by 100 features, evaluation and construction of a lazy prediction graph. Median elapsed time over three trials per engine was 6.96 s for the upstream GPU wheel and 20.48 s for this port (0.34×). The held-out RMSE ranges were 1.276–1.291 and 1.276–1.281 respectively. Models differed across trials.
