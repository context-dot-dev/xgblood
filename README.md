# xgblood

A partial Blood port of [XGBoost 3.5.0](https://github.com/dmlc/xgboost/tree/v3.5.0) with two entry points.

* **Native XGBoost API.** `make native` builds a shared library named `libxgboost` for the unmodified upstream Python package and C clients. [Blood](native) handles computation, matrix formats, model serialization and tree dumps. The [C++17 layer](native/abi.cpp) owns foreign handles and buffers, validates and translates parameters, manages caches, coordinates training, and implements the CPU transport. It uses json-c. Neither Python nor the original XGBoost engine is linked into the library.
* **Direct Blood API.** `make` builds [the numerical core](src) with a smaller ABI. The [NumPy package](xgblood) supplies a direct training API and an optional Python adapter for the upstream frontend. The direct runtime needs only NumPy and the compiled Blood library. Blood calls the system math library's single-precision `expf` for upstream-compatible rounding.

The [coverage report](evidence/native-coverage-linux.json) separates CPU, CUDA and SYCL builds. The native API, direct API and private C++ bridge share the Blood kernels. The C++ bridge, host utilities, device runtimes and language bindings still contain substantial non-Blood code. No benchmark reached the 1,000× goal.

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

The [acceptance criteria](correctness.md) distinguish training from importing a trained model. Install Graphviz with `dot` on PATH for the plotting tests. The first upstream run clones the v3.5.0 tag and checks its commit against the pin in [upstream.py](upstream.py).

```sh
uv pip install -r requirements.txt -r requirements-upstream.txt
make verify-native
.venv/bin/python native_python.py
uv pip install --target .work/extras --no-deps -r requirements-extras.txt
XGBLOOD_EXTRAS=1 .venv/bin/python native_python.py --full
.venv/bin/python native_benchmark.py --repeats 5
.venv/bin/python native_benchmark.py --repeats 5 --threads 4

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

* `make verify-native` checks all 99 declarations in the public header against exported symbols. Six CUDA entry points report a CPU-only error. It compiles the upstream basic, inference and external-memory C demos unchanged. A separate [C exchange test](native/e2e.c) trains independently, exchanges JSON and UBJSON in both directions and compares six prediction modes including leaf IDs, contributions and interactions. The binaries and oracle run in separate processes. See [macOS](evidence/native.json) and [Linux](evidence/native-linux.json).
* [native_python.py](native_python.py) checks every Python source file against the pinned package. Each pytest worker [checks the loaded shared object](native/audit.py) and rejects the adapter. The default nine-file run has 225 cases, already included in the full Python suite. Run the full suite with extras to include Modin and SHAP.
* On Linux with CMake, GoogleTest and GoogleMock development packages, run `.venv/bin/python native/public_tests.py --upstream` and `.venv/bin/python native/public_tests.py`. [Eight cases](evidence/native-public-linux.json) from the upstream C API GoogleTest file can run against opaque handles. The runner extracts those test bodies unchanged and checks engine imports. Six use only the public API and two also exercise a C++ error helper. The other eight require internal types, helper code or CUDA.
* [Cross-platform checks](cross_verify.py) use the upstream model script. Run `.venv/bin/python cross_verify.py --cuda train build/interop-gpu.ubj` with the [Linux CUDA library](evidence/cuda-cross-train-linux.json), transfer the trusted UBJ and pickle files along with the training report to macOS, then run `.venv/bin/python cross_verify.py --cuda inference build/interop-gpu.ubj` with the [macOS CPU library](evidence/cuda-cross-inference-darwin.json). Compare both artifact hashes.

* `make verify` trains independent models and compares splits, thresholds, leaf assignments, raw margins, predictions and model round trips. It also exercises sampling, weighting, custom objectives, callbacks, metrics, loss-guided growth, local workers, categorical data, ranking, survival, SHAP and invalid inputs. The [randomized run](evidence/random.json) covers 1,000 reproducible seeds and three objectives. All results are written under [evidence](evidence).
* `make upstream` runs the complete upstream `tests/python` directory. The staged package changes only the native loader assignment in `_c_api.py`. Every pytest worker [checks the backend](xgblood/audit.py). The tests themselves are unchanged. The extras use a separate pandas version for Modin and enable Dask and SHAP. The all-reduce test needs substantial memory across four worker processes. Use 16 GB or more on Linux.
* `make benchmark` checks the frozen inputs and upstream output hashes in [before.json](evidence/before.json) before timing. Those hashes depend on the platform and library versions. To establish a new baseline on a different machine, save the existing file elsewhere and run `.venv/bin/python reference.py` first. The output includes individual samples, first-call timings, setup, model conversion and import costs. Run benchmarks without concurrent tests.

The full CPU Python suite contains 803 tests with extras enabled. Each report includes the tested source hash. Two tests marked as expected failures passed on both systems, one for Modin and one for SHAP.

| Upstream Python suite | Passed | Unexpected pass | Skipped | Failed or error |
| --- | ---: | ---: | ---: | ---: |
| [Native Linux x86-64](evidence/native-python-full-linux.json) | 801 | 2 | 0 | 0 |
| [Native macOS arm64](evidence/native-python-full.json) | 797 | 2 | 4 | 0 |
| [Adapter Linux x86-64](evidence/upstream-extras-linux.json) | 801 | 2 | 0 | 0 |
| [Adapter macOS arm64](evidence/upstream-extras.json) | 797 | 2 | 4 | 0 |

Linux ran the float128 view, IPv6 tracker, socket error, and tracker timeout cases skipped on macOS. The native Linux run used two pytest workers, 8 vCPUs, 16 GB RAM and `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`. Each worker checked the shared library hash. An earlier 8 GB machine ran out of memory. The macOS full-suite record predates the latest Linux build. For the Linux performance comparisons, install `xgboost-cpu==3.5.0` in place of the full wheel.

The optional adapter is sensitive to resource contention. [Earlier adapter runs](evidence/adapter-retries-linux.json) hit the unchanged 60-second parallel grid-search timeout twice on one Linux VM. An all-reduce worker received SIGKILL on the 8 GB VM with both two and four pytest workers. The grid-search demo passed in 32.41 seconds when run alone. Two fresh 16 GB VMs passed the full Linux adapter suite with identical results, one using four pytest workers and one using two. The Python adapter can use fewer concurrent pytest workers with `XGBLOOD_TEST_WORKERS=2 XGBLOOD_EXTRAS=1 make upstream`. This changes test scheduling only.

The native library passed [81 Dask cases](evidence/native-python-dask-linux.json) and [48 Spark cases](evidence/native-python-spark-linux.json). The separate adapter runs passed [81 Dask cases](evidence/dask-extras-linux.json) and [48 Spark cases](evidence/spark-extras-linux.json), including Spark Connect. Upstream unconditionally skips two Dask worker-loss and restart tests. Both passed in a [separate run](evidence/native-worker-loss-linux.json) with just those skip markers removed at collection. Run `PYTHONPATH=.work/extras XGBLOOD_EXTRAS=1 .venv/bin/python native_worker_loss.py` to reproduce it. The [CUDA Spark run](evidence/cuda-spark.json) passed all seven GPU-only cases. The [GPU Dask run](evidence/cuda-dask.json) passed 36 cases. These tests use local processes, so they do not establish multi-host reliability.

The [custom objective check](native/custom_e2e.py) compares independent fits and imported models on numeric and categorical inputs with one and three targets. All six cases matched upstream leaf assignments and margins exactly on [Mac](evidence/native-custom-darwin.json) and [Linux](evidence/native-custom-linux.json). Run `.venv/bin/python native/custom_e2e.py` after building the native library.

### Reproduce the large parity run

The [Linux comparison](evidence/random-linux.json) covers 100,000 independent fits across seeds 98,761 through 198,760. Across 32,706,340 nodes, every checked split feature, threshold, default direction, child and held-out leaf ID matched. The largest absolute prediction difference was 1.20 × 10⁻⁷ or less. The first 24,000 cases informed rounding fixes. The latest ten-shard run reused the same 100,000 seeds, so it is a regression check. These randomized cases cover squared error, logistic and multiclass soft probabilities with variations in weights, cardinality, missingness, row count, depth and bin count.

Run `.venv/bin/python e2e_random.py --count 100000 --workers 4` locally, or use `.venv/bin/python boat_verify.py --machines 10 --count 100000` with an authenticated Boat CLI. The latter creates temporary Linux machines with four worker processes each, consumes Boat starts, uploads the port and harness without user environment secrets, verifies contiguous seed coverage, writes the result and requests shutdown. The recorded run used ten shards of 10,000 seeds each.

The [R run](evidence/r-linux.json) passed all 174 testthat cases with 1,909 assertions, no skips and one warning when reading `best_iteration` after zero-round training. Run `.venv/bin/python r_verify.py` on Linux after `make native`, with R 4.3 or later, development headers, the R package dependencies and RhpcBLASctl. The [R bridge](r/bridge.cc) links the R frontend and its upstream JSON and array helpers to the port.

The [documentation run](evidence/docs-linux.json) passed 44 Sphinx doctests across five tutorials using the same native library for Python and five R sessions. The build emitted nine warnings about missing Doxygen targets and R vignette links. Install the pinned checkout’s `doc/requirements.txt` and the R dependencies above plus DirichletReg and testthat, then run `.venv/bin/python doc_verify.py`. The recorded run used Sphinx 9.1.1 and R 4.3.3.

All 174 JVM cases passed, including 67 Java, 18 Scala, 83 Spark and six examples covering Spark and Flink. The [JVM harness](jvm_verify.py) builds the JNI frontend on Linux x86-64 with JDK 21, Maven, CMake, g++ and binutils. Run `.venv/bin/python jvm_verify.py` after `make native`. It replaces one private learner cast in the staged JNI code with a CPU context for custom gradients. Test sources are unchanged. See the [JVM report](evidence/jvm-linux.json).

## Coverage and limits

Run `.venv/bin/python native_coverage.py` to reconcile the [reports](evidence/native-coverage-linux.json) with the pinned source revision. The Linux CPU Python, Dask, Spark, R, JVM, C API and private C++ suites used the same native library. Device suites use different libraries and overlap with CPU cases. A file counts as represented when a case in it ran. This check alone cannot establish coverage of every configuration.

Across the CPU, SYCL, CUDA and CUDA with NCCL profiles, 1,489 of 1,492 distinct GoogleTest names passed at least once. Three GPU host-memory tests remain skipped. The coverage check rejects additional missing cases and test source files without a collected case.

The private [CPU GoogleTest build](evidence/cpp-private-linux.json) passed the same 819 enabled tests as [upstream](evidence/cpp-reference-linux.json). The [disabled exhaustive JSON check](evidence/cpp-exhaustive-linux.json) passed separately using upstream host utilities. The eight public cases and [154-case subset](evidence/cpp-linux.json) overlap with the full suite. The [TCP check](evidence/cpp-workers-linux.json) uses three independent worker processes. The [projected-gradient comparison](evidence/cpp-projected-linux.json) checks 14 trees against upstream.

The [instrumented build](evidence/cpp-observed-linux.json) recorded calls into 111 Blood functions from 447 of the 819 enabled tests. This includes calls from fixture setup. The other 372 had no observed parent-process entry. The test executable links the [private bridge](private_api) and 25 upstream host support and test sources, including JSON, networking and threading. Many tests directly instantiate upstream C++ headers.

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

The [native benchmark](native_benchmark.py) launches two isolated Python processes using the same upstream frontend. Training starts from the same raw arrays and includes DMatrix creation and binning. Prediction uses identical fitted trees. It separately measures fresh matrices, reused matrices with prediction caching allowed, and in-place arrays. It checks predictions, margins and leaf IDs before timing. Both engines receive the same thread budget and run in alternating order. Ratios divide upstream time by Blood time. Values below 1 mean Blood was slower.

The default build selects a prediction batch size at runtime. The optional [fixed-width build](native_tuning.py) emits a separate copy with literal loop bounds and scratch sizes so Blood can unroll the loop. Run `.venv/bin/python native_tuning.py --full` with the same dependencies and extras. It selects 16 rows on arm64 and eight on x86-64. The resulting library lives under `build/lanes16/build/native` or `build/lanes8/build/native`. The full Python runs on [Mac](evidence/native-lanes16-python-darwin.json) and [Linux](evidence/native-lanes8-python-linux.json) verify the specialized builds. The other upstream suites used the default build. In a [fresh single-thread Linux run](evidence/native-lanes8-linux.json) with five trials per case, the eight-row build reached 1.27× median in-place batch speed versus upstream. On the 25,000-row batch, it took 6.58 ms versus 6.74 ms. Each comparison uses its own paired baseline on the same VM.

Each row summarizes 13 equally weighted workloads with five timed samples per engine. Batch predictions use the held-out fifth. First DMatrix calls exclude matrix construction. Linux used one shared Boat VM with four vCPUs. These workloads informed tuning. The fixed-width experiments above used earlier revisions.

| Median speedup | Training | First DMatrix call | Cached DMatrix | In-place batch | In-place row |
| --- | ---: | ---: | ---: | ---: | ---: |
| [M5 Max, 1 thread](evidence/native-benchmark.json) | 2.37× | 1.14× | 0.98× | 1.09× | 1.09× |
| [M5 Max, 4 threads](evidence/native-benchmark-threads4.json) | 3.59× | 1.79× | 1.15× | 1.20× | 1.09× |
| [Linux Boat, 1 thread](evidence/native-benchmark-linux.json) | 2.63× | 1.10× | 1.02× | 1.05× | 1.11× |
| [Linux Boat, 4 threads](evidence/native-benchmark-linux-threads4.json) | 2.44× | 0.87× | 1.00× | 0.74× | 1.30× |

The 100,000-row, 48-feature case uses 50 rounds and predicts 25,000 rows. Times are medians in milliseconds including Python dispatch.

| Machine | XGBoost train | Blood train | XGBoost in-place | Blood in-place |
| --- | ---: | ---: | ---: | ---: |
| M5 Max, 1 thread | 738.31 | 455.85 | 6.96 | 6.73 |
| M5 Max, 4 threads | 279.99 | 460.46 | 2.51 | 2.62 |
| Linux Boat, 1 thread | 1119.25 | 612.12 | 7.86 | 10.50 |
| Linux Boat, 4 threads | 413.18 | 568.08 | 3.21 | 5.08 |

Both four-thread runs lost to upstream on the largest training case. Linux in-place batch prediction on that case was slower at both budgets. The cached numbers measure repeated requests for the same matrix and model.

### Direct API

The following eight-machine comparison is historical. The latest Linux [direct run](evidence/benchmark-linux.json) used one separate VM.

| One thread, 13 cases | Training | Batch vs in-place | Batch vs resident DMatrix | One row vs in-place |
| --- | ---: | ---: | ---: | ---: |
| [M5 Max](evidence/benchmark.json) | 2.38× | 1.83× | 1.38× | 3.67× |
| [AMD EPYC VMs](evidence/benchmark-replicates-linux.json) | 2.90× | 1.80× | 1.24× | 3.42× |

The two largest cases use 32 and 50 rounds respectively. Batch times use the held-out fifth of each dataset and upstream in-place prediction.

| Time in ms | Training rows × features | XGBoost train | Blood train | XGBoost batch | Blood batch |
| --- | --- | ---: | ---: | ---: | ---: |
| M5 Max | 52,428 × 32 | 155.60 | 79.61 | 2.34 | 1.61 |
| M5 Max | 100,000 × 48 | 727.34 | 429.49 | 7.23 | 5.28 |
| AMD EPYC VMs | 52,428 × 32 | 274.07 | 125.49 | 3.51 | 3.94 |
| AMD EPYC VMs | 100,000 × 48 | 1370.06 | 885.32 | 9.92 | 13.09 |

The 1,000× goal remains unmet. Across the eight Linux VMs, training on the wide case ranged from 2.02× to 2.35×. Excluding the three small edge cases, median training speedups were 2.32× on the Mac and 2.84× on Linux. Median batch speedups versus in-place prediction were 1.51× and 0.99× respectively.

For each workload, each machine ran nine warmed trials with one training thread. Linux summaries use the median across eight Boat VMs of each paired ratio and each time separately. The summary ratios above are the median of the 13 workload ratios. The VM runs shared infrastructure and varied in wall time. All eight used the same Linux library binary. The [replicate file](evidence/benchmark-replicates-linux.json) contains all timed samples. The [Linux baseline](evidence/before-linux.json) and Mac baseline have identical input hashes. Upstream output hashes are checked separately on each platform.

The Mac used an Apple M5 Max, Python 3.12.14, NumPy 2.5.5 and Blood 0.0.22 at release optimization level 3. Both Python APIs start training from raw arrays. Upstream constructs a DMatrix and calls train. Both include binning. Prediction uses identical upstream-trained trees and held-out rows. The in-place comparison includes API overhead. The resident DMatrix comparison supplies the equivalent base margin to force fresh computation. Trial order alternates. The [13 workloads](fixtures.py) include three small edge cases. Their ratios carry equal weight in the median. See [raw measurements](evidence/benchmark.json).

### FTLC

[FTLC](https://rysana.com/ftlc) compiles C and C++. The [separate experiment](ftlc_experiment.py) emitted C++ tree predictors and compiled identical source with Apple Clang 21 and FTLC 0.4.28 on macOS arm64. All three predictors reproduced upstream raw margins bit for bit. FTLC built and linked them 8.2–30.7× faster. Prediction took 42–53% more CPU time with FTLC. On [Linux x86-64](evidence/ftlc-linux.json), FTLC built the predictors 8.0–13.3× faster than Clang 18.1.3 and took 9–79% more CPU time to predict. This makes it interesting for short-lived model compilation. FTLC 0.4.28 rejected the shared-library link on macOS, so these results apply only to standalone predictors. Run `FTLC=/path/to/ftlc make ftlc` to reproduce the [measurements](evidence/ftlc.json).

## Research and attribution

[50 searches](research/queries.txt) returned 499 results covering 434 distinct URLs. [DeepSeek reports](research/reports.json) used search excerpts, so they are leads to check against the implementation. DeepSeek V4.1 Flash ran through Morph and OpenCode. Neon and Carbon were unavailable in the authenticated OpenCode session. The [synthesis](research/synthesis.md) used GPT-6.3 Astra at xhigh, with an additional [OpenCode review](research/opencode-review.txt). Useful sources include the [XGBoost paper](https://arxiv.org/abs/1603.02754v3), [FastBDT](https://arxiv.org/abs/1609.06119v1), [histogram boundaries](https://github.com/dmlc/xgboost/discussions/11207) and [lleaves](https://siboehm.com/articles/21/lleaves).

The port adapts algorithms and behavior from XGBoost contributors. See [XGBOOST-LICENSE](XGBOOST-LICENSE) for the upstream Apache 2.0 license.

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

All 11 upstream Python SYCL tests passed on the OpenMP CPU device. The [verification record](evidence/sycl-linux.json) includes additional checks for actual queue submissions and CPU equivalence. The [benchmark](evidence/sycl-benchmark-linux.json) uses four threads for both the upstream CPU wheel and the SYCL build, with the same held-out inputs and upstream-trained UBJ models. Across 13 workloads with three trials each, median speedups were 1.47× for training and 0.64× for in-place batch prediction.

The [private SYCL build](evidence/sycl-cpp.json) passed 904 enabled GoogleTests, including the 819 CPU cases. The [upstream executable](evidence/sycl-cpp-reference.json) passed 902 and failed the two tree expansion tests for loss-guided and depth-wise growth. Both executables ran the same test sources. The candidate links no upstream SYCL plugin objects. [Its DPC++ adapters](sycl/private) use queue operations and host transfers to run Blood calculations on the CPU. The atomic and block histogram settings use the same deterministic host implementation.

Use the Linux GoogleTest dependencies, Intel DPC++ 2026.3, oneDPL, Intel OpenMP and an OpenCL CPU device. Put `icpx` on PATH and the Intel runtime libraries on LD_LIBRARY_PATH. The reference command records failures so the next command can check the entire case inventory.

```sh
OMP_NUM_THREADS=2 .venv/bin/python sycl_cpp_verify.py --reference
OMP_NUM_THREADS=2 .venv/bin/python sycl_cpp_verify.py
```

## CUDA

The [CUDA library](cuda/Makefile) uses the CUDA driver to run PTX compiled from [Blood kernels](cuda/kernels/main.blood). It accelerates histogram construction and reduction, prediction, leaf caching and explanations. Model orchestration, portions of data preparation and some numerical paths still execute on the CPU. [The launch check](cuda_verify.py) verifies kernel calls on device inputs. Passing a CUDA test alone does not establish GPU execution for every operation.

For the CUDA Python runs, install the Python dependencies above, CuPy, cuDF and the LLVM binding described under Distributed CUDA. The [benchmark](cuda/benchmark.py) additionally needs the CUDA XGBoost wheel installed into `.work/wheel`. The following commands build the library, check CUDA execution, replay each recorded pytest invocation, then benchmark the two libraries in separate processes.

```sh
NCCL_HOME=$(python -c 'import nvidia.nccl; print(nvidia.nccl.__path__[0])')
PYTHONPATH="$PWD/build/llvm" make -f cuda/Makefile native-cuda PYTHON=python NCCL_HOME="$NCCL_HOME"
python cuda_verify.py
python cuda_verify.py --full
python cuda_verify.py --check-reports
python -m pip install --target .work/wheel --no-deps xgboost==3.5.0
python cuda/benchmark.py
```

All 374 [independently collected cases](evidence/cuda-collection.json) passed on CUDA library `62c5c8e9b555`. The nine groups ran across two pairs of L4 GPUs with Hypothesis seed 2026 and the visible device order reversed for the second process on each pair. On an earlier build, a [separate generated input](evidence/cuda-linear-replay.json) broke the monotone MAE expectation of the GPU linear coordinate test on both the unmodified wheel and Blood. That counterexample remains reproducible.

On one NVIDIA L4, [the same Python build](evidence/cuda-benchmark.json) took 94.99 ms to train 16 rounds of depth-five trees on a prebuilt 16,384 × 24 matrix, compared with 21.03 ms upstream. Training RMSE was 0.386 for Blood and 0.394 upstream. For 262,144 × 24 CuPy inputs and the same upstream model, median synchronized in-place prediction took 0.720 ms versus 0.708 ms upstream. Predictions matched exactly. The medians use five fits and 21 predictions after one warm-up call each.

### CUDA GoogleTests

Use a CUDA development environment with two visible devices, CMake, Ninja, g++, GoogleTest and GoogleMock. The L4 runs used compute capability 8.9. The NCCL profile also needs the shared NCCL library and development headers. Run the two `--oom` commands only on an idle GPU. They exercise an upstream disabled allocator test that deliberately requests four times the available device memory and checks that allocation fails.

```sh
python cuda_cpp_verify.py --reference --arch 89
python cuda_cpp_verify.py --arch 89
python cuda_cpp_verify.py --reference --nccl --arch 89
python cuda_cpp_verify.py --nccl --arch 89
python cuda_cpp_verify.py --oom
python cuda_cpp_verify.py --nccl --oom
```

The [candidate](evidence/cuda-cpp.json) and [reference](evidence/cuda-cpp-reference.json) each registered 1,365 cases including CPU tests, passed 1,358, skipped five and disabled two. The CPU run covers the two IPv6 socket cases. Three ELLPACK cases need HMM or ATS. [Driver probes](evidence/cuda-pageable.json) reported no pageable memory support on the available T4, A10, L4, L40S, A100, H100, B200 and B300 instances. Both disabled cases passed separately in [CUDA allocation](evidence/cuda-cpp-oom.json) and [CPU exhaustive JSON](evidence/cpp-exhaustive-linux.json) runs.

The [NCCL build](evidence/cuda-cpp-nccl.json) adds 42 cases to that same inventory and exercises the distributed bodies of the quantile checks. It passed 1,400 of 1,407 cases with the same five skips and two disabled tests. The [reference](evidence/cuda-cpp-nccl-reference.json) matched all 1,407 statuses using the same shared NCCL 2.25.1 library. The [allocator check](evidence/cuda-cpp-nccl-oom.json) also passed on this pair. The NCCL profile links upstream NCCL transport objects, uses device channels for variable-length gathers and keeps the worker’s per-operation deadline separate from the tracker control connection. The control connection uses the upstream default timeout, which can extend waits during teardown.

The CUDA C++ profiles use library `e4bc0faf8c08` built without the Python profile’s NCCL option. They compile the pinned test files unchanged. [Private Blood kernels](cuda/private/kernels/main.blood) handle quantisation, row IDs, sampling, histogram updates, split prefixes, categorical scores, interaction masks, class histograms and leaf calculations. [The C++ adapter](cuda/private) stages device descriptors, applies the upstream header rules for gain and constraints, and marshals results. This executable still links upstream device containers, ELLPACK, sketching, matrix, utility and host support objects listed in its report. No upstream `src/tree/` object is linked into the candidate. The production library is built separately from the GoogleTest executable.

## Distributed CUDA

The [GPU Maven profile](evidence/jvm-gpu-linux.json) covers four Java and 21 Scala cases in `xgboost4j-spark-gpu` in addition to the 168 shared Java, Scala and Spark cases. It omits the six CPU example tests. The [JNI adapter](cuda/jvm.cc) stages cuDF batches before closing each Java batch and keeps host copies for quantile replay, including external-memory iterators. Large iterators can therefore require RAM proportional to the input.

The [PySpark run](evidence/cuda-spark.json) passed the four cuDF matrix constructor tests and three local-cluster tests skipped on CPU. The [Dask run](evidence/cuda-dask.json) passed all 36 cases in the GPU directory. `--runxfail` treats the upstream dataframe compatibility case as an ordinary test. Both reports record process ID, logical device and kernel family on the first launch of each family per thread. The family numbers are 0 for prediction, 1 for histograms, 2 for explanations and 3 for reductions. Dask workers can each see their assigned GPU as device 0.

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

The [Dask benchmark](evidence/cuda-dask-benchmark.json) times the pinned `sklearn_gpu_training.py` demo on two L4s. Run `python -m pip install --target build/reference --no-deps xgboost==3.5.0` followed by `XGBLOOD_REFERENCE="$PWD/build/reference" python cuda_dask_benchmark.py`. Each trial uses a fresh two-worker cluster. Timing starts after cluster setup and input verification and includes data generation, 100 rounds of training on 262,144 rows by 100 features, evaluation and construction of a lazy prediction graph. Median elapsed time over three trials per engine was 6.76 s for the upstream GPU wheel and 18.98 s for this port (0.36×). The held-out RMSE ranges were 1.279–1.280 and 1.273–1.287 respectively. Models differed across trials.
