# XGBlood inference guide

[Quickstart](../README.md#quickstart) · [Validate your model](../README.md#check-your-model) · [Benchmarks](#ten-model-blind-benchmark) · [Build and verify](#build-and-verify)

## Release notes

XGBlood 0.1.0 runs existing XGBoost tree models on the CPU. The wheel includes one Blood library and a small [CPython extension](../inference/arrays.c). Serving requires only NumPy. Install XGBoost in a separate comparison environment if you want to run `xgblood verify` or `xgblood bench`.

- **Model loading.** Load trusted JSON and UBJSON files or prepare a live Booster or fitted scikit-learn XGBoost estimator. Both top-level imports and the original `xgblood.inference` imports work.
- **Early stopping.** Plans now use the saved `best_iteration` by default, including all output groups and parallel trees in that round. Earlier builds always used every tree. Pass `early_stopping=False` to keep that behavior.
- **Scope.** This release contains the CPU predictor. The experimental training API, compatibility adapters and GPU experiments have been retired from the release tree. The top-level `load_model` now returns a prepared predictor.
- **Batch prediction.** The scorer evaluates eligible deep trees eight rows at a time and [packs wide models for batches](#wide-model-follow-up). Single-output numeric models can score canonical float32 CSR batches directly.

## Run an existing model

```python
from xgblood import load_model, prepare

plan = load_model("model.ubj", threads=4)
scores = plan.predict(X)
margins = plan.predict(X, output_margin=True)
plan.predict(next_batch, out=scores)  # reuse a float32 buffer of the same shape

# Alternatively, take a snapshot of a live XGBoost Booster or fitted estimator.
plan = prepare(model, threads=4)
```

Reuse the plan across calls. If the live model changes, prepare a fresh snapshot. To compare a plan with raw XGBoost, use `booster.inplace_predict(X, iteration_range=(0, booster.best_iteration + 1))` when the model has a best iteration. To score all trees use `prepare(model, early_stopping=False)` or `load_model(path, early_stopping=False)` and compare with `booster.inplace_predict(X)`. Binary logistic scores are probabilities. For multiclass classifiers, check the saved objective to distinguish probability matrices from class labels.

Use C-contiguous float32 rows in training column order. Named models check DataFrame labels and their order. NumPy arrays and unnamed models use positional features. Use the original categorical codes and preprocessing. The predictor does not reconstruct preprocessing pipelines or remap categorical labels. A live estimator supplies its missing sentinel. For files or a bare Booster, pass a custom sentinel explicitly with `missing=`. NaNs are always missing.

The model loader validates scalar-leaf tree ensembles, including multiclass, parallel trees and dropout weights. It uses ordinary traversal for categorical masks, per-call base margins and empty ensembles. Linear models and vector leaves are unsupported. Only load trusted model files. The [stress checks](../inference/stress.py) exercise malformed files, unsupported inputs, sparse batches, shared plans and simultaneous model loads.

### Check predictions before switching

`xgblood verify model.ubj --data rows.npy` compares scores and raw margins in chunks of up to 1,024 rows. Use `--all-trees`, `--missing -999` and `--threads 4` to match your service. A nonzero exit means the comparison failed. Check the indicated row, feature order, model version, iteration range and missing sentinel. The check compares two predictors on the same features and cannot detect shared preprocessing errors.

`xgblood bench` runs the same checks first. It uses identical float32 batches and thread budgets, alternates which engine runs first, discards a warm-up pair and reports the median of 40 calls per engine. Output allocation is included. Model loading, input conversion from disk, sparse indexing and verification are outside the timer. This quick local comparison uses your own data and has a different sampling protocol from the archived benchmarks below.

### How scoring works

The [dense scorer](../src/packed.blood) packs shallow trees as complete arrays when the expansion is small. For irregular or deeper trees with adjacent children, one eight-byte slot stores the split and the left child index. The right child is the next slot. A row that reaches a leaf early stays there while the other rows in its group of eight finish. This format supports up to 16,384 features, 65,535 nodes per tree and depth 32. Other trees retain explicit links.

The [CSR scorer](../src/sparse.blood) indexes the path each tree takes when all features are missing. The first sparse call builds that index. When a canonical CSR matrix stores every entry, the validated values already form a dense row-major array and go straight to the dense scorer. Each row starts with the corresponding leaf values. For each stored feature, the scorer finds the earliest split where the row would leave a default path, then traverses only the affected subtrees. Each worker reuses one row of scratch space. Both scorers add the leaf values in model order.

Direct CSR scoring requires a single numeric output, float32 data, sorted unique column indices and aligned contiguous buffers with int32 indices and row pointers. The plan limits scratch space for features to 4 MiB per worker (1,048,576 columns). Other sparse layouts, explicit missing sentinels and base margins may allocate a dense matrix. Use dense arrays for dense data. Converting dense data to CSR can slow prediction and can change zeros into missing entries. Absent entries and stored NaNs are missing. Stored zeros are values.

A thread budget above one allows Blood workers to score disjoint row ranges for batches of at least 1,024 rows. Small batches stay serial. For outputs up to 64 KiB, the caller and workers claim small blocks as they finish. With 128 or more columns each worker checks its own block for infinities and NaNs. No outputs reach the caller if any block fails validation. Larger outputs go directly into disjoint slices. The input validation pass detects NaNs so fully observed batches can skip missing-value routing in complete trees. Concurrent callers can share the plan with separate output buffers.

For single-output numeric forests with at least 4,096 packed slots and a packed size of at least 1,024 input rows, using dense inputs of 1,024–8,192 rows and up to 32 columns, the scorer looks for identical rows. It compares every feature bit before sharing a prediction. If at least one row in sixteen repeats, it scores the compact batch and restores the original order. All work happens inside the timed call. No predictions persist between calls. This helps visits and MovieLens, where repeated input vectors are common.

## Ten-model blind benchmark

We chose ten datasets after freezing the [predictor at d38f4b0](https://github.com/context-dot-dev/xgblood/commit/d38f4b0f37162e11f842378e2bb0368398ac09af). We fixed the [protocol](../evidence/unseen/protocol.txt), [data hashes](../evidence/unseen/data_sha.json) and [training script](../evidence/unseen/blind.py) before timing anything. The same team selected and ran these workloads. The test measures generalization beyond the eight tuning workloads. It cannot estimate performance across production deployments or model accuracy.

We trained ten XGBoost 3.5.0 ensembles using historical data packaged in rdatasets 0.2.10. Each model ran on three different eight-vCPU Linux VMs from a pool of ten on Boat. Nine reported AMD EPYC and one Ryzen 9 9950X. We did not pin cores or reserve physical hosts. Each repeat used a different seed for choosing batches. Model, training and test input hashes matched across repeats and the later runs.

Each number below is the median of three paired ratios of warm Python p50 times, XGBoost divided by XGBlood. Each triple covers **1 / 32 / 1,024 rows**. Higher is better for XGBlood. The [archived measurements](../evidence/unseen/original) include every timed call.

| Workload | Trees | Features | Test rows | 1 thread | 4 threads |
| --- | ---: | ---: | ---: | ---: | ---: |
| Chicago taxi tips | 100 | 22 | 2,500 | 15.41 / 4.85 / 1.63 | 17.87 / 6.35 / 1.59 |
| Hotel room rates | 400 | 403 | 3,194 | 4.12 / 2.62 / 0.99 | 4.37 / 2.68 / 0.85 |
| Grant acceptance | 300 | 1,809 | 2,047 | 7.93 / 4.14 / 1.42 | 6.35 / 4.18 / 1.14 |
| R package check time | 250 | 22 | 3,406 | 2.86 / 3.92 / 2.18 | 3.53 / 3.28 / 2.18 |
| Loan grade | 840 | 108 | 2,500 | 4.28 / 3.72 / 2.27 | 5.13 / 3.78 / 2.08 |
| Electricity demand | 600 | 7 | 4,416 | 3.30 / 3.15 / 1.78 | 3.60 / 3.54 / 1.70 |
| Atlantic storm wind | 200 | 19 | 3,811 | 13.87 / 4.05 / 1.43 | 16.09 / 4.51 / 1.22 |
| Next-season home runs | 350 | 18 | 4,143 | 4.60 / 3.30 / 1.39 | 4.91 / 3.50 / 1.37 |
| Lecture ranking | 250 | 1,145 | 18,011 | 5.76 / 4.18 / 4.61 | 5.55 / 4.26 / 2.77 |
| Seattle pet names | 500 | 12,000 | 12,388 | 6.60 / 6.83 / 8.74 | 7.43 / 7.07 / 6.38 |

**58 of 60** medians and 176 of 180 individual comparisons favored XGBlood. At 1,024 rows the hotel model ran about 1% slower on one thread and 18% slower on four. We kept both losses. Each model and thread budget receives equal weight in the geometric means in the [README](../README.md#prediction-benchmarks). Removing the two sparse models lowers the 1,024-row mean from 1.94× to 1.52×.

The [split notes](../evidence/unseen/notes.json) explain the targets, exclusions and time cutoffs. Repeated features matter. Lecture ranking holds out students, but 16,896 of 18,011 test records have a feature vector also present in training. Pet classification holds out names and has 3,439 distinct vectors among 12,388 test records. These two workloads use CSR input. The dense within-call duplicate optimization does not run on either one. No result cache survives a call.

We pass identical float32 batches to XGBoost’s `Booster.inplace_predict` and XGBlood’s `plan.predict`. One warm-up block precedes 21 timed blocks, with randomized engine order and 31, 11 or 5 calls per block as batch size increases. Timing includes validation and output allocation. It excludes data preparation, training, model loading, index construction and warm-up. One and four threads are budgets. XGBlood scores fewer than 1,024 rows serially. The [harness](../inference/replicate.py) checks all predictions and raw margins to absolute and relative tolerance 1e-6 and checks the timed predictions. The maximum error on 56,416 held-out rows was zero.

Of 180 paired [bootstrap intervals](../inference/latency.py), 172 were entirely above 1× and three were entirely below. Five included 1×. These 95% intervals resample 21 paired blocks within a single run. They do not describe hardware variability, production tail latency or the effect of language choice.

### Wide model follow-up

The 403-feature hotel model used deep, asymmetric trees. We developed the change on a [separate synthetic problem](../inference/compare_revisions.py) with 16 continuous features and five one-hot groups. Eligible forests with 128–16,384 inputs now use a second layout for batches of eight or more. Expanding short paths lets the scorer compute the next child index directly. We keep the compact layout for small calls and cap the extra allocation at 4 MiB per plan. The hotel's packed trees grew from 898,176 to 3,960,072 bytes.

| Ten-model run | Faster medians | Faster individual comparisons | Hotel at 1,024 rows, 1 thread | Hotel at 1,024 rows, 4 threads |
| --- | ---: | ---: | ---: | ---: |
| [Original blind test](../evidence/unseen/original) · `d38f4b0` | 58/60 | 176/180 | 0.99× | 0.85× |
| [Expanded layout pilot](../evidence/unseen/pilot) · `1151c1e` | 60/60 | 179/180 | 1.28× | 1.30× |
| [Final follow-up](../evidence/unseen/followup) · `e39bab9` | 60/60 | 179/180 | 1.38× | 1.03× |

Only the first run was blind. Each later round used a fresh pool of ten VMs. The final follow-up here refers to the wide model optimization, before packaging. The final hotel comparison at four threads was close. Its three ratios were 0.93×, 1.03× and 1.30×. The first repeat was the only individual loss in the final ten-model run. Treat the 1.03× median as a near tie. The 60 wins do not establish a faster predictor on every host.

We also repeated [the original eight tuning workloads](#eight-model-replication), using one eight-vCPU VM per model and three repeats per VM. The [pilot](../evidence/replication/pilot) won 46/48 medians. MovieLens and birth counts lost at 1,024 rows with four threads. The [final run](../evidence/replication/followup) won 48/48 medians and 144/144 individual comparisons. Both models use fewer than 128 columns and retained their original layout.

### Linux wheel

We installed the [0.1.0 wheel](https://github.com/context-dot-dev/xgblood/releases/tag/v0.1.0) on ten fresh eight-vCPU Linux VMs and repeated the frozen protocol. The [samples](../evidence/unseen/final) include hashes of both native libraries. The model and input hashes match the original run. Predictions and margins matched exactly on 56,416 held-out rows.

| Linux build | 1 row | 32 rows | 1,024 rows | Faster medians | Faster individual runs |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Draft at 2d7b865](../evidence/unseen/release) | 5.13× | 4.00× | 2.02× | 58/60 | 175/180 |
| [Release wheel](../evidence/unseen/final) | 5.54× | 3.89× | 2.13× | 60/60 | 178/180 |

These are geometric means of the median speedups over XGBoost 3.5.0. The draft lost at four threads and 1,024 rows on grants (0.90×) and storms (0.88×). The release measured 1.84× and 1.44× respectively. Two individual repeats favored XGBoost on hotel pricing and baseball. The release was tuned on familiar models. Different VMs and load make comparisons between rounds noisy, including the decrease at 32 rows.

On [the eight earlier workloads](../evidence/replication/final), the same wheel won 48/48 medians and 144/144 individual comparisons. We used one fresh VM per workload, with three repeats on that VM. Predictions and margins matched exactly on another 140,663 rows.

To reproduce the wheel measurements, install the wheel and the checkout’s `requirements-extra-bench.txt` in the same Python 3.12 environment. Copy `inference/` and `evidence/unseen/` into an empty directory outside the checkout and run these commands there. Use `--run 0` through `--run 9` to distribute the ten-model protocol across separate hosts.

```sh
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
python -m inference.unseen --run
for model in flights diamonds visits movies birds movielens reviews births; do
  python -m inference.replicate --cases "$model" --repeat 3 --out "build/replication/$model"
done
```

#### Sharing four CPUs

We also [alternated the draft, release and XGBoost](../evidence/packing/final) in separate processes restricted to the same four virtual CPUs. Each row below covers three fresh VMs. We took the median of three within-VM latency ratios at 1,024 rows and four threads. Higher than 1× favors the release.

| Workload | Release vs draft | Release vs XGBoost |
| --- | ---: | ---: |
| Grant acceptance | 1.73× | 1.77× |
| Storm wind speed | 1.10× | 0.79× |
| Hotel pricing | 1.53× | 1.72× |
| Birth counts | 1.46× | 1.54× |

Across all batch sizes and thread budgets, the release beat the draft in 13/24 medians and XGBoost in 23/24. Its largest median slowdown against the draft was 0.97× for 32 grant applications on one thread. Rotating and reversing the process order does not fully balance which process ran immediately before each call.

Storms was sensitive to scheduling. With no deliberate pause, its three ratios against XGBoost were 0.79×, 1.03× and 0.77×. In a [separate diagnostic](../evidence/packing/rest) on three more VMs, pausing for 10 ms before each engine’s block changed the median to 2.58×. The pause was outside the timer. It can change both worker wake-up costs and overlap between thread pools. These runs cannot isolate either effect.

To repeat the comparison from the checkout, build the [Linux wheels](#build-and-verify) at `2d7b865` and `v0.1.0`. Install each into a separate directory with `python -m pip install --no-deps --target DIR WHEEL`. With the benchmark requirements and thread settings above, run

```sh
taskset -c 0-3 python -m inference.compare_revisions \
  --baseline /path/to/draft --candidate /path/to/release --case storms --repeat 0
```

Repeat with indices 1 and 2 and cases `grants`, `hotel` and `births`. For the storms diagnostic, save the first reports before repeating with `--rest-ms 10`. Both commands write `build/<case>-<repeat>.json`.

### Direct revision comparison

To isolate changes from VM differences, we ran [three processes](../inference/compare_revisions.py) on each of three fresh VMs per workload. Each process scored identical batches in rotating order. The table shows median within-VM speedups over the previous main branch (`7a05cae`) at 1,024 rows. A ratio below one means the new build took longer.

| Workload | 1 thread | 4 threads |
| --- | ---: | ---: |
| Hotel pricing | 1.48× | 1.36× |
| MovieLens | 0.99× | 1.01× |
| Birth counts | 0.99× | 1.00× |

The [pilot comparison](../evidence/packing/pilot) showed that expanding trees for every request cost about 10% on single-row hotel calls. In the [final comparison](../evidence/packing/followup), single-row hotel calls took about 2–3% longer than the baseline. We also ran [sequential baseline checks](../evidence/packing/standalone) on the hotel data after the pilot on the same machines. Their absolute times are more sensitive to shifts in load.

### Reproduce the ten models

Use the [source prerequisites](../README.md#build-from-source). Run commands from the repository root. The audit needs only uv, Python and NumPy. It verifies the frozen files, recomputes every ten-model p50 ratio and confidence interval, and compares model and input hashes across all five archived rounds.

```sh
make verify-unseen
make reproduce-unseen
```

The second command rebuilds the models and runs all ten VM assignments sequentially on this machine. Files go to `build/unseen/`. For parallel replication, use `make reproduce-unseen UNSEEN_SLOT=0` through `UNSEEN_SLOT=9` in separate checkouts. Each runs three cases. One host cannot reproduce the between-VM variation. Use `make reproduce BENCH_ARGS="--cases movielens --repeat 3"` for an individual tuning workload.

To compare revisions, build both in separate directories. This example leaves the working checkout and the archived results intact.

```sh
make bench-env
baseline=$(mktemp -d)
git archive 7a05cae | tar -x -C "$baseline"
py="$PWD/build/bench-env/bin/python"
make -C "$baseline" inference PYTHON="$py"
for model in hotel births movielens synthetic; do
  for repeat in 0 1 2; do
    OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 "$py" -m inference.compare_revisions \
      --baseline "$baseline" --case "$model" --repeat "$repeat"
  done
done
```

Each run writes `build/<model>-<repeat>.json`. We used separate VMs for the nine real-model runs. The synthetic case reproduces the development data. To rerun the original blind predictor, extract `d38f4b0` in a separate directory and copy the [frozen script](../evidence/unseen/blind.py), [data hashes](../evidence/unseen/data_sha.json) and [run script](../evidence/unseen/run.sh) to its root. Run `bash run.sh 0` through `bash run.sh 9` there. The frozen script skips existing output files, so start with an empty output directory. The [freeze record](../evidence/unseen/freeze.json) includes the checksum of the source subset used on Boat. The following command recreates that archive.

```sh
git archive --format=tar.gz d38f4b0 benchmark.py reference.py fixtures.py src xgblood inference Makefile requirements-inference.txt requirements-extra-bench.txt > source.tar.gz
```

## Held-out CPU benchmarks

These original Linux measurements predate the deep-tree and sparse changes. We froze the [workloads](../inference/workloads.py) before those runs. We subsequently used the models to tune CPU prediction. Do not compare absolute times between datasets. Each job ran in its own GitHub-hosted Ubuntu 24.04 x86-64 VM, pinned to one logical CPU with one thread per predictor. Other tenants can still affect timings.

| Input | Training rows | Test rows | Trees | Max depth | Test split |
| --- | ---: | ---: | ---: | ---: | --- |
| RAND Health Insurance Experiment, any visits | 16,152 | 4,038 | 128 | 5 | Random 20% of records |
| Diamonds, price | 43,152 | 10,788 | 256 | 7 | Random 20% of records |
| NYC flights, arrival over 15 minutes late | 273,355 | 53,991 | 1,024 | 6 | November and December |

The CSVs come from pinned packages and have SHA-256 checksums. The first two datasets hold out records, so repeated feature combinations can cross the split. This affects 3,970 visits rows and 110 diamond rows. Diamond categories use alphabetical codes fitted on training data. The flight case excludes flights with unknown arrival delay and masks 10% of departure delays at random to exercise missing-value routing. Its eight features are available at departure.

### Warm latency

The tables below use the first run, selected by start time. Visits ran on AMD EPYC 9V45, diamonds on Intel Xeon Platinum 8573C and flights on AMD EPYC 9V74. The [raw reports](../evidence/heldout) include all observations. The Python baseline is XGBoost 3.5.0 `Booster.inplace_predict` with its usual validation and output allocation. XGBlood uses `plan.predict` with output allocation. Both score the same C-contiguous float32 slices. No cached predictions, data conversion, model loading or network latency enter the warm measurements.

| Python API | Rows | XGBoost p50 (µs) | XGBlood p50 / p95 / p99 (µs) | XGBlood rows/s | Speedup (95% CI) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Visits | 1 | 43.97 | 3.72 / 4.05 / 8.16 | 259,345 | 11.832× (11.768–11.883) |
| Visits | 32 | 86.62 | 23.64 / 24.86 / 34.71 | 1,330,839 | 3.665× (3.647–3.678) |
| Visits | 1,024 | 876.12 | 698.22 / 728.35 / 836.79 | 1,458,248 | 1.255× (1.246–1.266) |
| Diamonds | 1 | 60.79 | 9.79 / 12.38 / 22.42 | 96,905 | 6.208× (6.163–6.254) |
| Diamonds | 32 | 218.23 | 67.27 / 79.13 / 98.09 | 460,891 | 3.244× (3.193–3.262) |
| Diamonds | 1,024 | 2,795.08 | 2,083.81 / 2,243.02 / 2,826.23 | 480,335 | 1.341× (1.331–1.347) |
| Flights | 1 | 148.37 | 35.78 / 47.66 / 70.98 | 26,379 | 4.146× (4.126–4.166) |
| Flights | 32 | 789.18 | 396.89 / 431.22 / 519.66 | 79,127 | 1.988× (1.973–1.998) |
| Flights | 1,024 | 17,974.41 | 12,408.56 / 12,665.18 / 13,362.11 | 82,089 | 1.449× (1.446–1.451) |

The [C timer](../inference/native_clock.c) measures each native API using prebuilt inputs. XGBoost still parses the dense array interface and configuration. Treelite GTIL 4.8.1 gets a prepared configuration, TL2cgen 1.0.0 a prebuilt DMatrix, and XGBlood pointers to packed trees and caller-owned memory. Zeroing output buffers, copying the XGBoost result and checking outputs are outside the timer. TL2cgen compilation with GCC 13 and `-O3 -march=native` is excluded. These figures measure API latency with different calling conventions. They cannot isolate tree traversal.

| Native p50 (µs) | Rows | XGBoost | Treelite GTIL | TL2cgen | XGBlood |
| --- | ---: | ---: | ---: | ---: | ---: |
| Visits | 1 | 14.84 | 10.16 | 3.10 | 2.30 |
| Visits | 32 | 54.28 | 263.91 | 38.90 | 22.13 |
| Visits | 1,024 | 824.54 | 8,346.30 | 889.50 | 693.98 |
| Diamonds | 1 | 21.60 | 24.30 | 8.87 | 8.73 |
| Diamonds | 32 | 167.12 | 714.91 | 175.14 | 65.84 |
| Diamonds | 1,024 | 2,704.65 | 22,706.42 | 4,571.36 | 2,073.91 |
| Flights | 1 | 83.16 | 172.04 | 75.93 | 34.54 |
| Flights | 32 | 706.74 | 5,108.54 | 1,937.98 | 391.41 |
| Flights | 1,024 | 17,653.04 | 162,911.22 | 60,731.67 | 12,378.60 |

[Python](../inference/serving.py) and [native](../inference/native_bench.py) runs each use one warm-up block and 21 timed blocks with randomized engine order. Each block pairs requests across engines. At 1, 32 and 1,024 rows, Python records 2,121, 903 and 525 calls per engine, and native records 1,071, 651 and 525. Rows/s divides all rows by summed call time at concurrency one. The [bootstrap](../inference/latency.py) draws 4,096 paired resamples of whole blocks. Intervals describe within-run variability only. A p99 based on 525 timings leaves about five observations in the upper tail.

We checked the entire held-out set and all timed predictions against XGBoost 3.5.0 from the xgboost-cpu wheel. The first run’s XGBlood outputs and margins matched exactly. Treelite and TL2cgen differed by at most 0.02149 in diamond price and 0.000001 in probabilities. The harness accepts absolute and relative tolerances of 1e-6 for XGBlood, and absolute error up to 1e-5 times the largest absolute reference value (minimum scale 1) for the other two scorers.

### Repeat runs

[Run 1](https://github.com/context-dot-dev/xgblood/actions/runs/52382551918), [Run 2](https://github.com/context-dot-dev/xgblood/actions/runs/52383031678) and [Run 3](https://github.com/context-dot-dev/xgblood/actions/runs/52383183078) used the same benchmark code. The workflow trained each model again on a fresh VM. Each dataset’s model and input hashes matched across all three runs. Ratios below divide XGBoost’s median time by XGBlood’s on that VM. Separate runner assignments can change the CPU model. The repeats show how results varied across these machines.

| Dataset | Run | CPU | Python speedup at 1 / 32 / 1,024 rows | Native speedup at 1 / 32 / 1,024 rows |
| --- | ---: | --- | ---: | ---: |
| Visits | [1](../evidence/heldout/run1/visits) | EPYC 9V45 | 11.83× / 3.66× / 1.25× | 6.44× / 2.45× / 1.19× |
| Visits | [2](../evidence/heldout/run2/visits) | EPYC 7763 | 22.47× / 4.97× / 1.21× | 6.80× / 2.33× / 1.11× |
| Visits | [3](../evidence/heldout/run3/visits) | EPYC 9V74 | 15.36× / 4.39× / 1.26× | 5.72× / 2.57× / 1.18× |
| Diamonds | [1](../evidence/heldout/run1/diamonds) | Xeon 8573C | 6.21× / 3.24× / 1.34× | 2.47× / 2.54× / 1.30× |
| Diamonds | [2](../evidence/heldout/run2/diamonds) | EPYC 7763 | 9.40× / 3.26× / 1.27× | 3.06× / 2.33× / 1.20× |
| Diamonds | [3](../evidence/heldout/run3/diamonds) | Xeon 8370C | 8.78× / 3.08× / 1.18× | 2.60× / 1.98× / 1.13× |
| Flights | [1](../evidence/heldout/run1/flights) | EPYC 9V74 | 4.15× / 1.99× / 1.45× | 2.41× / 1.81× / 1.43× |
| Flights | [2](../evidence/heldout/run2/flights) | Xeon 8573C | 4.01× / 2.25× / 1.40× | 2.41× / 1.95× / 1.40× |
| Flights | [3](../evidence/heldout/run3/flights) | EPYC 9V74 | 4.13× / 2.00× / 1.46× | 2.46× / 1.83× / 1.44× |

### Startup and memory

Medians across seven fresh Python processes per engine in the first run. Startup measures process creation through the first result, including imports, loading the NumPy test file, loading the JSON model and scoring one row. The filesystem cache can be warm. Peak resident memory includes the interpreter, imports and transient allocations through first prediction. Preparing a live booster separately measures JSON export, parsing and packing in a warm process.

| Workload | Startup ms, XGBoost / XGBlood | JSON load ms, XGBoost / XGBlood | Peak MiB, XGBoost / XGBlood | Live prepare ms |
| --- | ---: | ---: | ---: | ---: |
| Visits | 116.1 / 107.2 | 9.8 / 25.4 | 60.8 / 42.2 | 26.2 |
| Diamonds | 172.7 / 188.9 | 68.6 / 108.0 | 90.9 / 58.9 | 124.7 |
| Flights | 313.5 / 470.2 | 164.5 / 368.1 | 129.2 / 78.9 | 392.0 |

We do not flush the page cache or simulate a service queue. The flight example’s estimated break-even point divides the difference in median startup times by the difference in median one-row warm latencies. This assumes sequential calls of the same size.

## Eight-model replication

With the [build prerequisites](../README.md#build-from-source) installed, run **`make reproduce`**. This creates a separate Python environment under `build/`, trains the eight ensembles from checksum-verified package data and measures both APIs at one and four threads. To run the three repeats below, use `make reproduce BENCH_ARGS="--repeat 3"`. For just the flight comparison, use `make reproduce BENCH_ARGS="--cases flights"`. Results and raw nanosecond samples are in `build/replication/run*.json`. Each invocation starts numbering at 1.

We used these eight workloads while optimizing prediction. The test rows are separate from model training, but these timings measure performance on familiar workloads. The three [recorded runs](../evidence/replication) used one physical Apple M5 Max workstation, 18 CPU cores, macOS, CPython 3.12.14, Blood 0.0.22 and XGBoost 3.5.0. The benchmark ran directly on the host. Ordinary background tasks remained active. Cores were neither pinned nor reserved. This repeats the paired Python comparison on a second architecture with a separate build, locally trained models and fewer samples per block. Compiler and platform differences can change model hashes. Each pair uses exactly the same model and inputs.

Each cell is the median of three ratios of warm Python p50 times, XGBoost divided by XGBlood. Values **below 1** favor XGBoost. Each triple covers **1 / 32 / 1,024 rows**, with output allocation included.

| Workload | Trees | Depth reached | Test rows | 1 thread | 4 threads |
| --- | ---: | ---: | ---: | ---: | ---: |
| NYC flights | 1,024 | 6 | 53,991 | 3.30 / 2.44 / 1.74 | 3.29 / 2.43 / 1.71 |
| Diamonds | 256 | 7 | 10,788 | 5.56 / 3.28 / 1.70 | 5.46 / 3.29 / 1.82 |
| Visits | 128 | 5 | 4,038 | 11.87 / 4.01 / 3.16 | 11.74 / 4.05 / 2.68 |
| Film ratings | 512 | 12 | 11,757 | 2.19 / 4.52 / 3.23 | 2.13 / 4.51 / 2.98 |
| Bird strikes | 1,024 | 6 | 3,249 | 3.20 / 2.25 / 1.69 | 3.23 / 2.38 / 1.74 |
| MovieLens ranking | 512 | 6 | 18,226 | 4.68 / 2.80 / 2.01 | 4.70 / 2.81 / 1.97 |
| Sparse reviews | 768 | 6 | 1,333 | 3.86 / 3.20 / 2.33 | 3.78 / 3.20 / 2.36 |
| Birth counts | 768 | 7 | 37,281 | 3.39 / 3.11 / 1.72 | 3.39 / 3.12 / 1.89 |

[The five additional datasets](../inference/extra_workloads.py) come from rdatasets 0.2.10. Film ratings and four-class bird strike reports use random 20% record splits. Some feature vectors repeat. MovieLens holds out 134 users and measures relevance scores, excluding retrieval and sorting. For reviews, identical texts stay together and the training set determines the 8,192-feature TF-IDF vocabulary. Both APIs receive CSR slices with absent entries treated as missing. Vectorization and slicing are outside the timer. CSR validation and scoring are timed. The first call that builds the sparse index is outside the warm timings. The count model trains on 1969–1986 state birth records and holds out 1987–1988.

[The harness](../inference/replicate.py) checks every held-out prediction and raw margin against XGBoost with absolute and relative tolerances of 1e-6. The maximum observed difference was zero. It also checks each timed prediction. One warm-up block precedes 21 measured blocks, with 31, 11 and 5 calls per block by increasing batch size. Both engines receive the same randomly selected contiguous slices. Engine order varies by block and thread budget order alternates across repeats. The four-thread setting is a budget. XGBlood uses one thread below 1,024 rows. The 1,024-row p99 has only 105 observations per engine and thread budget in each run and is unsuitable for estimating production tail latency.

### Linux replication on Boat

We repeated the same 48 comparisons three times on each of three AMD EPYC Linux VMs. Each VM built the predictor and prepared its own models and data. We reused those files for the final three runs, with `OPENBLAS_NUM_THREADS=1` and `OMP_NUM_THREADS=4`. CPU placement was unpinned and the underlying hardware may be shared. The [raw samples](../evidence/replication/boat) include binary hashes and per-run confidence intervals.

| VM | Faster medians | Faster individual runs | Median speedup range | Film ratings | Sparse reviews |
| --- | ---: | ---: | ---: | ---: | ---: |
| [A, 8 vCPUs](../evidence/replication/boat/primary) | 48/48 | 143/144 | 1.02–11.26× | 2.82× | 2.58× |
| [B, 8 vCPUs](../evidence/replication/boat/replica) | 48/48 | 144/144 | 1.36–14.48× | 1.78× | 2.40× |
| [C, 4 vCPUs](../evidence/replication/boat/smallpool) | 48/48 | 144/144 | 1.08–15.60× | 2.02× | 2.56× |

The last two columns use 1,024 rows and a four-thread budget. Predictions and margins matched exactly on all three VMs. Treat diamonds at that batch size and thread budget as a near tie on VM A. Its three ratios were 0.96×, 1.02× and 1.16×. Across all 432 Linux comparisons, 426 had a 95% bootstrap interval entirely above 1×. These intervals describe variation within each run.

## Reproduce the held-out runs

For a local Linux x86-64 run, install Blood 0.0.22, Clang, Make, GCC, uv and Python 3.12 with headers. Run from the checkout root. Set `BLOOD_CC=clang-16` if the system Clang is too old.

```sh
set -e
uv venv --python 3.12
uv pip install -r requirements-inference.txt
make inference
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
py=.venv/bin/python
cpu=$("$py" -c 'import os; print(min(os.sched_getaffinity(0)))')
for case in visits diamonds flights; do
  dir="build/heldout/$case"
  "$py" -m inference.workloads "$case" "$dir"
  taskset -c "$cpu" "$py" -m inference.serving "$dir" --output "$dir/python.json"
  taskset -c "$cpu" "$py" -m inference.native_bench --data "$dir" --output "$dir/native.json"
done
"$py" -m inference.heldout_report build/heldout/*
```

To verify archived timings without training, run `.venv/bin/python -m inference.heldout_report evidence/heldout/*/*`. This checks matching model, input and library hashes between APIs, then recomputes medians, p95, p99, throughput and confidence intervals from the raw samples. Each job trains locally. Different CPUs can produce different model hashes. Use the manifest in each Python report to identify the exact comparison.

## Prediction benchmarks

The original synthetic workloads below informed tuning. See the [held-out models](#held-out-cpu-benchmarks) for the original Linux comparison.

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

Follow [Build from source](../README.md#build-from-source). On an unchanged checkout, check the archived library and input hashes across thread counts and regenerate the summary from the recorded samples.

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
  cp build/inference-verify.json build/inference-interchange.json evidence/
  "$py" -m inference.benchmark
  "$py" -m inference.benchmark --threads 4
  echo "$scratch/evidence"
)
```

Read the new `inference-benchmark.json` and `inference-benchmark-threads4.json` in the printed directory. The copy also contains the original Linux archives and summary. To generate a new cross-platform summary, collect the four new files from each host (verify, interchange and both benchmarks) together in one scratch copy’s `evidence/` directory. Add `-linux` before `.json` on the four Linux files and run `"$py" -m inference.report` from that copy with `py` set to the absolute path of the virtual environment’s Python.

## Build and verify

Follow the [source instructions](../README.md#build-from-source). The default `make` target builds the predictor. `make verify` runs the end-to-end suite with XGBoost as the reference and writes reports under `build/`. The suite covers prediction boundaries, interchange, feature order, malformed inputs, concurrency, early-stopped models and the CLI.

Build in a clean checkout on the target platform. On Apple silicon use macOS 15 or newer.

```sh
BLOOD_CPU=generic uv build --python 3.12
uv run --python 3.12 inference/install_check.py dist/*macosx*.whl
```

For Linux x86-64, use a glibc host with Clang and Blood 0.0.22. Verify the ABI before distributing the wheel.

```sh
export BLOOD_CPU=generic BLOOD_CC=clang BLOOD_NO_RELR=1 BLOOD_DIRECT_LD=0
uv build --python 3.12
uvx auditwheel show dist/*-linux_x86_64.whl
uvx --with patchelf auditwheel repair --plat manylinux_2_34_x86_64 -w dist dist/*-linux_x86_64.whl
uv run --python 3.12 inference/install_check.py dist/*manylinux*.whl
```

The [wheel check](../inference/install_check.py) trains a small reference model, installs the wheel and binary dependencies outside the checkout, and compares JSON and UBJSON predictions and raw margins without XGBoost in the serving environment.
