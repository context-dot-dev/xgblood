# Acceptance criteria before optimization

The oracle is the CPU implementation in the pinned upstream XGBoost wheel. Blood must compute its own trees and scores. Loading a reference tree only qualifies for inference parity. Never credit a fallback to upstream. Refuse unsupported inputs explicitly.

* On shared serialized trees compare raw margins and transformed outputs row by row against upstream. Include held-out examples, missing values, exact thresholds and both neighboring float32 values. A numeric split goes left strictly below its threshold. Check child identities and default directions. Require absolute error ≤ 1e-5 + 1e-5 × abs(reference) on every output. Reject NaNs and shape mismatches.
* Train independently on the same float32 matrices with matching objective, base score, learning rate, rounds, depth, regularization, minimum child weight, bin count, thread count and no sampling. Check held-out margins and predictions with the same tolerance. Compare split features, thresholds, leaf assignments and leaf values on deterministic fixtures. Flag disagreements even when aggregate error is small. Exercise ties, constants, weights, empty children, missing-only signals and invalid input. Check model reload and interoperability.
* Full parity additionally needs all public objectives, metrics, boosters and tree methods, sparsity and categories, sampling, constraints, ranking groups, missing sentinels, base margins, multiple outputs, custom gradients, continuation, early stopping, explanations, serialization versions, bindings, out-of-core, distributed and accelerator paths. Record uncovered items. Passing a subset does not qualify as a full replacement.
* Time CPU training from raw arrays to trained model including quantization. Measure resident-model inference on identical data separately from conversion, startup and serialization. Include first-use costs separately. Compare warmed upstream in-place prediction and a cached DMatrix with fresh output computation. Use the same thread budget, repeat and alternate order, preserve raw observations, identify hardware and versions, and report median upstream time divided by median Blood time. Report correctness failures separately and exclude them from speedup claims. No extrapolation to other workloads. A 1000× claim requires a measured ratio ≥ 1000 on the stated workload.

## Additional compatibility gates

Compare automatic intercepts, fractional weights, imbalanced classes, transformed responses and explicit intercepts across the objective matrix. Verify continuation and a staged run preserve split identities and output shapes. Check early stopping against identical held-out metrics and patience, including the last non-improving round. Verify absent, invalid and boundary parameters, wrong model buffers and unsupported inputs are rejected before unsafe calls. Check contribution sums and individual terms against the oracle. Reject speedups for any fixtures that fail their parity gate.

## Split restrictions

Against CPU hist, compare full trees, predictions and routing on monotone splits in both directions, an unconstrained feature within constrained subtrees, overlapping interaction groups, unlisted features, weighted rows, missing values and capped depth-wise leaf counts. Probe sorted feature sweeps for monotonicity. Ensure custom missing sentinels are indistinguishable from NaN and input buffers are unchanged.

## Upstream acceptance

Run unmodified tests from the pinned release. Fail clearly if the bridge cannot supply a requested operation. Audit the loaded Python binding and native engine path. Report suite and test counts including failures, errors and skips. Separate import, marshalling, model behavior, dependency failures, hardware-only tests and unrun suites. The differential fixtures cannot substitute for upstream test results.

## CPU tree methods and generated predictors

Compare exact and approximate training against the corresponding upstream updater. Check direction on dense and sparse columns, midpoint rounding, missing-only splits, repeated values, gradient-dependent cuts, reloading and neighboring float32 probes. Detect any differences in features, leaf IDs and predictions. Generated C++ must reproduce every reference margin including NaNs in the inputs. Only compare compilers using identical source and include both link time and repeated execution.

Exercise the native training and quantile APIs through the unmodified XGBoost
package and C caller. Check mixed numeric and categorical columns, category gaps,
NaNs, empty columns, reference batches, zero weights and ranking groups. Reject
out-of-range or fractional category codes, nonmonotone group boundaries, bad
base scores and inconsistent replay data. Check public cut offsets, the first
numeric sentinel and final upper bound, category mask offsets across rounds,
unchanged log-link and expectile margins, and convergence with an initially
zero linear model. Compare with the pinned wheel and keep the upstream test
report and the custom-gradient differential results with their library hashes.

For the private C++ interface, compile the pinned GoogleTest sources unchanged.
Keep header and host support tests distinct from calls into the Blood engine.
Exercise objective configuration round trips, tensor shape, margin conversion,
invalid labels, empty inputs, multioutput intercepts, zero-weight batches,
large negative logits, and target-major to row-major gradient transposition.
Compare the collected case names with the reference GoogleTest report. Preserve
failures, disabled cases and tests that have no linked implementation.

For CPU row parallelism, run the native benchmark with both engines at the same thread count.
Require prediction, raw margin and leaf parity for independently trained and imported models.
Use uneven row counts, multi-output and missing entries. Check partial ranges and contributions
separately. Reject malformed base margins before partitioning. Keep small batches serial so
task scheduling does not dominate single-row latency. Retain the full timing samples and
the two library hashes, including workloads that regress.

For SYCL C++ coverage, build upstream with PLUGIN_SYCL enabled and compare
the inventory with the CPU suite. Run every additional case unmodified on an
OpenCL CPU device. Check device residency of gradients and fitted intercepts,
configuration round trips, objective dispatch, predictions and histogram updates.
Record any upstream support objects linked into the test program.
For SYCL gradient pages, compare dense and sparse hit counts to CPU on the
same matrices, including 8-, 16- and 32-bit bins, unsorted rows and missing
entries. Check single-precision weights, class frequencies and empty pages.
For individual SYCL histogram stages, check subsampling with negative Hessians,
repeated calls with different seeds, parent minus sibling histograms, feature
offsets, both default directions, root gradients and split gain for float and
double accumulation. Keep the original tests and record all failures.
Exercise the private SYCL device vector through CPU and plugin suites. Verify
device selection, access rights after const and mutable views, moves, copies,
zero-sized inputs, resizing and device-to-host synchronization. Preserve
device-only access during intercept fitting and host mutation after a resize.
