# xgblood — Technical design memo

## Decision

Build an independent CPU implementation of XGBoost, starting with dense float32 `gbtree`, `hist`, squared-error regression and binary logistic classification. Optimize inference and training independently.

The 50 reports identify promising mechanisms. None establishes Blood performance or supplies a complete compatibility specification. The pinned upstream CPU wheel is the oracle.

## 1. Training architecture

**First priority — reproduce numerical behavior** (reports 1, 2, 11, 13, 15, 16, 47–49).

- Implement global quantile cuts, bin assignment, gradient/Hessian accumulation, split enumeration, row partitioning and leaf updates.
- Resolve duplicate cuts, weighting, candidate ordering, equal-gain ties, missing-only splits and default directions against the pinned implementation.
- Match accumulator precision, reduction order, regularization, clipping, intercept initialization and objective transformations.
- Distinguish `hist` quantization from Hessian-weighted `approx` sketches. The reports do not establish interchangeable semantics.

**Second priority — reduce memory traffic** (3, 4, 12, 40, 45, 46).

- Quantize once into the narrowest lossless bin representation. Preserve missingness separately where necessary.
- Use contiguous storage, reusable row partitions and cache-sized feature blocks.
- Build smaller-child histograms and derive siblings by subtraction, subject to numerical parity. Upstream reportedly already performs subtraction, limiting incremental gains.
- Compare thread-private histograms against feature partitioning. Private storage costs \(O(\text{threads} \times \text{features} \times \text{bins})\).
- Investigate SIMD scatter, padding and prefetching only after profiling bandwidth and cache misses.

Exclude GOSS, lossy feature bundling and changed quantile algorithms from the faithful path (44).

## 2. Inference architecture

| Priority | Design | Tradeoff | Reports |
|---|---|---|---|
| 1 | Prepared predictor, compact contiguous nodes, cached configuration | Requires rigorous invalidation | 26–28, 41 |
| 2 | Cache-blocked traversal and SIMD across rows | Gather latency and divergent paths | 10, 24, 25, 46 |
| 3 | Feature-grouped leaf-elimination bitmasks | Mask storage grows with tree size | 5, 6, 9 |
| 4 | Specialized compiled traversal and branch hints | Compilation cost, instruction-cache pressure, distribution drift | 7, 8, 42, 50 |

Retain Blood’s scalar traversal as the internal reference. Preserve tree-order accumulation, float32 thresholds, strict `<` comparisons and node-local missing defaults. Integer threshold ranks are acceptable only when lossless. Exclude FP16 leaves and approximate quantization (23). Defer dense matrix conversion (43).

## 3. Plausible speed ceilings

These are engineering hypotheses, with **no Blood measurements**.

- **Training:** Target low-single-digit improvements initially. Reports 3 and 40 cite the same LightGBM workload with 69% histogram time. Even eliminating that entire component would cap improvement at 3.23× under that hypothetical profile.
- **Inference:** Single-digit gains are plausible. Double-digit gains warrant investigation for setup-dominated calls or favorable forests (6, 27, 28, 46, 50). Published results use heterogeneous baselines.
- **1000×:** Unsupported. Amdahl’s law requires the remaining unchanged work to consume at most 0.1% of baseline time. Claim it only after measuring ≥1000× on the specified workload.

## 4. Acceptance and benchmarking

Freeze fixtures before optimization.

1. **Shared-tree inference:** Compare every held-out margin and transformed output, child identity, default direction, threshold equality and both adjacent float32 values.
2. **Independent training:** Match all specified parameters, matrices and threads with sampling disabled. Compare each round’s splits, thresholds, leaf assignments, values and held-out outputs. Exercise ties, constants, weights, empty children, missing-only signals, invalid inputs, reload and interoperability.
3. **Failure gate:** Require absolute error ≤ `1e-5 + 1e-5 × abs(reference)` everywhere. Reject NaNs and shape mismatches. Flag structural disagreements independently.
4. **Timing:** Include quantization in raw-array training. Separately measure resident inference, conversion, startup, first use and serialization. Compare warmed in-place and cached-DMatrix upstream prediction with fresh computation. Alternate repeated runs, preserve observations, hardware and versions, and report median upstream/Blood ratios exclusively for passing workloads.

## 5. Compatibility backlog

Track every uncovered capability explicitly, including additional objectives, metrics, boosters, tree methods, sparsity, categories, sampling, constraints, ranking, multiple outputs, custom gradients, missing sentinels, base margins, continuation, early stopping, explanations, serialization versions, bindings, external memory, distributed execution and accelerators (14, 17–22, 29–39).

Unsupported inputs must fail explicitly. Upstream fallback earns zero credit. Shared-tree parity establishes inference compatibility alone. Full replacement remains contingent on the entire contract.