# Roadmap

- Validate the registry installation path on both supported platforms and track
  compatibility with new CPython and XGBoost releases before expanding support.
- Expand synthetic parity coverage for sparse data, categorical splits and
  early stopping. Preserve the existing blind benchmark as a historical baseline.
- Measure cold start and large batches separately from repeated small requests.

These are priorities, not release commitments. Training and GPU inference
remain outside the CPU serving project.
