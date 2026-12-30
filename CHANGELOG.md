# Changelog

## Unreleased

- Prepare registry wheels with a verification extra and an optional npm CLI launcher.
- Add isolated verification, manual publishing and a standalone installation guide.

## 0.1.0

- Serve saved JSON and UBJSON tree models with NumPy and native CPU kernels.
- Honor saved early stopping by default. Use all trees explicitly for raw Booster behavior.
- Compare predictions and margins before timing warm batches.
- Retire experimental training and GPU APIs. See [migration notes](docs/port.md#release-notes)
  and [original wheel measurements](docs/port.md#linux-wheel).
