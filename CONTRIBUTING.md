# Contributing

Read the [conduct policy](CODE_OF_CONDUCT.md). Report sensitive issues
[privately](SECURITY.md). Contributors with repository access can open
an issue before changing interfaces or benchmark methodology. External
users can reach [Context](https://context.dev).

Follow [the source setup](README.md#build-from-source) in a clean checkout.
Use Blood 0.0.22, CPython 3.12 and the pinned comparison requirements.

```sh
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
make verify
make verify-unseen
```

Add a regression test with synthetic inputs and wire it into Make if needed.
Compare both margins and transformed predictions. Never commit private models,
datasets or local paths. Keep archived evidence and historical commit IDs
intact. Record new measurements separately with platform, thread budget,
versions and reproduction commands. Include losses as well as wins.

Run `bash ci/check.sh` in a fresh checkout for the complete package gate.
See [operations](OPERATIONS.md) for tools. Submit focused PRs against main,
describe compatibility changes and confirm you can contribute the work
under Apache 2.0. Credit upstream work in THIRD-PARTY.md.
