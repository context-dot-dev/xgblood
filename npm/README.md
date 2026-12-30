# XGBlood CLI

Node 20+ can run `npx xgblood@0.1.0 --help` without Python.
For verification and timing, use Linux x64 (glibc 2.34+) or macOS 15+
arm64 (brew install libomp). Models and rows stay local.

With [uv](https://docs.astral.sh/uv/) on PATH you can skip the first three
commands. The launcher checks python3.12 for a matching XGBlood install
with comparison dependencies. If missing, uv can download CPython 3.12,
`xgblood[verify]==0.1.0` and binary dependencies into an isolated environment.
Set XGBLOOD_PYTHON to disable automatic setup.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install 'xgblood[verify]==0.1.0'
npx xgblood@0.1.0 --help
npx xgblood@0.1.0 verify model.json --data test.npy
npx xgblood@0.1.0 bench model.json --data test.npy
```

Set XGBLOOD_PYTHON to an absolute Python executable path if needed.
Isolated imports ignore user site packages. Use only trusted models and
2D NumPy rows in training order. [Try generated data](https://xgblood.context.dev/#example).
