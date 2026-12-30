# XGBlood CLI

This Node 20+ launcher runs the matching installed Python package locally.
It does not install Python, train models or upload files. Use CPython 3.12
on Linux x64 (glibc 2.34+) or macOS 15+ arm64 (brew install libomp).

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
2D NumPy rows in training order. [Try generated data](https://github.com/context-dot-dev/xgblood#check-your-model).
