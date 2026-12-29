#!/bin/bash
set -eu
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
uv venv --allow-existing --python 3.12 build/bench-env
uv pip install --python build/bench-env/bin/python -r requirements-extra-bench.txt
make inference PYTHON=build/bench-env/bin/python
build/bench-env/bin/python blind.py "$1"
