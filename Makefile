BLOOD ?= $(if $(wildcard $(HOME)/.blood/bin/blood),$(HOME)/.blood/bin/blood,blood)
PYTHON ?= .venv/bin/python
EXT := $(if $(filter Darwin,$(shell uname)),dylib,so)

.PHONY: all inference verify
all: inference

inference: xgblood/inference/_arrays.so

build/libxgblood_inference.$(EXT): $(wildcard src/*.blood) Makefile
	mkdir -p build
	cd src && $(BLOOD) build xgblood --release --opt 3 --emit cdylib --emit-header ../build/inference.h -o ../$@

ifeq ($(EXT),dylib)
ARRAY_LINK := -bundle -undefined dynamic_lookup -Wl,-rpath,@loader_path/../../build
else
ARRAY_LINK := -shared -Wl,-rpath,'$$ORIGIN/../../build'
endif

xgblood/inference/_arrays.so: inference/arrays.c build/libxgblood_inference.$(EXT)
	$(CC) -std=c11 -O3 -fPIC -Ibuild -I"$$($(PYTHON) -c 'import sysconfig;print(sysconfig.get_path("include"))')" $(ARRAY_LINK) $< -Lbuild -lxgblood_inference -o $@

verify: inference
	$(PYTHON) -m inference.verify
	$(PYTHON) -m inference.interchange
	$(PYTHON) -m inference.columns
	$(PYTHON) -m inference.stress
	$(PYTHON) -m tests.cli
	$(PYTHON) -m tests.early_stopping
	$(PYTHON) -m tests.ubjson

.PHONY: bench-env reproduce reproduce-unseen verify-unseen
bench-env:
	uv venv --allow-existing --python 3.12 build/bench-env
	uv pip install --python build/bench-env/bin/python -r requirements-extra-bench.txt
	$(MAKE) inference PYTHON=build/bench-env/bin/python

reproduce: bench-env
	OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 \
		build/bench-env/bin/python -m inference.replicate $(BENCH_ARGS)

reproduce-unseen: bench-env
	OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 \
		build/bench-env/bin/python -m inference.unseen --run $(UNSEEN_SLOT)

verify-unseen:
	uv run --no-project --python 3.12 --with numpy==2.5.5 python -m inference.unseen
