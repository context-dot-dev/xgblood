BLOOD ?= $(if $(wildcard $(HOME)/.blood/bin/blood),$(HOME)/.blood/bin/blood,blood)
PYTHON ?= .venv/bin/python
EXT := $(if $(filter Darwin,$(shell uname)),dylib,so)
ifeq ($(shell uname),Darwin)
NATIVE_FLAGS := -Wl,-install_name,@rpath/libxgboost.dylib
endif

.PHONY: all verify benchmark
all: build/libxgblood.$(EXT)

build/libxgblood.$(EXT): $(wildcard src/*.blood) Makefile
	mkdir -p build
	cd src && $(BLOOD) build xgblood --release --opt 3 --emit cdylib --emit-header ../build/xgb.h -o ../$@

verify: all
	$(PYTHON) benchmark.py --verify
	$(PYTHON) e2e_objectives.py
	$(PYTHON) e2e_interchange.py
	$(PYTHON) e2e_training.py
	$(PYTHON) e2e_shap.py
	$(PYTHON) e2e_constraints.py
	$(PYTHON) e2e_methods.py
	$(PYTHON) e2e_sampling.py
	$(PYTHON) e2e_categorical.py
	$(PYTHON) e2e_special.py
	$(PYTHON) e2e_dart.py
	$(PYTHON) e2e_boosters.py
	$(PYTHON) e2e_update.py
	$(PYTHON) e2e_metrics.py
	$(PYTHON) e2e_workers.py
	$(PYTHON) e2e_quantile.py
	$(PYTHON) e2e_inputs.py
	$(PYTHON) e2e_random.py

benchmark: all
	$(PYTHON) benchmark.py

.PHONY: upstream ftlc
upstream: all
	$(PYTHON) upstream.py

ftlc: all
	$(PYTHON) ftlc_experiment.py

.PHONY: native verify-native
native: build/native/libxgboost.$(EXT)

build/native/libengine.a: $(wildcard src/*.blood native/*.blood) Makefile
	mkdir -p build/native/source
	rm -f build/native/source/*.blood
	cp src/*.blood native/*.blood build/native/source/
	sed 's/symbols: \[/symbols: [$(shell sed -n 's/^@export(\("xgn_[a-z_]*"\)).*/\1,/p' native/*.blood) /' src/package.blood > build/native/source/package.blood
	cd build/native/source && $(BLOOD) build xgblood --release --opt 3 --emit staticlib --emit-header ../xgb.h -o ../libengine.a

build/native/libxgboost.$(EXT): build/native/libengine.a native/abi.cpp $(wildcard native/*.inc) Makefile $(wildcard src/*.blood native/*.blood)
	$(PYTHON) -c "import upstream; upstream.prepare()"
	$(CXX) -std=c++17 -O3 -Wall -Wextra -Werror=return-type -fPIC -shared $(NATIVE_FLAGS) -fvisibility=hidden -I.work/xgb-repo/include -Ibuild/native native/abi.cpp $< $$(pkg-config --cflags --libs json-c) -lm -pthread -o $@

verify-native: native
	$(PYTHON) native_verify.py

.PHONY: inference
inference: all xgblood/inference/_arrays.so

build/libxgblood_inference.$(EXT): $(wildcard src/*.blood) inference/packed.blood inference/sparse.blood Makefile
	mkdir -p build/inference
	cp src/*.blood inference/packed.blood inference/sparse.blood build/inference/
	sed 's/symbols: \[/symbols: ["xgb_pack", "xgb_score", "xgb_csr_index", "xgb_score_csr", /' src/package.blood > build/inference/package.blood
	cd build/inference && $(BLOOD) build xgblood --release --opt 3 --emit cdylib --emit-header ../inference.h -o ../../$@

ifeq ($(EXT),dylib)
ARRAY_LINK := -bundle -undefined dynamic_lookup -Wl,-rpath,@loader_path/../../build
else
ARRAY_LINK := -shared -Wl,-rpath,'$$ORIGIN/../../build'
endif

xgblood/inference/_arrays.so: inference/arrays.c build/libxgblood_inference.$(EXT)
	$(CC) -std=c11 -O3 -fPIC -Ibuild -I"$$($(PYTHON) -c 'import sysconfig;print(sysconfig.get_path("include"))')" $(ARRAY_LINK) $< -Lbuild -lxgblood_inference -o $@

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
