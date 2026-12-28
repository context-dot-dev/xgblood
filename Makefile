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
