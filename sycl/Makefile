# AdaptiveCpp's OpenMP backend executes host-callable Blood kernels with system USM.
# Build from the repository root with make -f sycl/Makefile verify-sycl.
include Makefile
ACPP ?= acpp
ENGINE_SRC := $(wildcard src/*.blood native/*.blood sycl/*.blood)
SYCL_ABI := $(wildcard native/*.blood sycl/*.blood)

build/sycl/libengine.a: $(ENGINE_SRC) sycl/Makefile
	mkdir -p build/sycl/source
	rm -f build/sycl/source/*.blood
	cp $(ENGINE_SRC) build/sycl/source/
	sed 's/symbols: \[/symbols: [$(shell sed -n 's/^@export(\("xgn_[a-z_]*"\)).*/\1,/p' $(SYCL_ABI)) /' src/package.blood > build/sycl/source/package.blood
	cd build/sycl/source && $(BLOOD) build xgblood --release --opt 3 --emit staticlib --emit-header ../xgb.h -o ../libengine.a

build/sycl/libxgboost.so: build/sycl/libengine.a native/abi.cpp $(wildcard native/*.inc) sycl/dispatch.hpp sycl/Makefile
	$(PYTHON) -c "import upstream; upstream.prepare()"
	$(ACPP) --acpp-targets=omp -DXGBLOOD_SYCL -std=c++17 -O3 -fPIC -shared -fvisibility=hidden -I.work/xgb-repo/include -Ibuild/sycl native/abi.cpp $< $$(pkg-config --cflags --libs json-c) -lm -pthread -o $@

.PHONY: verify-sycl
verify-sycl: build/sycl/libxgboost.so
	$(PYTHON) sycl_verify.py
