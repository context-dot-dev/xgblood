include Makefile
CUDA_HOME ?= /usr/local/cuda
ifneq ($(NCCL_HOME),)
NCCL_FLAGS = -DXGBLOOD_NCCL -I$(NCCL_HOME)/include -ldl
endif

.PHONY: native-cuda verify-cuda check-cuda-flags
native-cuda: build/cuda/libxgboost.so

build/cuda/flags: check-cuda-flags
	mkdir -p build/cuda
	@printf '%s\n' '$(CUDA_HOME) $(NCCL_FLAGS)' | cmp -s - $@ || printf '%s\n' '$(CUDA_HOME) $(NCCL_FLAGS)' > $@

build/cuda/kernels.inc: cuda/compile.py $(wildcard cuda/kernels/*.blood)
	BLOOD="$(BLOOD)" $(PYTHON) cuda/compile.py

build/cuda/libengine.a: $(wildcard src/*.blood native/*.blood) cuda/dispatch.blood cuda/Makefile
	mkdir -p build/cuda/source
	rm -f build/cuda/source/*.blood
	cp src/*.blood native/*.blood build/cuda/source/
	cp cuda/dispatch.blood build/cuda/source/backend.blood
	sed 's/symbols: \[/symbols: ["xgb_cuda_histogram", "xgb_cuda_paths", $(shell sed -n 's/^@export(\("xgn_[a-z_]*"\)).*/\1,/p' native/*.blood) /' src/package.blood > build/cuda/source/package.blood
	cd build/cuda/source && $(BLOOD) build xgblood --release --opt 3 --emit staticlib --emit-header ../xgb.h -o ../libengine.a

build/cuda/libxgboost.so: build/cuda/libengine.a build/cuda/kernels.inc build/cuda/flags native/abi.cpp $(wildcard native/*.inc cuda/*.inc) cuda/Makefile
	$(PYTHON) -c "import upstream; upstream.prepare()"
	$(CXX) -std=c++17 -O3 -Wall -Wextra -Werror=return-type -fPIC -shared -fvisibility=hidden -DXGBLOOD_CUDA $(NCCL_FLAGS) -I$(CUDA_HOME)/include -I.work/xgb-repo/include -Ibuild/cuda native/abi.cpp $< $$(pkg-config --cflags --libs json-c) -L$(CUDA_HOME)/lib64/stubs -lcuda -lm -pthread -o $@

verify-cuda: native-cuda
	$(PYTHON) cuda_verify.py
