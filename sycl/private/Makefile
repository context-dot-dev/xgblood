include Makefile
PRIVATE_SRC := $(wildcard src/*.blood native/*.blood sycl/private/*.blood)
PRIVATE_ABI := $(wildcard native/*.blood sycl/private/*.blood)

build/private-sycl/libengine.a: $(PRIVATE_SRC) sycl/private/Makefile
	mkdir -p build/private-sycl/source
	rm -f build/private-sycl/source/*.blood
	cp $(PRIVATE_SRC) build/private-sycl/source/
	sed 's/symbols: \[/symbols: [$(shell sed -n 's/^@export(\("xgn_[a-z_]*"\)).*/\1,/p' $(PRIVATE_ABI)) /' src/package.blood > build/private-sycl/source/package.blood
	cd build/private-sycl/source && $(BLOOD) build xgblood --release --opt 3 --emit staticlib --emit-header ../xgb.h -o ../libengine.a
