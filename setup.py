"""Build the two Blood libraries and the CPython buffer extension for a wheel."""

import os
import platform
import subprocess
import sys
from pathlib import Path

from setuptools import Extension, setup
from setuptools.command.bdist_wheel import bdist_wheel
from setuptools.command.build_ext import build_ext

if sys.platform == "darwin":
    # Blood emits a host-only dylib even when Python itself is universal2.
    os.environ["ARCHFLAGS"] = f"-arch {platform.machine()}"
    os.environ.setdefault("MACOSX_DEPLOYMENT_TARGET", "15.0")
    target = ["-mmacosx-version-min=15.0"]
    suffix, loader = "dylib", "@loader_path"
else:
    target = []
    suffix, loader = "so", "$ORIGIN"


class HostWheel(bdist_wheel):
    def get_tag(self):
        impl, abi, tag = super().get_tag()
        if sys.platform == "darwin" and tag.endswith("_universal2"):
            tag = tag.removesuffix("universal2") + platform.machine()
        return impl, abi, tag


class BuildBlood(build_ext):
    def run(self):
        libraries = [f"build/{name}.{suffix}" for name in ("libxgblood", "libxgblood_inference")]
        subprocess.run(["make", "-B", *libraries], check=True)
        super().run()
        for library in libraries:
            self.copy_file(library, str(Path(self.build_lib) / "xgblood"))


setup(
    cmdclass={"build_ext": BuildBlood, "bdist_wheel": HostWheel},
    ext_modules=[
        Extension(
            "xgblood.inference._arrays",
            ["inference/arrays.c"],
            include_dirs=["build"],
            library_dirs=["build"],
            libraries=["xgblood_inference"],
            extra_compile_args=["-std=c11", "-O3", "-g0", *target],
            extra_link_args=[f"-Wl,-rpath,{loader}/..", *target],
        )
    ],
)
