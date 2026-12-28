"""Report actual CUDA work separately from upstream pass/fail status."""
import ctypes
import json
import os
from pathlib import Path

import pytest

lib = ctypes.CDLL(os.environ["XGBLOOD_NATIVE"])
counter = lib.XGBloodCUDAKernelCount
counter.argtypes = [ctypes.c_int]
counter.restype = ctypes.c_uint64
launches = {}


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item):
    start = [counter(i) for i in range(4)]
    yield
    launches[item.nodeid] = [counter(i) - start[i] for i in range(4)]


def pytest_sessionfinish(session, exitstatus):
    Path(os.environ["XGBLOOD_CUDA_LAUNCHES"]).write_text(json.dumps(launches))
