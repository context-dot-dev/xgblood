"""Run two disabled distributed scenarios separately from upstream's normal suite."""

import hashlib
import json
import os
import sys

import native_python as native
import upstream


def pytest_collection_modifyitems(items):
    assert len(items) == 2
    for item in items:
        assert item.name in ["test_worker_restarted", "test_worker_left"]
        assert sum(marker.name == "skip" for marker in item.own_markers) == 1
        item.own_markers[:] = [
            marker for marker in item.own_markers if marker.name != "skip"
        ]


if __name__ == "__main__":
    import pytest

    status = native.prepare()
    sys.path.insert(0, str(native.stage))
    path = "tests/test_distributed/test_with_dask/test_with_dask.py"
    os.chdir(upstream.REPO)
    code = pytest.main(
        [
            "-p",
            "native_audit",
            "--timeout=60",
            "-q",
            "--tb=short",
            path + "::test_worker_left",
            path + "::test_worker_restarted",
        ],
        plugins=[sys.modules[__name__]],
    )
    result = {
        "commit": upstream.REV,
        "library_sha256": hashlib.sha256(native.lib.read_bytes()).hexdigest(),
        "note": "Supplemental run. Removed unconditional skip markers at collection only.",
        "cases": json.loads(status.read_text()),
        "returncode": int(code),
    }
    (native.root / "evidence/native-worker-loss-linux.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    sys.exit(code)
