"""Check the shared object actually loaded in the driver and each pytest worker."""

import json
import os
import sys
from pathlib import Path


def pytest_sessionstart(session):
    import xgboost

    assert xgboost.build_info()["BLOOD"]
    assert Path(xgboost.core._LIB._name).samefile(os.environ["XGBLOOD_NATIVE"])
    assert "xgblood.bridge" not in sys.modules


def pytest_terminal_summary(terminalreporter):
    counts = {
        key: [case.nodeid for case in terminalreporter.stats.get(key, ())]
        for key in ("xpassed", "xfailed", "passed", "skipped", "failed", "error")
    }
    Path(os.environ["XGBLOOD_STATUS_FILE"]).write_text(json.dumps(counts))
