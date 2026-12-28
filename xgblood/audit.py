"""Verify the native backend inside every pytest worker."""

from pathlib import Path


def pytest_sessionstart(session):
    import xgboost

    from . import _lib
    from .bridge import API

    assert isinstance(xgboost.core._LIB, API)
    assert xgboost.build_info()["engine"] == "Blood"
    assert Path(xgboost.build_info()["libxgboost"]).samefile(_lib._name)


def pytest_terminal_summary(terminalreporter):
    """Keep expected failures and unexpected passes distinct from the JUnit totals."""
    import json
    import os

    path = os.environ.get("XGBLOOD_STATUS_FILE")
    if path:
        counts = {
            key: [case.nodeid for case in terminalreporter.stats.get(key, ())]
            for key in ("xpassed", "xfailed", "passed", "skipped", "failed", "error")
        }
        Path(path).write_text(json.dumps(counts))
