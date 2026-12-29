"""Check binary model loading and malformed encodings through the public API."""

import json
from pathlib import Path
from struct import pack
from tempfile import TemporaryDirectory

import numpy as np
import xgboost as xgb

from xgblood import load_model


def main():
    rows = np.arange(256, dtype=np.float32).reshape(-1, 2)
    matrix = xgb.DMatrix(rows, label=rows[:, 0], feature_names=["Δ", "東京"], nthread=1)
    model = xgb.train({"nthread": 1}, matrix, 4)
    raw = bytes(model.save_raw(raw_format="ubj"))
    key = b"L" + pack(">q", 7) + b"learner"
    huge = pack(">q", 2**63 - 1)
    malformed = {
        "duplicate": raw[:-1] + key + b"Z}",
        "nested": raw[:-1]
        + b"L"
        + pack(">q", 1)
        + b"x"
        + (b"[#L" + pack(">q", 1)) * 1000
        + b"Z}",
        "negative string length": raw.replace(key, b"L" + pack(">q", -1), 1),
        "invalid utf8": raw.replace("Δ".encode(), b"\xff\xff", 1),
        "long array": raw.replace(b"[#L", b"[#L" + huge, 1),
        "long typed array": raw.replace(b"[$d#L", b"[$d#L" + huge, 1),
        "unknown type": raw.replace(b"[$d#L", b"[$X#L", 1),
        "missing count": raw.replace(b"[$d#L", b"[$dL", 1),
    }
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "model.ubj"
        path.write_bytes(raw)
        np.testing.assert_array_equal(
            load_model(path).predict(rows), model.predict(matrix)
        )
        for case, data in malformed.items():
            assert data != raw
            path.write_bytes(data)
            try:
                load_model(path)
            except ValueError:
                continue
            raise AssertionError(f"Accepted {case}")
    report = Path("build/ubjson.json")
    report.parent.mkdir(exist_ok=True)
    report.write_text(
        json.dumps({"rows": len(rows), "rejected": list(malformed)}, indent=2) + "\n"
    )
    print("UBJSON verified", report)


if __name__ == "__main__":
    main()
