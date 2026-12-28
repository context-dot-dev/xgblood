"""Check raw inference measurements against their models and regenerate the summary."""

import json
from pathlib import Path
from statistics import median

import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "evidence"


def read(stem, suffix):
    return json.loads((ROOT / f"inference-{stem}{suffix}.json").read_text())


def summarize(suffix):
    verification = read("verify", suffix)
    tests = verification["cases"]
    libraries = {
        "upstream": verification["upstream_sha256"],
        "direct": verification["blood_sha256"],
        "prepared": verification["accelerator_sha256"],
        "buffers": verification["buffers_sha256"],
    }
    other = read("interchange", suffix)
    assert len(tests) == 16 and len(other["cases"]) == 31
    result = {
        "xgboost": verification["xgboost"],
        "verification_max_error": max(
            max(c["max_abs_error"].values()) for c in tests.values()
        ),
        "interchange_max_error": max(
            max(c["max_abs_error"].values()) for c in other["cases"].values()
        ),
    }
    assert other["xgboost"] == result["xgboost"] == "3.5.0"
    assert result["verification_max_error"] <= 1e-6
    assert result["interchange_max_error"] <= 1e-5
    reference = read("benchmark", suffix)
    for threads in (1, 4):
        data = reference if threads == 1 else read("benchmark-threads4", suffix)
        assert data["libraries_sha256"] == libraries
        assert data["threads"] == {
            "upstream": threads,
            "direct": 1,
            "prepared": threads,
            "preallocated": threads,
        }
        assert data["cases"].keys() == {"binary", "deep", "missing", "multiclass"}
        summary = {}
        for rows, repeats in (("1", 257), ("32", 129), ("4096", 61), ("65536", 41)):
            cases = {}
            for name, case in data["cases"].items():
                original = reference["cases"][name]
                for key in ("train_sha256", "model_sha256", "packed_bytes"):
                    assert case[key] == original[key]
                assert case["packed_bytes"] > 0
                batch = case["batches"][rows]
                for key in ("input_sha256", "oracle_sha256"):
                    assert batch[key] == original["batches"][rows][key]
                assert max(batch["max_abs_error"].values()) <= 1e-6
                timings = batch["timings"]
                for method in data["threads"]:
                    t = timings[method]
                    series = t["samples_ns"]
                    assert len(series) == repeats and min(series) > 0
                    np.testing.assert_allclose(
                        np.percentile(series, [50, 95]),
                        [t["p50_ns"], t["p95_ns"]],
                        rtol=1e-12,
                    )
                cases[name] = {
                    k: timings[k]["p50_ns"] / timings["prepared"]["p50_ns"]
                    for k in ["upstream", "direct"]
                }
            summary[rows] = {}
            for base in ["upstream", "direct"]:
                speedups = [c[base] for c in cases.values()]
                summary[rows][base] = {
                    "median": median(speedups),
                    "min": min(speedups),
                    "max": max(speedups),
                    "wins": sum(v > 1 for v in speedups),
                }
        result[str(threads)] = summary
    return result


if __name__ == "__main__":
    report = {
        name: summarize(suffix) for name, suffix in [("macOS", ""), ("Linux", "-linux")]
    }
    (ROOT / "inference-summary.json").write_text(json.dumps(report, indent=2) + "\n")
