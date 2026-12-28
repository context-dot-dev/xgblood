"""Compile a second native library with fixed-width traversal and benchmark it."""

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys

import upstream


def build(width):
    # Blood requires literal array extents. Specialize an isolated copy so that
    # the portable build and its verification reports stay available for comparison.
    root = upstream.ROOT
    target = root / "build" / f"lanes{width}"
    target.mkdir(parents=True, exist_ok=True)
    for folder in ["src", "native"]:
        shutil.copytree(
            root / folder,
            target / folder,
            dirs_exist_ok=True,
            ignore=shutil.ignore_patterns(".blood", "__pycache__"),
        )
    for name in [
        "Makefile",
        "native_benchmark.py",
        "native_python.py",
        "upstream.py",
        "fixtures.py",
        "reference.py",
    ]:
        shutil.copyfile(root / name, target / name)
    (target / "evidence").mkdir(exist_ok=True)
    for base in ["before.json", "before-linux.json"]:
        shutil.copyfile(root / "evidence" / base, target / "evidence" / base)
    (target / ".work").mkdir(exist_ok=True)
    for name in ["xgb-repo", "extras"]:
        dst = target / ".work" / name
        if not dst.exists() and (root / ".work" / name).exists():
            dst.symlink_to(root / ".work" / name, target_is_directory=True)
    file = target / "src" / "predict.blood"
    source = file.read_text()
    start = source.index("@inline(always)\npriv fn batch_lanes()")
    stop = source.index("@inline(always)", start + 1)
    source = source[:start] + source[stop:]
    if source.count("batch_lanes()") != 8 or source.count("; 16]") != 5:
        raise RuntimeError(
            "Review traversal loop and scratch-array bounds before specializing"
        )
    file.write_text(
        source.replace("batch_lanes()", str(width)).replace("; 16]", f"; {width}]")
    )
    subprocess.run(
        ["make", "native", f"PYTHON={sys.executable}"], cwd=target, check=True
    )
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--lanes",
        type=int,
        choices=[8, 16],
        default=16 if platform.machine().lower() in ["arm64", "aarch64"] else 8,
    )
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    upstream.prepare()
    dest = build(args.lanes)
    subprocess.run(
        [sys.executable, "native_benchmark.py", "--repeats", "5"], cwd=dest, check=True
    )
    result = (
        "native-benchmark" + ("-linux" if sys.platform == "linux" else "") + ".json"
    )
    data = json.loads((dest / "evidence" / result).read_text())
    data["lanes"] = args.lanes
    report = (
        upstream.ROOT / "evidence" / f"native-lanes{args.lanes}-{sys.platform}.json"
    )
    report.write_text(json.dumps(data, indent=2) + "\n")
    if args.full:
        subprocess.run(
            [sys.executable, "native_python.py", "--full"],
            cwd=dest,
            check=True,
            env={**os.environ, "XGBLOOD_EXTRAS": "1"},
        )
        suffix = "-linux" if sys.platform == "linux" else ""
        verified = json.loads(
            (dest / "evidence" / f"native-python-full{suffix}.json").read_text()
        )
        if verified["library_sha256"] != data["engines"]["blood"]["library_sha256"]:
            raise RuntimeError(
                "Benchmark and upstream tests loaded different libraries"
            )
        path = (
            upstream.ROOT
            / "evidence"
            / f"native-lanes{args.lanes}-python-{sys.platform}.json"
        )
        path.write_text(json.dumps(verified, indent=2) + "\n")
