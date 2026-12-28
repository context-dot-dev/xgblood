"""Run one upstream cross-platform phase. Transfer both trusted model files between hosts."""

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

import upstream


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("train", "inference"))
    parser.add_argument(
        "model", type=Path, help="Path to the .ubj model and its paired .pkl file"
    )
    parser.add_argument(
        "--native",
        action="store_true",
        help="Use the unmodified frontend with the native shared object",
    )
    parser.add_argument(
        "--cuda",
        action="store_true",
        help="Train with native CUDA on Linux or verify those artifacts on native macOS",
    )
    args = parser.parse_args()
    if args.model.suffix != ".ubj":
        parser.error("Expected a .ubj model path")

    artifacts = (args.model, args.model.with_suffix(".pkl"))

    def hashes():
        return {file.name: hashlib.sha256(file.read_bytes()).hexdigest() for file in artifacts}

    if args.cuda:
        args.native = True
        if args.phase == "train":
            if sys.platform != "linux":
                parser.error("CUDA training requires Linux")
        else:
            if sys.platform != "darwin":
                parser.error("CUDA cross-platform inference requires macOS")
            # Only use a trusted training report and verify the transfer before unpickling.
            training = json.loads((upstream.ROOT / "evidence/cuda-cross-train-linux.json").read_text())
            assert training["commit"] == upstream.REV and training["cuda_enabled"]
            if hashes() != training["artifact_sha256"]:
                raise RuntimeError("The transferred model pair does not match the training report")

    if args.native:
        import native_python

        if args.cuda:
            native_python.stage = upstream.ROOT / "build/cuda-cross"
            native_python.pkg = native_python.stage / "xgboost"
            if args.phase == "train":
                native_python.lib = upstream.ROOT / "build/cuda/libxgboost.so"
                trace = native_python.stage / "launches.log"
                trace.unlink(missing_ok=True)
                os.environ["XGBLOOD_CUDA_TRACE"] = str(trace)
        native_python.prepare()
    else:
        upstream.prepare()
    test = "tests/cross-platform/test_cross_platform_model.py"
    check = "import xgboost as x; assert x.build_info()['engine'] == 'Blood'; print(x.build_info()['USE_CUDA'])"
    if args.native:
        check = "import xgboost as x,os,pathlib; assert x.build_info()['BLOOD'] and pathlib.Path(x.core._LIB._name).samefile(os.environ['XGBLOOD_NATIVE']); print(x.build_info()['USE_CUDA'])"
    cuda = subprocess.check_output(
        [sys.executable, "-c", check], text=True, cwd=upstream.REPO
    )
    if args.cuda and (cuda.strip() == "True") != (args.phase == "train"):
        raise RuntimeError("Unexpected CUDA build for this phase")
    command = [
        sys.executable,
        test,
        f"--{args.phase}",
        "--model-path",
        str(args.model.resolve()),
    ]
    subprocess.run(command, cwd=upstream.REPO, check=True)
    source = hashlib.sha256()
    files = list(upstream.ROOT.glob("src/*.blood"))
    if args.native:
        files.extend(
            [
                *upstream.ROOT.glob("native/*.blood"),
                *upstream.ROOT.glob("native/*.inc"),
                upstream.ROOT / "native/abi.cpp",
            ]
        )
        if args.cuda and args.phase == "train":
            files.extend(upstream.ROOT.glob("cuda/*.inc"))
            files.extend(upstream.ROOT.glob("cuda/kernels/*.blood"))
            files.extend(
                upstream.ROOT / "cuda" / name
                for name in ("dispatch.blood", "compile.py", "Makefile")
            )
    else:
        files.extend(upstream.ROOT.glob("xgblood/*.py"))
    for path in sorted(files):
        if not path.is_file():
            continue
        source.update(str(path.relative_to(upstream.ROOT)).encode())
        source.update(path.read_bytes())
    result = {
        "commit": upstream.REV,
        "test": test,
        "phase": args.phase,
        "engine": "Blood native" if args.native else "Blood with Python ctypes adapter",
        "cuda_enabled": cuda.strip() == "True",
        "platform": sys.platform,
        "machine": platform.machine(),
        "python": platform.python_version(),
        "source_sha256": source.hexdigest(),
        "artifact_sha256": hashes(),
        "returncode": 0,
    }
    if args.native:
        result["library_sha256"] = hashlib.sha256(
            native_python.lib.read_bytes()
        ).hexdigest()
    prefix = "native-" if args.native else ""
    if args.cuda:
        prefix = "cuda-"
        if args.phase == "train":
            launches = [list(map(int, row.split())) for row in trace.read_text().splitlines()]
            assert {0, 1} <= {kind for _, _, kind in launches}
            result["cuda_launches_pid_device_kind"] = launches
    report = (
        upstream.ROOT / "evidence" / f"{prefix}cross-{args.phase}-{sys.platform}.json"
    )
    report.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
