"""Run independent reference-vs-Blood fits on temporary Boat machines."""

import argparse
import base64
import gzip
import hashlib
import io
import json
import subprocess
import tarfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

FILES = ["Makefile", "XGBOOST-LICENSE", "e2e_random.py", "fixtures.py", "benchmark.py", "reference.py"]
SETUP = """#!/bin/bash
set -eo pipefail
mkdir -p /home/user/port/evidence
cd /home/user/port
base64 -d /tmp/port64 | tar xzf -
uv venv --python 3.12
uv pip install xgboost-cpu==3.5.0 numpy==2.5.5 scikit-learn==1.10.0 scipy==1.18.1 &
p=$!
sh /tmp/blood-install.sh --version 0.0.22
make
wait $p
touch /tmp/ready
"""


def aggregate(reports, count):
    reports = sorted(reports, key=lambda d: d["seeds"][0])
    next_seed = 98761
    for report in reports:
        lo, hi = report["seeds"]
        assert lo == next_seed and hi >= lo and report["xgboost"] == "3.5.0"
        assert report["passed"] + len(report["failures"]) == hi - lo + 1
        assert all(lo <= int(seed) <= hi for seed in report["failures"])
        next_seed = hi + 1
    assert next_seed == 98761 + count
    hashes = hashlib.sha256()
    for f in sorted([*Path("src").glob("*.blood"), *Path("xgblood").glob("*.py")]):
        if f.is_file():
            hashes.update(str(f).encode())
            hashes.update(f.read_bytes())
    summary = dict(
        source_sha256=hashes.hexdigest(),
        xgboost="3.5.0",
        seeds=[98761, next_seed - 1],
        **{k: sum(d[k] for d in reports) for k in ["passed", "nodes", "splits"]},
        failures={k: v for d in reports for k, v in d["failures"].items()},
        max_errors={
            k: max((d["max_errors"][k] for d in reports if d["passed"]), default=None)
            for k in reports[0]["max_errors"]
        },
    )
    path = Path("evidence/random-linux.json")
    path.write_text(json.dumps(dict(**summary, shards=reports), indent=2) + "\n")
    print(path, summary["passed"], "passed,", len(summary["failures"]), "failed")
    return len(summary["failures"])


def stage(folder):
    installer = folder / "blood"
    subprocess.run(
        [
            "git",
            "clone",
            "-q",
            "--filter=blob:none",
            "--sparse",
            "--depth=1",
            "--branch",
            "v0.0.22",
            "https://github.com/anomalyco/blood.git",
            str(installer),
        ],
        check=True,
    )
    subprocess.run(["git", "sparse-checkout", "set", "tools/install"], cwd=installer, check=True)
    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode="w:gz") as bundle:
        for file in [*map(Path, FILES), *Path("src").glob("*.blood"), *Path("xgblood").glob("*.py")]:
            if file.is_file() and not file.is_symlink():
                bundle.add(file, recursive=False)
    (folder / "port64").write_bytes(base64.b64encode(archive.getvalue()))
    (folder / "setup").write_text(SETUP)
    return [
        "--file",
        f"/tmp/port64={folder}/port64",
        "--file",
        f"/tmp/blood-install.sh={installer}/tools/install/install.sh",
        "--setup-file",
        str(folder / "setup"),
    ]


def run(job):
    machine, start, count = job
    cmd = f"""set -e
    for n in {{1..90}}; do test -e /tmp/ready && break; sleep 2; done
    test -e /tmp/ready
    cd /home/user/port
    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
    .venv/bin/python e2e_random.py --start {start} --count {count} --workers 4 >/tmp/random || test -f evidence/random.json
    gzip -c evidence/random.json | base64 -w0"""
    output = subprocess.check_output(
        ["boat", "exec", "--json", "--timeout", "580", machine, "--", "bash", "-lc", cmd]
    )
    data = json.loads(output)
    if not data["success"] or data["stdoutTruncated"]:
        raise RuntimeError(f"Incomplete results for offset {start}")
    return json.loads(gzip.decompress(base64.b64decode(data["stdout"])))


def stop(machine):
    subprocess.run(["boat", "stop", machine], stdout=subprocess.DEVNULL, check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--machines", type=int, default=12)
    parser.add_argument("--count", type=int, default=100000)
    args = parser.parse_args()
    if args.machines < 1 or args.count < args.machines:
        parser.error("Need at least one machine and one case per machine")
    ids = []
    with TemporaryDirectory() as directory, ThreadPoolExecutor(args.machines) as pool:
        try:
            command = [
                "boat",
                "new",
                "--count",
                str(args.machines),
                "--ttl",
                "960",
                "--no-env",
                "--no-snapshots",
                "--inbound",
                "boat-only",
                "--label",
                "task=xgblood-e2e",
                "--json",
                *stage(Path(directory)),
            ]
            proc = subprocess.run(command, capture_output=True, text=True)
            for line in proc.stdout.splitlines():
                event = json.loads(line)
                if event.get("event") == "created":
                    ids.append(event["id"])
            if proc.returncode:
                raise RuntimeError(proc.stderr.strip() or proc.stdout[-500:])
            if len(ids) != args.machines:
                raise RuntimeError("Incomplete Boat allocation")
            offsets = [args.count * i // args.machines for i in range(args.machines + 1)]
            jobs = [(machine, offsets[i], offsets[i + 1] - offsets[i]) for i, machine in enumerate(ids)]
            return bool(aggregate(pool.map(run, jobs), args.count))
        finally:
            list(pool.map(stop, ids))


if __name__ == "__main__":
    raise SystemExit(main())
