"""Measure compilation and steady-state raw prediction on identical generated C++."""

import hashlib
import json
import os
import statistics
import subprocess
import time
from pathlib import Path

import numpy as np
import xgboost as xgb

import xgblood
from fixtures import datasets

out = Path("build/compilers")
out.mkdir(parents=True, exist_ok=True)
compilers = {"clang": os.getenv("CXX", "clang++"), "ftlc": os.getenv("FTLC", ".work/ftlc/ftlc-a64-macos")}
env = dict(os.environ, FTLC_CACHE="0", FTLC_NOCACHE="1", FTLC_CACHE_DIR=str(out.absolute() / "cache"))


def measure(exe, x, expected, iterations):
    run = subprocess.run([exe, str(iterations)], input=x.tobytes(), capture_output=True, check=True)
    y = np.frombuffer(run.stdout, dtype="f")
    np.testing.assert_array_equal(y, expected)
    return float(run.stderr) / iterations


def source(model, n, d):
    def f32(v):
        return f"{float(v):.9e}f"

    def visit(i):
        f, l, r, default, v, *_ = model.nodes[i]
        if l < 0:
            return f32(v)
        check = f"!(x[{f}] >= {f32(v)})" if default else f"x[{f}] < {f32(v)}"
        return f"({check} ? {visit(l)} : {visit(r)})"

    lines = "\n".join("s += " + visit(root) + ";" for root in model.roots)
    return f"""#include <cstdio>
#include <cstdlib>
#include <ctime>
static float data[{n}][{d}], result[{n}];
static void predict() {{
    for (int i=0; i<{n}; ++i) {{
        const float* x=data[i];
        float s={f32(model.base[0])};
        {lines}
        result[i]=s;
    }}
}}
static void (*volatile run)()=predict;
int main(int argc,char** argv) {{
    if (argc!=2 || std::fread(data,sizeof(data),1,stdin)!=1) return 1;
    int count=std::atoi(argv[1]);
    run();
    auto start=std::clock();
    for(int i=0;i<count;++i) run();
    auto stop=std::clock();
    std::fprintf(stderr,"%.9f", double(stop-start)*1000/CLOCKS_PER_SEC);
    return std::fwrite(result,sizeof(result),1,stdout)!=1;
}}
"""


def experiment():
    report = {"versions": {}, "xgboost": xgb.__version__, "cases": {}}
    for key, c in compilers.items():
        report["versions"][key] = subprocess.check_output([c, "--version"], text=True).splitlines()[0]
    for name, x, y, w, z, _, rounds, p in datasets():
        if name not in ("diabetes", "missing", "wide"):
            continue
        ref = xgb.train(dict(p, nthread=1, tree_method="hist"), xgb.DMatrix(x, label=y, nthread=1), rounds)
        expected = ref.inplace_predict(z, predict_type="margin")
        model = xgblood.Booster(**xgblood.io.from_doc(json.loads(ref.save_raw(raw_format="json"))))
        cpp = out / (name + ".cpp")
        cpp.write_text(source(model, *z.shape))
        count = max(10, 200000 // len(z))
        stats = {k: dict(build_ms=[], batch_cpu_ms=[]) for k in compilers}
        report["cases"][name] = dict(
            rows=len(z),
            trees=rounds,
            loops=count,
            source_sha256=hashlib.sha256(cpp.read_bytes()).hexdigest(),
            margins_sha256=hashlib.sha256(expected.tobytes()).hexdigest(),
            compilers=stats,
        )
        for i in range(7):
            for k in list(compilers)[:: 1 if i % 2 == 0 else -1]:
                exe = out / (name + "-" + k)
                if i < 3:
                    exe.unlink(missing_ok=True)
                    t = time.perf_counter()
                    subprocess.run(
                        [compilers[k], "-std=c++20", "-O3", str(cpp), "-o", str(exe)],
                        check=True,
                        env=env,
                        timeout=120,
                    )
                    stats[k]["build_ms"].append((time.perf_counter() - t) * 1000)
                    stats[k]["bytes"] = exe.stat().st_size
                stats[k]["batch_cpu_ms"].append(measure(exe, z, expected, count))
        for key in ("batch_cpu_ms", "build_ms"):
            ratio = statistics.median(stats["clang"][key]) / statistics.median(stats["ftlc"][key])
            report["cases"][name]["clang_over_ftlc_" + key] = ratio
            print(name, key, ratio, flush=True)
        Path("evidence/ftlc.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    experiment()
