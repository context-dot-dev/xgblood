"""Reconcile Linux reports for one build with the pinned upstream test inventory."""

import hashlib
import json
import re
import subprocess

import cuda_verify
import native_benchmark
import upstream

ROOT = upstream.ROOT
REPO = upstream.REPO
OUT = ROOT / "evidence"


def load(name):
    return json.loads((OUT / (name + ".json")).read_text())


def main():
    upstream.prepare()
    sources = sorted(
        [
            *ROOT.glob("src/*.blood"),
            *ROOT.glob("native/*.blood"),
            *ROOT.glob("native/*.inc"),
            ROOT / "native/abi.cpp",
        ]
    )
    digest = hashlib.sha256()
    for file in sources:
        if file.is_file():
            digest.update(str(file.relative_to(ROOT)).encode())
            digest.update(file.read_bytes())
    source = digest.hexdigest()
    direct = hashlib.sha256()
    for file in sorted([*ROOT.glob("src/*.blood"), *ROOT.glob("xgblood/*.py")]):
        if not file.is_file():
            continue
        direct.update(str(file.relative_to(ROOT)).encode())
        direct.update(file.read_bytes())
    assert direct.hexdigest() == load("random-linux")["source_sha256"]
    adapter_binary = load("upstream-extras-linux")["library_sha256"]
    binary = load("native-linux")["libraries"]["blood"]
    python = {}
    observed = set()
    for suite in ["full", "dask", "spark"]:
        report = load(f"native-python-{suite}-linux")
        assert report["source_sha256"] == source
        assert report["commit"] == upstream.REV and report["library_sha256"] == binary
        assert report["returncode"] == 0
        cases = report["cases"]
        assert {key: len(items) for key, items in cases.items()} == report["counts"]
        assert not cases["failed"] and not cases["error"]
        assert not cases["xfailed"]
        adapter = load(
            {
                "full": "upstream-extras-linux",
                "dask": "dask-extras-linux",
                "spark": "spark-extras-linux",
            }[suite]
        )
        assert adapter["returncode"] == 0 and adapter["commit"] == upstream.REV
        assert adapter["source_sha256"] == direct.hexdigest()
        assert adapter["library_sha256"] == adapter_binary
        assert adapter["results"] == {
            item: status for status, items in cases.items() for item in items
        }
        if suite == "full":
            assert not cases["skipped"]
        executed = cases["passed"] + cases["xpassed"]
        assert len(set(executed)) == len(executed)
        observed.update("tests/" + item.split("::")[0] for item in executed)
        python[suite] = report["counts"]
    tuned = load("native-lanes16-linux")
    tuned_tests = load("native-lanes16-python-linux")
    assert tuned["upstream_commit"] == tuned_tests["commit"] == upstream.REV
    assert tuned["engines"]["blood"]["library_sha256"] == tuned_tests["library_sha256"]
    assert tuned_tests["returncode"] == 0 and tuned_tests["extras"]
    expected = load("native-python-full-linux")["cases"]
    assert {k: sorted(v) for k, v in tuned_tests["cases"].items()} == {
        k: sorted(v) for k, v in expected.items()
    }
    supplemental = load("native-worker-loss-linux")
    assert (
        supplemental["library_sha256"] == binary
        and supplemental["commit"] == upstream.REV
    )
    assert supplemental["returncode"] == 0
    assert sorted(supplemental["cases"]["passed"]) == sorted(
        load("native-python-dask-linux")["cases"]["skipped"]
    )
    r, jvm = load("r-linux"), load("jvm-linux")
    for report in (r, jvm):
        assert report["library_sha256"] == binary and report["commit"] == upstream.REV
    assert r["source_sha256"] == source
    assert not r["counts"]["failed"] and not jvm["returncode"]
    for group, tests in jvm["cases"].items():
        assert len(tests) == jvm["counts"][group]
        assert all(status == "passed" for status in tests.values())
    comparison = load("native-comparison")
    holdout_inputs = {}
    for platform, lib, replicas in [
        ("Linux", binary, 3),
        ("macOS", load("native")["libraries"]["blood"], 1),
    ]:
        for threads in (1, 4):
            record = comparison[f"{platform}{threads}"]
            paths = [OUT / name for name in record["reports"]]
            assert len(set(paths)) == len(paths) == replicas
            assert native_benchmark.summarize(paths) == record
            for path in paths:
                benchmark = json.loads(path.read_text())
                assert benchmark["engines"]["blood"]["library_sha256"] == lib
                assert benchmark["threads"] == threads
            stem = paths[0].stem + "-holdout-comparison"
            trial = load(stem)
            assert trial["engines"] == benchmark["engines"]
            assert trial["threads"] == threads and trial["repeats"] == 12
            assert trial["cases"].keys() == native_benchmark.HOLDOUT.keys()
            native_benchmark.summarize([OUT / (stem + ".json")])
            for name, case in trial["cases"].items():
                assert (
                    holdout_inputs.setdefault(name, case["input_sha256"])
                    == case["input_sha256"]
                )
                assert (
                    case["max_errors"]["fit_leaf"]
                    == case["max_errors"]["fixed_leaf"]
                    == 0
                )
    quantile = load("native-quantile-comparison")
    assert quantile["upstream_commit"] == upstream.REV
    mac = load("native-benchmark")["engines"]
    for kind, details in quantile["engines"].items():
        assert details["library_sha256"] == mac[kind]["library_sha256"]
    for key in ("input_sha256", "cuts_sha256"):
        assert len({x[key] for x in quantile["engines"].values()}) == 1
    assert load("cpp-projected-linux")["library_sha256"] == binary
    workers = load("cpp-workers-linux")
    assert workers["library_sha256"] == binary and workers["revision"] == upstream.REV
    assert workers["received"] == {str(i): list(range(3)) for i in range(3)}
    for name, expected in workers["source_sha256"].items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == expected, name
    public = load("native-public-linux")["blood"]
    oracle = load("native-public-linux")["upstream"]
    for key in ("revision", "source_sha256", "passed", "excluded"):
        assert oracle[key] == public[key]
    assert oracle["library_sha256"] != binary
    assert public["revision"] == upstream.REV and public["library_sha256"] == binary
    cpu_files = len(observed)
    baseline = load("cpp-reference-linux")
    private = load("cpp-private-linux")
    exhaustive = load("cpp-exhaustive-linux")
    observed_cpp = load("cpp-observed-linux")
    for report in (baseline, private, exhaustive, observed_cpp):
        assert report["revision"] == upstream.REV
        assert report["passed"] == len(report["cases"])
    assert baseline["cases"] == private["cases"] == observed_cpp["cases"]
    assert baseline["disabled"] == private["disabled"] == sorted(exhaustive["cases"])
    assert private["library_sha256"] == exhaustive["library_sha256"] == binary
    assert not private["missing"]
    assert observed_cpp["engine_sha256"] == private["engine_sha256"]
    assert observed_cpp["adapter_sha256"] == private["adapter_sha256"]
    for name, expected in private["adapter_sha256"].items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == expected, name
    trace = observed_cpp["blood_entry_points"]
    assert trace.keys() == baseline["cases"].keys()
    hits = sum(bool(item) for item in trace.values())
    assert hits == observed_cpp["tests_entering_blood"]
    docs = load("docs-linux")
    assert docs["commit"] == upstream.REV and docs["library_sha256"] == binary
    assert (
        docs["source_sha256"] == source
        and docs["passed"]
        and not any(docs["failures"].values())
    )
    cuda_verify.full_suite(reports_only=True)
    gpu_cases = set()
    gpu_libraries = set()
    for name in (
        "cudf",
        "estimators",
        "large",
        "matrix",
        "models",
        "multi",
        "prediction",
        "ranking",
        "updaters",
    ):
        report = load("cuda-" + name)
        assert report["revision"] == upstream.REV and report["returncode"] == 0
        assert not (report["cases"]["failed"] or report["cases"]["error"])
        gpu_libraries.add(report["library"])
        assert not set(report["cases"]["passed"]) & gpu_cases, name
        gpu_cases.update(report["cases"]["passed"])
    assert len(gpu_libraries) == 1
    sycl = load("sycl-linux")
    assert {k: len(v) for k, v in sycl["cases"].items()} == sycl["counts"]
    assert not any(items for key, items in sycl["cases"].items() if key != "passed")
    assert sycl["commit"] == upstream.REV and sycl["returncode"] == 0
    observed.update("tests/" + item.split("::")[0] for item in gpu_cases)
    observed.update("tests/" + item.split("::")[0] for item in sycl["cases"]["passed"])
    assert (
        sycl["library_sha256"]
        == load("sycl-benchmark-linux")["engines"]["blood"]["library_sha256"]
    )
    train, infer = load("cuda-cross-train-linux"), load("cuda-cross-inference-darwin")
    for stage in (train, infer):
        assert stage["commit"] == upstream.REV and stage["returncode"] == 0
    assert train["cuda_enabled"] and not infer["cuda_enabled"]
    assert train["test"] == infer["test"]
    assert train["artifact_sha256"] == infer["artifact_sha256"]
    assert {name.split(".")[-1] for name in train["artifact_sha256"]} == {"pkl", "ubj"}
    assert infer["source_sha256"] == source and train["cuda_launches_pid_device_kind"]
    observed.add(train["test"])
    assert (
        gpu_libraries
        == {train["library_sha256"]}
        == {load("cuda-benchmark")["blood"]["library"]}
    )
    observed.update(
        "tests/" + item.split("::")[0] for item in supplemental["cases"]["passed"]
    )
    device_suites = {}
    dask_bench = load("cuda-dask-benchmark")
    assert dask_bench["revision"] == upstream.REV
    assert {
        trial["library_sha256"]
        for trial in dask_bench["trials"]
        if trial["backend"] == "blood"
    } == {train["library_sha256"]}
    for engine in ["cuda-spark", "cuda-dask"]:
        report = load(engine)
        assert report["revision"] == upstream.REV and report["returncode"] == 0
        assert report["library"] == train["library_sha256"]
        cases = report["cases"]
        assert not cases["failed"] and not cases["error"]
        assert {k: len(v) for k, v in cases.items()} == report["counts"]
        assert not any(v for k, v in cases.items() if k != "passed")
        if engine == "cuda-spark":
            assert set(cases["passed"]) == set(
                load("native-python-spark-linux")["cases"]["skipped"]
            )
        observed.update("tests/" + item.split("::")[0] for item in cases["passed"])
        device_suites[engine] = {
            "counts": report["counts"],
            "library": report["library"],
        }
    device_jvm = load("jvm-gpu-linux")
    assert device_jvm["commit"] == upstream.REV and device_jvm["returncode"] == 0
    for group, tests in device_jvm["cases"].items():
        assert all(status == "passed" for status in tests.values())
        assert device_jvm["counts"][group] == len(tests)
        if group in jvm["cases"]:
            assert tests == jvm["cases"][group]
    assert device_jvm["cuda_launches"] and device_jvm["library_sha256"] != binary
    device_suites["jvm"] = {
        "counts": device_jvm["counts"],
        "library": device_jvm["library_sha256"],
    }
    sycl_ref, sycl_port = load("sycl-cpp-reference"), load("sycl-cpp")
    assert sycl_ref["revision"] == sycl_port["revision"] == upstream.REV
    assert not sycl_port["device_support"]
    assert sycl_port["library_sha256"] == binary
    assert sycl_ref["disabled"] == sycl_port["disabled"] == private["disabled"]
    assert sycl_ref["cases"] == sycl_port["cases"]
    assert (
        sycl_port["passed"]
        == len(sycl_port["cases"])
        == sycl_ref["passed"] + len(sycl_ref["failed"])
    )
    assert private["cases"].items() <= sycl_port["cases"].items()
    for name, expected in sycl_port["adapter_sha256"].items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == expected, name
    device_suites["cpp_sycl"] = {
        "passed": sycl_port["passed"],
        "additional": sycl_port["passed"] - private["passed"],
        "failed_on_reference": sorted(sycl_ref["failed"]),
        "device_support": sycl_port["device_support"],
    }
    covered = set(sycl_port["cases"]) | set(exhaustive["cases"])
    cpp_files = set(sycl_port["cases"].values())
    declared = set(covered)
    for variant, key in [("cuda-cpp", "cpp"), ("cuda-cpp-nccl", "cpp_nccl")]:
        reference = load(variant + "-reference")
        candidate = load(variant)
        assert not candidate["upstream_internal_kernels"]
        for path, checksum in candidate["adapter_sha256"].items():
            assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == checksum, (
                path
            )
        if key == "cpp_nccl":
            assert load("cuda-cpp")["cases"].items() <= candidate["cases"].items()
        assert candidate["revision"] == reference["revision"] == upstream.REV
        for field in ("cases", "skipped", "disabled"):
            assert reference[field] == candidate[field]
        assert not candidate["failed"] and not reference["failed"]
        device_suites[key] = {
            field: candidate[field]
            for field in ("passed", "skipped", "disabled", "library_sha256")
        }
        assert candidate["passed"] + len(candidate["skipped"]) + len(
            candidate["disabled"]
        ) == len(candidate["cases"])
        declared.update(candidate["cases"])
        cpp_files.update(candidate["cases"].values())
        covered.update(
            set(candidate["cases"])
            - set(candidate["skipped"])
            - set(candidate["disabled"])
        )
        oom = load(variant + "-oom")
        assert oom["revision"] == upstream.REV
        for backend, report in [("blood", candidate), ("upstream", reference)]:
            assert oom[backend]["executable_sha256"] == report["executable_sha256"]
            assert oom[backend]["passed"] == ["Allocator.DISABLED_OOM"]
        covered.update(oom["blood"]["passed"])
    files = subprocess.check_output(
        ["git", "ls-files", "tests", "jvm-packages/xgboost4j-spark-gpu/src/test"],
        cwd=REPO,
        text=True,
    ).splitlines()
    assert observed.issubset(files)
    cpp = {}
    missing = []
    jvm_sources = []
    for path in files:
        if path.startswith("tests/cpp/") and path.endswith((".cc", ".cu")):
            text = (REPO / path).read_text()
            count = len(
                re.findall(
                    r"^\s*(?:TEST|TEST_F|TEST_P|TYPED_TEST|TYPED_TEST_P)\(",
                    text,
                    re.MULTILINE,
                )
            )
            if count:
                cpp[path] = count
        if path.startswith("jvm-packages/") and path.endswith((".java", ".scala")):
            jvm_sources.append(path)
        if re.search(r"/test_\w+\.py$", path) and path not in observed:
            missing.append(path)
    assert cpp["tests/cpp/c_api/test_c_api.cc"] == len(public["excluded"]) + len(
        public["passed"]
    )
    unrepresented = sorted(set(cpp) - {"tests/cpp/" + name for name in cpp_files})
    deferred = {
        "EllpackHostCacheTest.Accessor",
        "EllpackPageRawFormat/TestEllpackPageRawFormat.DiskIOHmm/0",
        "EllpackPageRawFormat/TestEllpackPageRawFormat.DiskIOHmm/1",
    }
    unexpected = declared - covered - deferred
    if missing or unrepresented or unexpected:
        raise RuntimeError(
            f"Missing upstream coverage: {missing}, {unrepresented}, {sorted(unexpected)}"
        )
    result = {
        "commit": upstream.REV,
        "source_sha256": source,
        "library_sha256": binary,
        "adapter_library_sha256": adapter_binary,
        "python": python,
        "python_fixed_width": {
            "library_sha256": tuned_tests["library_sha256"],
            "counts": tuned_tests["counts"],
        },
        "supplemental_worker_loss": supplemental["cases"]["passed"],
        "doctests": docs["passed"],
        "r": r["counts"],
        "jvm": jvm["counts"],
        "standalone_c_api_cases": public["passed"],
        "cpp": {
            "enabled": private["passed"],
            "disabled_passing_separately": sorted(exhaustive["cases"]),
            "missing": private["missing"],
            "observed_entering_blood": hits,
            "without_observed_entry": len(trace) - hits,
            "distinct_blood_functions": len(set().union(*trace.values())),
            "host_support": private["host_support"],
            "scope": "Enabled CPU cases compared by name and source. Instrumentation counts only "
            "parent-process calls, including setup. The isolated C API cases overlap.",
        },
        "python_gpu": {"passed": len(gpu_cases), "library": next(iter(gpu_libraries))},
        "python_sycl": {"counts": sycl["counts"], "library": sycl["library_sha256"]},
        "device_suites": device_suites,
        "jvm_gpu_source_inventory": jvm_sources,
        "outside_these_python_reports": missing,
        "cross_platform": {
            "train": train["library_sha256"],
            "inference": infer["library_sha256"],
            "artifacts": train["artifact_sha256"],
        },
        "cpp_combined": {
            "collected_names": len(declared),
            "passed_on_at_least_one_build": len(covered),
            "never_passed": sorted(declared - covered),
            "macro_files_without_a_collected_case": unrepresented,
        },
        "cpp_scope": "Macro counts include conditional and parameterized declarations.",
        "cpp_test_macro_counts": cpp,
    }
    path = OUT / "native-coverage-linux.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(
        path,
        cpu_files,
        "CPU Python files represented,",
        len(missing),
        "Python files outside these reports",
    )


if __name__ == "__main__":
    main()
