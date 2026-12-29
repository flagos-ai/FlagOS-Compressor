import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from test_acceptance import comparison_evidence
from test_release import accuracy_evidence, scope_evidence


PACKAGE = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "release_matrix_command", PACKAGE / "scripts/assess_release_matrix.py"
)
command = importlib.util.module_from_spec(spec)
spec.loader.exec_module(command)


@pytest.fixture(autouse=True)
def source_package(monkeypatch):
    monkeypatch.setenv(
        "PYTHONPATH",
        str(PACKAGE / "src") + os.pathsep + os.environ.get("PYTHONPATH", ""),
    )


def write(path, value):
    path.write_text(json.dumps(value) + "\n")
    return path


def fixture(tmp_path, *, model="Qwen3.6-fixture"):
    """Small synthetic evidence exercises the real per-case assessor subprocess."""
    artifact, base_perf, quant_perf, audit = comparison_evidence()
    for report in (base_perf, quant_perf):
        report["run_config"]["driver_version"] = "25.5.0"
    artifact["algorithm"] = "gptq"
    baseline_artifact = dict(artifact_sha256="baseline", safetensors_file_bytes=1000)
    accuracy, dataset, accuracy_policy = accuracy_evidence()
    dataset_path = tmp_path / "dataset.jsonl"
    dataset_path.write_text("".join(json.dumps(row) + "\n" for row in dataset))
    dataset_sha = hashlib.sha256(dataset_path.read_bytes()).hexdigest()
    accuracy.update(
        dataset_sha256=dataset_sha, choice_token_ids=[1, 2, 3, 4], concurrency=4
    )
    accuracy_policy.update(
        prepared_dataset_sha256=dataset_sha,
        qwen36_choice_token_ids=[1, 2, 3, 4],
        deepseek_choice_token_ids=[1, 2, 3, 4],
    )
    policy = dict(
        accuracy=accuracy_policy,
        performance=dict(
            requests_per_profile=2,
            input_tokens=[256, 2048],
            output_tokens=128,
            concurrency=[1, 4],
        ),
    )
    matrix = dict(
        platforms=["npu", "cuda"],
        executor=dict(
            tensor_parallel_size=2,
            max_model_len=4096,
            mode="eager",
            kv_cache_memory_bytes=500,
        ),
        cases=[dict(id="fixture", model=model, algorithm="gptq", bits=4)],
    )
    write(tmp_path / "matrix.json", matrix)
    write(tmp_path / "policy.json", policy)
    write(tmp_path / "artifact.json", artifact)
    write(tmp_path / "baseline-artifact.json", baseline_artifact)
    write(tmp_path / "scope.json", scope_evidence(artifact, baseline_artifact))
    for label, identity in [("baseline", "baseline"), ("candidate", "candidate")]:
        write(
            tmp_path / (label + "-accuracy.json"),
            dict(
                **accuracy,
                artifact_sha256=identity,
                run_config=base_perf["run_config"],
            ),
        )
    performance = []
    for length in [256, 2048]:
        for concurrency in [1, 4]:
            pair = {}
            for label, original in [("baseline", base_perf), ("candidate", quant_perf)]:
                report = copy.deepcopy(original)
                report.update(
                    performance_qualified=True,
                    fixed_output_tokens=True,
                    max_tokens=128,
                    concurrency=concurrency,
                    dataset_sha256=f"tokens-{length}",
                    samples=[
                        dict(id=str(i), input_tokens=length, output_tokens=128)
                        for i in range(2)
                    ],
                )
                name = f"{label}-in{length}-c{concurrency}.json"
                write(tmp_path / name, report)
                pair[label] = name
            performance.append(pair)
    manifests = []
    for platform in ["npu", "cuda"]:
        platform_audit = copy.deepcopy(audit)
        for row in platform_audit:
            if row["event"] in ("loaded", "executed"):
                row["kernel"] = (
                    "marlin_gemm"
                    if platform == "cuda"
                    else "npu_weight_quant_batchmatmul"
                )
        (tmp_path / (platform + "-audit")).mkdir()
        (tmp_path / (platform + "-audit/runtime-fixture.jsonl")).write_text(
            "".join(json.dumps(row) + "\n" for row in platform_audit)
        )
        write(
            tmp_path / (platform + "-environment.json"),
            dict(
                device_type=platform,
                fl_files_verified=336,
                fl_wheel_sha256="2d6f54d5fe08fb1c641f5615a478ab8ba7bf9e6d6b84dfe1cef594af340aa1b3",
            ),
        )
        manifests.append(
            write(
                tmp_path / (platform + "-manifest.json"),
                dict(
                    case="fixture",
                    platform=platform,
                    matrix="matrix.json",
                    policy="policy.json",
                    environment=platform + "-environment.json",
                    artifact="artifact.json",
                    baseline_artifact="baseline-artifact.json",
                    same_scope="scope.json",
                    dataset="dataset.jsonl",
                    baseline_accuracy="baseline-accuracy.json",
                    candidate_accuracy="candidate-accuracy.json",
                    audit_dir=platform + "-audit",
                    performance=performance,
                ),
            )
        )
    return manifests


def run(tmp_path, manifests, name="result"):
    return command.assess_matrix(
        tmp_path / "matrix.json", tmp_path / "policy.json", manifests, tmp_path / name
    )


def test_current_release_requires_all_20_hardware_cases():
    required = command.required_cases(
        json.loads((PACKAGE / "release-matrix.json").read_text())
    )
    assert len(set(required)) == len(required) == 20
    assert sum(platform == "npu" for _, platform in required) == 10
    assert sum(platform == "cuda" for _, platform in required) == 10
    assert ("deepseek-v4-flash-gptq-mixed", "npu") in required
    assert ("deepseek-v4-flash-gptq-mixed", "cuda") in required


@pytest.mark.parametrize("platforms", [None, [], ["npu", "npu"], ["other"], "cuda"])
def test_release_requires_a_nonempty_list_of_unique_supported_platforms(platforms):
    with pytest.raises(ValueError, match="platform"):
        command.required_cases(dict(cases=[dict(id="fixture")], platforms=platforms))


def test_required_cases_follow_the_declared_platforms():
    matrix = dict(cases=[dict(id="one"), dict(id="two")], platforms=["cuda"])
    assert command.required_cases(matrix) == [("one", "cuda"), ("two", "cuda")]


def test_case_assessor_rejects_a_platform_excluded_by_the_matrix(tmp_path):
    _, cuda = fixture(tmp_path)
    path = tmp_path / "matrix.json"
    write(path, {**json.loads(path.read_text()), "platforms": ["npu"]})
    result = subprocess.run(
        [
            sys.executable,
            PACKAGE / "scripts/assess_release_case.py",
            "--manifest",
            cuda,
            "--output",
            tmp_path / "report.json",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "outside the current release matrix" in result.stderr


@pytest.mark.parametrize("model", ["Qwen3.6-fixture", "DeepSeek-V4-Flash"])
def test_real_case_reassessment_requires_cuda_on_both_models(tmp_path, model):
    manifests = fixture(tmp_path, model=model)
    result = run(tmp_path, manifests[:1])
    assert result["counts"] == dict(passed=1, failed=0, error=0, missing=1)
    assert result["cases"][1]["platform"] == "cuda"
    assert result["cases"][1]["status"] == "missing"
    assert not result["release_pass"]
    result = run(tmp_path, manifests, "complete")
    assert result["release_pass"]
    assert result["counts"] == dict(passed=2, failed=0, error=0, missing=0)


def test_one_worker_cannot_pass_all_four_tp2_profiles(tmp_path):
    manifests = fixture(tmp_path)
    path = tmp_path / "npu-audit/runtime-fixture.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    path.write_text("".join(json.dumps(e) + "\n" for e in rows if e.get("pid") != 2))
    result = run(tmp_path, manifests)
    assert result["counts"] == dict(passed=1, failed=1, error=0, missing=0)
    assert not result["release_pass"]
    case = json.loads((tmp_path / "result" / result["cases"][0]["report"]).read_text())
    assert not case["release_pass"]
    assert len(case["profiles"]) == 4
    for profile in case["profiles"].values():
        assert profile["gates"]["deployment"]["status"] == "fail"
        assert not profile["gates"]["native_performance"]["native_execution_verified"]


@pytest.mark.parametrize(
    "defect", ["accuracy", "native", "missing_scope", "missing_raw"]
)
def test_raw_evidence_defects_cannot_pass_the_matrix(tmp_path, defect):
    manifests = fixture(tmp_path)
    if defect == "accuracy":
        p = tmp_path / "candidate-accuracy.json"
        report = json.loads(p.read_text())
        for sample in report["samples"]:
            sample.update(
                choice_logprobs=dict(A=-4, B=-1, C=-2, D=-3),
                predicted_choice="B",
                correct=False,
            )
        report["accuracy"] = 0.0
        write(p, report)
    elif defect == "native":
        for platform in ["npu", "cuda"]:
            path = tmp_path / (platform + "-audit/runtime-fixture.jsonl")
            events = [json.loads(line) for line in path.read_text().splitlines()]
            path.write_text(
                "".join(
                    json.dumps(row) + "\n"
                    for row in events
                    if row["event"] != "executed"
                )
            )
    elif defect == "missing_scope":
        (tmp_path / "scope.json").unlink()
    else:
        p = tmp_path / "candidate-accuracy.json"
        report = json.loads(p.read_text())
        report.pop("samples")
        write(p, report)
    result = run(tmp_path, manifests)
    assert not result["release_pass"]
    assert result["counts"]["passed"] == 0
    assert result["counts"]["missing"] == 0
    assert (
        result["counts"]["failed" if defect in ("accuracy", "native") else "error"] == 2
    )
    assert all((tmp_path / "result" / row["log"]).is_file() for row in result["cases"])


@pytest.mark.parametrize("defect", ["duplicate", "platform", "policy", "matrix"])
def test_conflicting_or_out_of_scope_manifests_are_rejected_before_execution(
    tmp_path, defect
):
    manifests = fixture(tmp_path)
    if defect == "duplicate":
        manifests.append(manifests[0])
    else:
        manifest = json.loads(manifests[0].read_text())
        if defect == "platform":
            manifest["platform"] = "other-hardware"
        else:
            write(tmp_path / "different.json", {"different": True})
            manifest[defect] = "different.json"
        write(manifests[0], manifest)
    with pytest.raises(ValueError):
        run(tmp_path, manifests)
    assert not (tmp_path / "result").exists()


def test_existing_output_is_never_overwritten(tmp_path):
    manifests = fixture(tmp_path)
    (tmp_path / "result").mkdir()
    with pytest.raises(FileExistsError):
        run(tmp_path, manifests)


@pytest.mark.parametrize(
    "defect",
    [
        "different_accuracy",
        "different_performance",
        "missing_accuracy",
        "missing_performance",
        "all_missing",
        "performance_pair_drift",
    ],
)
def test_case_reassessment_rejects_missing_or_mismatched_driver_evidence(
    tmp_path, defect
):
    manifests = fixture(tmp_path)
    manifest = json.loads(manifests[0].read_text())
    if defect == "all_missing":
        names = [manifest["baseline_accuracy"], manifest["candidate_accuracy"]]
        names += [name for pair in manifest["performance"] for name in pair.values()]
    elif defect == "performance_pair_drift":
        names = list(manifest["performance"][0].values())
    else:
        names = [
            (
                manifest["candidate_accuracy"]
                if defect.endswith("accuracy")
                else manifest["performance"][0]["candidate"]
            )
        ]
    for name in names:
        path = tmp_path / name
        report = json.loads(path.read_text())
        if "missing" in defect:
            report["run_config"].pop("driver_version")
        else:
            report["run_config"]["driver_version"] = "26.2.rc1"
        write(path, report)
    result = run(tmp_path, manifests[:1])
    assert result["counts"] == dict(passed=0, failed=0, error=1, missing=1)
    assert not result["release_pass"]
    log = (tmp_path / "result" / result["cases"][0]["log"]).read_text()
    assert "driver_version" in log


def test_relabelled_npu_execution_cannot_count_as_cuda_pass(tmp_path):
    manifests = fixture(tmp_path)
    manifest = json.loads(manifests[1].read_text())
    manifest["audit_dir"] = "npu-audit"
    write(manifests[1], manifest)
    result = run(tmp_path, manifests)
    assert result["counts"] == dict(passed=1, failed=0, error=1, missing=0)
    assert not result["release_pass"]
    assert "Native kernel does not match cuda" in result["cases"][1]["error"]


@pytest.mark.parametrize(
    "defect", [None, "missing_baseline_worker", "performance_library"]
)
def test_case_command_binds_host_profiles_and_both_runtime_audits(tmp_path, defect):
    from test_execution_profile import host_events, profile

    manifests = fixture(tmp_path)
    manifest = json.loads(manifests[0].read_text())
    report_names = [manifest["baseline_accuracy"], manifest["candidate_accuracy"]]
    report_names += [name for pair in manifest["performance"] for name in pair.values()]
    for name in report_names:
        path = tmp_path / name
        report = json.loads(path.read_text())
        report["execution_profile"] = profile()
        write(path, report)
    path = tmp_path / "npu-audit/runtime-fixture.jsonl"
    events = [json.loads(line) for line in path.read_text().splitlines()]
    events += host_events([1, 2])
    path.write_text("".join(json.dumps(e) + "\n" for e in events))
    directory = tmp_path / "baseline-audit"
    directory.mkdir()
    baseline_events = host_events(
        [11] if defect == "missing_baseline_worker" else [11, 12]
    )
    (directory / "runtime-fixture.jsonl").write_text(
        "".join(json.dumps(e) + "\n" for e in baseline_events)
    )
    manifest["baseline_audit_dir"] = directory.name
    write(manifests[0], manifest)
    if defect == "performance_library":
        path = tmp_path / manifest["performance"][0]["candidate"]
        report = json.loads(path.read_text())
        report["execution_profile"]["runtime_overrides"][
            "npu_gdn_host_library_sha256"
        ] = ("f" * 64)
        write(path, report)
    result = run(tmp_path, manifests[:1])
    assert result["counts"] == dict(
        passed=int(defect is None), error=int(defect is not None), failed=0, missing=1
    )
