import copy

import pytest

from flagos_compressor_runtime.release import (
    validate_accuracy,
    performance_profile,
    assess_profiles,
    validate_execution,
    validate_scope_report,
)


def scope_evidence(artifact, baseline):
    count = len(artifact["modules"])
    return dict(
        schema_version=1,
        verification="full_checkpoint_sha256_and_exact_tensor_replacement",
        verified=True,
        artifact_sha256=artifact["artifact_sha256"],
        baseline_artifact_sha256=baseline["artifact_sha256"],
        selected_weight_tensors=count,
        retained_tensors=1,
        baseline_tensor_count=count + 1,
        candidate_tensor_count=4 * count + 1,
        candidate_safetensors_file_bytes=artifact["safetensors_file_bytes"],
        baseline_safetensors_file_bytes=baseline["safetensors_file_bytes"],
        actual_file_reduction=1
        - artifact["safetensors_file_bytes"] / baseline["safetensors_file_bytes"],
        report_sha256={"baseline.json": "a" * 64, "artifact.json": "b" * 64},
    )


@pytest.mark.parametrize(
    "defect",
    [
        "missing",
        "header_only",
        "wrong_artifact",
        "wrong_baseline",
        "wrong_file_bytes",
        "missing_provenance",
        "missing_replacement",
        "extra_tensor",
        "wrong_reduction",
    ],
)
def test_release_scope_rejects_missing_or_mismatched_actual_evidence(defect):
    artifact = dict(
        artifact_sha256="candidate",
        safetensors_file_bytes=300,
        modules=[dict(name="proj")],
    )
    base = dict(artifact_sha256="baseline", safetensors_file_bytes=1000)
    scope = scope_evidence(artifact, base)
    assert validate_scope_report(scope, artifact, base)["verified"]
    if defect == "missing":
        scope = None
    elif defect == "header_only":
        scope.pop("verification")
    elif defect == "wrong_artifact":
        scope["artifact_sha256"] = "another"
    elif defect == "wrong_baseline":
        scope["baseline_artifact_sha256"] = "another"
    elif defect == "wrong_file_bytes":
        scope["baseline_safetensors_file_bytes"] = 2000
    elif defect == "missing_provenance":
        scope.pop("report_sha256")
    elif defect == "missing_replacement":
        scope["selected_weight_tensors"] = 0
    elif defect == "extra_tensor":
        scope["candidate_tensor_count"] += 1
    else:
        scope["actual_file_reduction"] = 0.8
    with pytest.raises(ValueError):
        validate_scope_report(scope, artifact, base)


def test_release_execution_rejects_plan_drift_even_when_reports_match():
    executor = dict(
        tensor_parallel_size=2,
        max_model_len=4096,
        mode="eager",
        kv_cache_memory_bytes=4294967296,
    )
    report = dict(
        run_config=dict(
            tensor_parallel_size=2,
            max_model_len=4096,
            execution_mode="eager",
            kv_cache_memory_bytes=4294967296,
        )
    )
    validate_execution(report, executor)
    for key, wrong in (
        ("tensor_parallel_size", 1),
        ("max_model_len", 128),
        ("execution_mode", "graph"),
        ("kv_cache_memory_bytes", 2147483648),
    ):
        changed = copy.deepcopy(report)
        changed["run_config"][key] = wrong
        with pytest.raises(ValueError, match=key):
            validate_execution(changed, executor)
    # DeepSeek's explicitly planned TP8 is distinct from the Qwen TP2 default.
    report["run_config"]["tensor_parallel_size"] = 8
    validate_execution(report, {**executor, "tensor_parallel_size": 8})


def accuracy_evidence():
    rows = [
        dict(id=f"subject/{i}", subject="subject", prompt=f"Question {i}", expected="A")
        for i in range(2)
    ]
    samples = [
        dict(
            **{k: v for k, v in row.items() if k != "expected"},
            choice_logprobs=dict(A=-1, B=-2, C=-3, D=-4),
            predicted_choice="A",
            correct=True,
        )
        for row in rows
    ]
    report = dict(
        samples=samples,
        dataset_sha256="data",
        scoring_method="choice_logprobs_v1",
        max_tokens=1,
        seed=42,
        temperature=0,
        serving_ok=True,
        scored_samples=2,
        accuracy=1.0,
    )
    policy = dict(questions=2, subject_count=1, prepared_dataset_sha256="data")
    return report, rows, policy


@pytest.mark.parametrize(
    "defect",
    [
        "partial",
        "duplicate",
        "changed_prompt",
        "changed_score",
        "changed_summary",
        "nan",
        "missing_choice",
    ],
)
def test_release_accuracy_rejects_incomplete_or_inconsistent_raw_evidence(defect):
    report, rows, policy = accuracy_evidence()
    if defect == "partial":
        report["samples"].pop()
    elif defect == "duplicate":
        report["samples"][1] = copy.deepcopy(report["samples"][0])
    elif defect == "changed_prompt":
        report["samples"][0]["prompt"] = "different"
    elif defect == "changed_score":
        report["samples"][0]["choice_logprobs"]["B"] = 0
    elif defect == "changed_summary":
        report["accuracy"] = 0.5
    elif defect == "nan":
        report["samples"][0]["choice_logprobs"]["A"] = float("nan")
    else:
        del report["samples"][0]["choice_logprobs"]["D"]
    with pytest.raises(ValueError):
        validate_accuracy(report, rows, "data", policy)


def test_release_accuracy_is_recomputed_from_raw_choice_scores():
    report, rows, policy = accuracy_evidence()
    rows[1]["expected"] = "D"
    report["samples"][1]["correct"] = False
    report["accuracy"] = 0.5
    assert validate_accuracy(report, rows, "data", policy) == dict(
        questions=2, correct=1, accuracy=0.5, subjects=1
    )


@pytest.mark.parametrize(
    "defect", ["truncated", "wrong_input", "duplicate", "unqualified"]
)
def test_release_performance_rejects_incomplete_or_mixed_loads(defect):
    policy = dict(
        requests_per_profile=2,
        input_tokens=[256, 2048],
        output_tokens=128,
        concurrency=[1, 4],
    )
    report = dict(
        samples=[
            dict(id=str(i), input_tokens=256, output_tokens=128) for i in range(2)
        ],
        performance_qualified=True,
        fixed_output_tokens=True,
        max_tokens=128,
        concurrency=1,
    )
    assert performance_profile(report, policy) == (256, 1)
    if defect == "truncated":
        report["samples"][0]["output_tokens"] = 12
    elif defect == "wrong_input":
        report["samples"][0]["input_tokens"] = 2048
    elif defect == "duplicate":
        report["samples"][1]["id"] = "0"
    else:
        report["performance_qualified"] = False
    with pytest.raises(ValueError):
        performance_profile(report, policy)


def test_release_aggregation_requires_all_profiles_and_preserves_failed_gates():
    from test_acceptance import comparison_evidence

    artifact, base, quant, audit = comparison_evidence()
    policy = dict(
        requests_per_profile=2,
        input_tokens=[256, 2048],
        output_tokens=128,
        concurrency=[1, 4],
    )
    pairs = []
    for length in policy["input_tokens"]:
        for concurrency in policy["concurrency"]:
            pair = copy.deepcopy((base, quant))
            for report in pair:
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
            pairs.append(pair)
    baseline_artifact = dict(artifact_sha256="baseline", safetensors_file_bytes=1000)

    def run(profiles):
        return assess_profiles(
            artifact,
            baseline_artifact,
            base,
            quant,
            audit,
            profiles,
            policy,
            same_scope=scope_evidence(artifact, baseline_artifact),
        )

    assert run(pairs)["release_pass"]
    with pytest.raises(ValueError, match="same-scope"):
        assess_profiles(artifact, baseline_artifact, base, quant, audit, pairs, policy)
    assert all(
        item["gates"]["artifact_accuracy"]["same_scope_verified"]
        for item in run(pairs)["profiles"].values()
    )
    with pytest.raises(ValueError, match="Missing required"):
        run(pairs[:-1])
    with pytest.raises(ValueError, match="Duplicate"):
        run(pairs + [pairs[0]])
    quant["accuracy"] = 0.01
    assert not run(pairs)["release_pass"]
