"""Validate complete release evidence before aggregating per-workload gates."""

import math
import re

from .audit import NATIVE_KERNELS
from .cli import assess


def required_cases(matrix):
    """Enumerate every case on each platform declared by the frozen matrix."""
    cases = matrix["cases"]
    if not cases or len({case["id"] for case in cases}) != len(cases):
        raise ValueError("Release matrix must have unique, nonempty cases")
    platforms = matrix.get("platforms")
    if (
        not isinstance(platforms, list)
        or not platforms
        or any(not isinstance(p, str) or p not in NATIVE_KERNELS for p in platforms)
        or len(set(platforms)) != len(platforms)
    ):
        raise ValueError("Release matrix requires unique, supported platforms")
    return [(case["id"], platform) for case in cases for platform in platforms]


def validate_scope_report(report, artifact, baseline_artifact):
    """Require the byte-bound result from compare_checkpoint_scope.py.

    Header-only checks and unbound summaries cannot satisfy this gate. The
    report identities bind the full checkpoint files; the source-report hashes
    retain provenance even when identical weights are deployed on another host.
    """
    if not isinstance(report, dict) or report.get("verified") is not True:
        raise ValueError("Release requires a verified actual same-scope report")
    if (
        report.get("schema_version") != 1
        or report.get("verification")
        != "full_checkpoint_sha256_and_exact_tensor_replacement"
    ):
        raise ValueError(
            "Same-scope release evidence must verify full checkpoint SHA256s"
        )
    bindings = report.get("report_sha256", {})
    if (
        not isinstance(bindings, dict)
        or len(bindings) != 2
        or any(
            not isinstance(path, str)
            or not path
            or not isinstance(digest, str)
            or re.fullmatch(r"[0-9a-f]{64}", digest) is None
            for path, digest in bindings.items()
        )
    ):
        raise ValueError("Same-scope report requires both source-report SHA256s")
    for field, expected in (
        ("artifact_sha256", artifact["artifact_sha256"]),
        ("baseline_artifact_sha256", baseline_artifact["artifact_sha256"]),
        ("candidate_safetensors_file_bytes", artifact["safetensors_file_bytes"]),
        (
            "baseline_safetensors_file_bytes",
            baseline_artifact["safetensors_file_bytes"],
        ),
    ):
        if report.get(field) != expected:
            raise ValueError(
                "Same-scope report differs from release evidence: " + field
            )
    for field in (
        "candidate_safetensors_file_bytes",
        "baseline_safetensors_file_bytes",
    ):
        if type(report[field]) is not int or report[field] <= 0:
            raise ValueError("Same-scope actual file sizes must be positive integers")
    fields = (
        "baseline_tensor_count",
        "candidate_tensor_count",
        "selected_weight_tensors",
        "retained_tensors",
    )
    if any(type(report.get(key)) is not int or report[key] < 0 for key in fields):
        raise ValueError("Same-scope report requires actual tensor counts")
    selected = len(artifact["modules"])
    if (
        not selected
        or len({m["name"] for m in artifact["modules"]}) != selected
        or report["selected_weight_tensors"] != selected
        or report["baseline_tensor_count"] != selected + report["retained_tensors"]
        or report["candidate_tensor_count"] != 4 * selected + report["retained_tensors"]
    ):
        raise ValueError(
            "Same-scope packed replacement counts disagree with the artifact"
        )
    reduction = report.get("actual_file_reduction")
    expected_reduction = (
        1
        - artifact["safetensors_file_bytes"]
        / baseline_artifact["safetensors_file_bytes"]
    )
    if (
        type(reduction) not in (int, float)
        or not math.isfinite(reduction)
        or not math.isclose(reduction, expected_reduction, rel_tol=0, abs_tol=1e-12)
    ):
        raise ValueError("Same-scope reduction disagrees with actual file bytes")
    return {
        key: report[key]
        for key in (
            "schema_version",
            "verification",
            "verified",
            "artifact_sha256",
            "baseline_artifact_sha256",
            *fields,
            "candidate_safetensors_file_bytes",
            "baseline_safetensors_file_bytes",
            "actual_file_reduction",
            "report_sha256",
        )
    }


def validate_execution(report, executor):
    """Reject matching reports that both drifted from the frozen execution plan."""
    actual = report.get("run_config", {})
    for key, expected in (
        ("tensor_parallel_size", executor["tensor_parallel_size"]),
        ("max_model_len", executor["max_model_len"]),
        ("execution_mode", executor["mode"]),
        ("kv_cache_memory_bytes", executor["kv_cache_memory_bytes"]),
    ):
        if actual.get(key) != expected:
            raise ValueError(f"Release execution differs from the case plan: {key}")


def validate_accuracy(report, dataset, dataset_sha256, policy):
    """Re-score the complete frozen question set from stored choice logits."""
    expected = {row["id"]: row for row in dataset}
    samples = report.get("samples", [])
    if (
        len(expected) != policy["questions"]
        or len(dataset) != len(expected)
        or len({r["subject"] for r in dataset}) != policy["subject_count"]
        or len(samples) != len(expected)
        or {s["id"] for s in samples} != set(expected)
    ):
        raise ValueError("Release accuracy requires the complete unique question set")
    if (
        report.get("dataset_sha256") != dataset_sha256
        or dataset_sha256 != policy["prepared_dataset_sha256"]
        or report.get("scoring_method") != "choice_logprobs_v1"
        or report.get("max_tokens") != 1
        or report.get("seed") != 42
        or report.get("temperature") != 0
        or report.get("serving_ok") is not True
    ):
        raise ValueError(
            "Release accuracy differs from the frozen scoring configuration"
        )
    correct = 0
    for sample in samples:
        row = expected[sample["id"]]
        scores = sample.get("choice_logprobs", {})
        if set(scores) != set("ABCD") or any(
            type(v) not in (int, float) or not math.isfinite(v) for v in scores.values()
        ):
            raise ValueError(
                "Each accuracy sample requires four finite choice logprobs"
            )
        prediction = max("ABCD", key=scores.__getitem__)
        result = prediction == row["expected"]
        if (
            sample.get("prompt") != row["prompt"]
            or sample.get("subject") != row["subject"]
            or sample.get("predicted_choice") != prediction
            or sample.get("correct") is not result
        ):
            raise ValueError(
                "Stored accuracy result disagrees with the frozen question/logits"
            )
        correct += result
    if report.get("scored_samples") != len(expected) or not math.isclose(
        report.get("accuracy", -1), correct / len(expected), rel_tol=0, abs_tol=1e-12
    ):
        raise ValueError("Accuracy summary disagrees with re-scored complete samples")
    return {
        "questions": len(expected),
        "correct": correct,
        "accuracy": correct / len(expected),
        "subjects": policy["subject_count"],
    }


def performance_profile(report, policy):
    samples = report.get("samples", [])
    if (
        report.get("performance_qualified") is not True
        or report.get("fixed_output_tokens") is not True
        or len(samples) != policy["requests_per_profile"]
        or len({s.get("id") for s in samples}) != len(samples)
        or any(s.get("id") is None for s in samples)
    ):
        raise ValueError(
            "Release performance needs the complete isolated fixed-token workload"
        )
    inputs = {s.get("input_tokens") for s in samples}
    if len(inputs) != 1 or inputs.pop() not in policy["input_tokens"]:
        raise ValueError("Unexpected performance input token lengths")
    if report.get("max_tokens") != policy["output_tokens"] or any(
        s.get("output_tokens") != policy["output_tokens"] for s in samples
    ):
        raise ValueError("Truncated or unexpected performance output token lengths")
    concurrency = report.get("concurrency")
    if concurrency not in policy["concurrency"]:
        raise ValueError("Unexpected performance concurrency")
    return samples[0]["input_tokens"], concurrency


def assess_profiles(
    artifact,
    baseline_artifact,
    baseline,
    candidate,
    audit,
    pairs,
    policy,
    mixed_review=None,
    same_scope=None,
    baseline_audit=None,
):
    scope = validate_scope_report(same_scope, artifact, baseline_artifact)
    required = {(n, c) for n in policy["input_tokens"] for c in policy["concurrency"]}
    results = {}
    for base, quant in pairs:
        key = performance_profile(base, policy)
        if performance_profile(quant, policy) != key or key in results:
            raise ValueError("Duplicate or mismatched performance profile")
        results[key] = assess(
            artifact,
            baseline,
            candidate,
            audit,
            baseline_artifact=baseline_artifact,
            performance_mode="comparison",
            baseline_performance=base,
            candidate_performance=quant,
            mixed_review=mixed_review,
            baseline_audit=baseline_audit,
        )
        gate = results[key]["gates"]["artifact_accuracy"]
        gate.pop("baseline_scope_requires_confirmation", None)
        gate["same_scope_verified"] = True
    if set(results) != required:
        raise ValueError("Missing required performance profiles")
    return {
        "scope": "one release case on one hardware environment; all configured performance profiles",
        "artifact_sha256": artifact["artifact_sha256"],
        "baseline_artifact_sha256": baseline_artifact["artifact_sha256"],
        "same_scope": scope,
        "profiles": {
            f"input{n}_c{c}": result for (n, c), result in sorted(results.items())
        },
        "release_pass": all(result["release_pass"] for result in results.values()),
    }
