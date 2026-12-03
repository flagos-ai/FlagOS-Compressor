import copy
import json
from pathlib import Path

import pytest

from flagos_compressor_runtime.cli import assess
from flagos_compressor_runtime.execution_profile import (
    matching_execution_profiles,
    report_execution_profile,
    validate_execution_profile,
)
from test_acceptance import comparison_evidence


def profile(host=True):
    overrides = dict(
        npu_fast_gdn=False,
        npu_gdn_fp32_solve=False,
        npu_gdn_host_solve=host,
        npu_grouped_moe=False,
        npu_cpu_offload_swap=False,
    )
    if host:
        overrides["npu_gdn_host_library_sha256"] = "e" * 64
    return dict(
        image_digest="image@sha256:" + "a" * 64,
        vllm_version="0.32.0+empty",
        fl_wheel_sha256="2d6f54d5fe08fb1c641f5615a478ab8ba7bf9e6d6b84dfe1cef594af340aa1b3",
        runtime_wheel_sha256="c" * 64,
        runtime_overrides=overrides,
    )


def host_events(pids):
    return [
        dict(
            event="gdn_host_solve_executed",
            pid=pid,
            implementation="reference_host_eigen_solve",
            library_sha256="e" * 64,
        )
        for pid in pids
    ]


def evidence():
    artifact, baseline, candidate, audit = comparison_evidence()
    for report in (baseline, candidate):
        report["choice_journal_metadata"] = dict(execution_profile=profile())
    # Both TP ranks must load and execute the selected packed module.
    audit += [{**audit[1], "pid": 2}, {**audit[2], "pid": 2}]
    audit += host_events([1, 2])
    performance = copy.deepcopy([baseline, candidate])
    for report in performance:
        report.pop("choice_journal_metadata")
        report.update(execution_profile=profile(), dataset_sha256="performance-data")
    return [artifact, baseline, candidate, audit], performance, host_events([11, 12])


def evaluate(items, performance, baseline_audit):
    return assess(
        *items,
        baseline_artifact=dict(artifact_sha256="baseline", safetensors_file_bytes=1000),
        performance_mode="comparison",
        baseline_performance=performance[0],
        candidate_performance=performance[1],
        baseline_audit=baseline_audit,
    )


def test_all_four_reports_and_actual_tp_workers_agree():
    result = evaluate(*evidence())
    assert result["release_pass"] and result["runtime_comparison"]["verified"]
    assert result["runtime_comparison"]["profile"] == profile()


@pytest.mark.parametrize(
    "field",
    [
        "image_digest",
        "vllm_version",
        "fl_wheel_sha256",
        "runtime_wheel_sha256",
        "runtime_overrides",
    ],
)
def test_matching_scores_cannot_hide_a_different_runtime(field):
    items, performance, audit = evidence()
    changed = items[2]["choice_journal_metadata"]["execution_profile"]
    if field == "runtime_overrides":
        changed[field]["npu_gdn_host_library_sha256"] = "f" * 64
    elif field.endswith("sha256"):
        changed[field] = "f" * 64
    elif field == "image_digest":
        changed[field] = "image@sha256:" + "f" * 64
    else:
        changed[field] = "another-version"
    with pytest.raises(ValueError, match="profiles disagree"):
        evaluate(items, performance, audit)


@pytest.mark.parametrize("index", range(4))
def test_partial_profile_recording_is_rejected(index):
    items, performance, audit = evidence()
    report = [*items[1:3], *performance][index]
    report.pop("execution_profile" if index >= 2 else "choice_journal_metadata")
    with pytest.raises(ValueError, match="needs an execution profile"):
        evaluate(items, performance, audit)


def test_equal_performance_profiles_cannot_drift_from_accuracy_profiles():
    items, performance, audit = evidence()
    for report in performance:
        report["execution_profile"]["runtime_overrides"][
            "npu_gdn_host_library_sha256"
        ] = ("f" * 64)
    with pytest.raises(ValueError, match="profiles disagree"):
        evaluate(items, performance, audit)


def test_actual_override_cannot_hide_behind_legacy_reports():
    items, performance, audit = evidence()
    for report in items[1:3]:
        report.pop("choice_journal_metadata")
    for report in performance:
        report.pop("execution_profile")
    with pytest.raises(ValueError, match="needs an execution profile"):
        evaluate(items, performance, audit)


@pytest.mark.parametrize("which", ["baseline", "candidate"])
@pytest.mark.parametrize("defect", ["missing_worker", "wrong_library", "wrong_worker"])
def test_host_solver_needs_actual_matching_worker_evidence(which, defect):
    items, performance, baseline_audit = evidence()
    events = baseline_audit if which == "baseline" else items[3]
    executed = [e for e in events if e["event"] == "gdn_host_solve_executed"]
    if defect == "missing_worker":
        events.remove(executed[0])
    elif defect == "wrong_library":
        executed[0]["library_sha256"] = "f" * 64
    else:
        # Nonpositive worker IDs cannot stand in for real worker execution.
        executed[0]["pid"] = 0
    with pytest.raises(ValueError, match="host GDN"):
        evaluate(items, performance, baseline_audit)


def test_no_baseline_audit_cannot_qualify_a_host_solver_comparison():
    items, performance, _ = evidence()
    with pytest.raises(ValueError, match="baseline host GDN"):
        evaluate(items, performance, None)


def test_packed_and_host_solver_execution_must_use_same_candidate_workers():
    items, performance, audit = evidence()
    items[3][-1]["pid"] = 3
    with pytest.raises(ValueError, match="packed-weight workers"):
        evaluate(items, performance, audit)


def test_two_different_profile_locations_are_not_silently_prioritized():
    report = dict(
        execution_profile=profile(),
        choice_journal_metadata=dict(execution_profile=profile(False)),
    )
    with pytest.raises(ValueError, match="profiles disagree"):
        report_execution_profile(report)


@pytest.mark.parametrize(
    "defect", ["missing_hash", "bad_hash", "string_switch", "conflicting_gdn", "nan"]
)
def test_invalid_profiles_are_rejected_even_if_both_sides_match(defect):
    p = profile()
    if defect == "missing_hash":
        p["runtime_overrides"].pop("npu_gdn_host_library_sha256")
    elif defect == "bad_hash":
        p["runtime_wheel_sha256"] = "unknown"
    elif defect == "string_switch":
        p["runtime_overrides"]["npu_gdn_host_solve"] = "1"
    elif defect == "conflicting_gdn":
        p["runtime_overrides"]["npu_fast_gdn"] = True
    else:
        p["runtime_overrides"]["invalid"] = float("nan")
    with pytest.raises(ValueError):
        matching_execution_profiles(
            dict(execution_profile=p), dict(execution_profile=p)
        )


def test_legacy_reports_are_not_labelled_profile_verified():
    assert matching_execution_profiles({}, {})["verified"] is False
    assert validate_execution_profile(profile(False)) == profile(False)


def captured_profiles():
    fixture = Path(__file__).parent / "fixtures/npu-execution-profiles-20261127.json"
    return {
        k: v["profile"] for k, v in json.loads(fixture.read_text())["records"].items()
    }


def test_actual_bf16_quantized_profiles_are_comparable_without_erasing_roles():
    actual = captured_profiles()
    base, quant = actual["qwen27-bf16"], actual["qwen27-gptq"]
    reports = [dict(execution_profile=p) for p in (base, quant, base, quant)]
    result = matching_execution_profiles(
        *reports, roles=("baseline", "candidate", "baseline", "candidate")
    )
    assert result["verified"]
    assert result["profiles_by_role"] == dict(baseline=base, candidate=quant)
    # The same difference is unacceptable within one model's measurements.
    with pytest.raises(ValueError, match="profiles disagree"):
        matching_execution_profiles(*reports)


def test_actual_profile_pair_passes_through_full_assessor():
    artifact, baseline, candidate, audit = comparison_evidence()
    actual = captured_profiles()
    baseline["execution_profile"] = actual["qwen27-bf16"]
    candidate["execution_profile"] = actual["qwen27-gptq"]
    performance = copy.deepcopy([baseline, candidate])
    result = evaluate([artifact, baseline, candidate, audit], performance, [])
    assert result["release_pass"] and result["runtime_comparison"]["verified"]
    performance[1]["execution_profile"]["runtime_overrides"][
        "FLAGOS_COMPRESSOR_NPU_GROUPED_MOE"
    ] = "1"
    with pytest.raises(ValueError, match="profiles disagree"):
        evaluate([artifact, baseline, candidate, audit], performance, [])


@pytest.mark.parametrize("name", ["qwen27-awq", "qwen27-w8"])
def test_actual_tuning_environment_difference_is_not_normalized_away(name):
    actual = captured_profiles()
    with pytest.raises(ValueError, match="profiles disagree: runtime_overrides"):
        matching_execution_profiles(
            dict(execution_profile=actual["qwen27-bf16"]),
            dict(execution_profile=actual[name]),
            roles=("baseline", "candidate"),
        )


def quantized_profiles(*, baseline_active=False):
    base, quant = profile(False), profile(False)
    base["runtime_overrides"].update(
        quantization=None,
        VLLM_PLUGINS="fl,flagos_compressor" if baseline_active else "fl",
    )
    quant["runtime_overrides"].update(
        quantization="flagos_compressor_npu", VLLM_PLUGINS="fl,flagos_compressor"
    )
    return base, quant


def compare_weights(base, quant):
    return matching_execution_profiles(
        dict(execution_profile=base),
        dict(execution_profile=quant),
        roles=("baseline", "candidate"),
    )


def test_inactive_bf16_package_and_quantized_moe_can_differ():
    base, quant = quantized_profiles()
    quant["runtime_wheel_sha256"] = "d" * 64
    quant["runtime_overrides"]["npu_grouped_moe"] = True
    assert compare_weights(base, quant)["verified"]


def test_both_active_adapters_require_identical_package():
    base, quant = quantized_profiles(baseline_active=True)
    quant["runtime_wheel_sha256"] = "d" * 64
    with pytest.raises(ValueError, match="profiles disagree: runtime_wheel_sha256"):
        compare_weights(base, quant)


def test_inactive_adapter_versions_may_differ_between_bf16_measurements():
    base, quant = quantized_profiles()
    base_performance = copy.deepcopy(base)
    base_performance["runtime_wheel_sha256"] = "d" * 64
    result = matching_execution_profiles(
        *[dict(execution_profile=p) for p in (base, quant, base_performance, quant)],
        roles=("baseline", "candidate", "baseline", "candidate"),
    )
    assert result["verified"]
    assert result["inactive_adapter_wheels"] == {"baseline": ["c" * 64, "d" * 64]}
    assert result["profiles_by_role"]["baseline"] == base


@pytest.mark.parametrize("undeclared", [False, True])
def test_baseline_adapter_version_cannot_drift_if_active_or_unspecified(undeclared):
    base, quant = quantized_profiles(baseline_active=True)
    if undeclared:
        base["runtime_overrides"].pop("VLLM_PLUGINS")
    changed = copy.deepcopy(base)
    changed["runtime_wheel_sha256"] = "d" * 64
    with pytest.raises(ValueError, match="profiles disagree"):
        matching_execution_profiles(
            dict(execution_profile=base),
            dict(execution_profile=changed),
            roles=("baseline", "baseline"),
        )


@pytest.mark.parametrize(
    "field", ["quantization", "VLLM_PLUGINS", "npu_grouped_moe", "runtime_wheel_sha256"]
)
def test_precision_specific_fields_cannot_drift_between_accuracy_and_performance(field):
    base, quant = quantized_profiles()
    changed = copy.deepcopy(quant)
    if field == "runtime_wheel_sha256":
        changed[field] = "d" * 64
    elif field == "npu_grouped_moe":
        changed["runtime_overrides"][field] = True
    elif field == "VLLM_PLUGINS":
        changed["runtime_overrides"][field] += ",another_plugin"
    else:
        changed["runtime_overrides"][field] = "flagos_compressor_cuda"
    with pytest.raises(ValueError, match="profiles disagree"):
        matching_execution_profiles(
            *[dict(execution_profile=p) for p in (base, quant, base, changed)],
            roles=("baseline", "candidate", "baseline", "candidate"),
        )


@pytest.mark.parametrize(
    "key,value",
    [
        ("USE_FLAGTUNE", "0"),
        ("PYTHONPATH", "/unverified/overlay"),
        ("unknown_option", True),
        ("npu_fast_gdn", True),
        ("VLLM_PLUGINS", "fl,another_plugin,flagos_compressor"),
    ],
)
def test_shared_execution_options_remain_strict(key, value):
    base, quant = quantized_profiles()
    quant["runtime_overrides"][key] = value
    with pytest.raises(ValueError, match="profiles disagree"):
        compare_weights(base, quant)


def test_same_digest_with_another_tag_is_same_image():
    base, quant = quantized_profiles()
    quant["image_digest"] = "image:another-tag@sha256:" + "a" * 64
    assert compare_weights(base, quant)["verified"]


def test_environment_switches_and_boolean_switches_have_same_semantics():
    base, quant = quantized_profiles(baseline_active=True)
    for p in (base, quant):
        p["runtime_overrides"]["npu_gdn_fp32_solve"] = True
    quant["runtime_overrides"].pop("npu_gdn_fp32_solve")
    quant["runtime_overrides"]["FLAGOS_COMPRESSOR_NPU_GDN_FP32_SOLVE"] = "1"
    assert compare_weights(base, quant)["verified"]


@pytest.mark.parametrize(
    "defect",
    ["conflicting_alias", "missing_host_hash", "disabled_plugin", "invalid_env"],
)
def test_uppercase_environment_cannot_bypass_override_guards(defect):
    p = profile(False)
    overrides = p["runtime_overrides"]
    if defect == "conflicting_alias":
        overrides["FLAGOS_COMPRESSOR_NPU_GDN_HOST_SOLVE"] = "1"
    elif defect == "missing_host_hash":
        overrides.pop("npu_gdn_host_solve")
        overrides["FLAGOS_COMPRESSOR_NPU_GDN_HOST_SOLVE"] = "1"
    elif defect == "disabled_plugin":
        overrides.update(VLLM_PLUGINS="fl", npu_fast_gdn=True)
    else:
        overrides["FLAGOS_COMPRESSOR_NPU_GDN_HOST_SOLVE"] = "typo"
    with pytest.raises(ValueError):
        validate_execution_profile(p)


def test_uppercase_host_solver_still_requires_actual_worker_evidence():
    items, performance, audit = evidence()
    for report in [*items[1:3], *performance]:
        p = (
            report.get("execution_profile")
            or report["choice_journal_metadata"]["execution_profile"]
        )
        p["runtime_overrides"].pop("npu_gdn_host_solve")
        p["runtime_overrides"]["FLAGOS_COMPRESSOR_NPU_GDN_HOST_SOLVE"] = "1"
    assert evaluate(items, performance, audit)["release_pass"]
    with pytest.raises(ValueError, match="baseline host GDN"):
        evaluate(items, performance, [])
