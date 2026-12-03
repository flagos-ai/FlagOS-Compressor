"""Compare recorded serving implementations, independently of weight precision.

Legacy reports without profiles remain distinguishable from verified profiles.
An optional runtime override in the audit always requires profiled evidence.
"""

import json
import re


PROFILE_FIELDS = (
    "image_digest",
    "vllm_version",
    "fl_wheel_sha256",
    "runtime_wheel_sha256",
    "runtime_overrides",
)
GDN_FLAGS = (
    "npu_fast_gdn",
    "npu_gdn_fp32_solve",
    "npu_gdn_host_solve",
)
SWITCH_ENV = {
    "npu_fast_gdn": "FLAGOS_COMPRESSOR_NPU_FAST_GDN",
    "npu_gdn_fp32_solve": "FLAGOS_COMPRESSOR_NPU_GDN_FP32_SOLVE",
    "npu_gdn_host_solve": "FLAGOS_COMPRESSOR_NPU_GDN_HOST_SOLVE",
    "npu_grouped_moe": "FLAGOS_COMPRESSOR_NPU_GROUPED_MOE",
    "npu_cpu_offload_swap": "FLAGOS_COMPRESSOR_NPU_OFFLOAD_SWAP",
}


def _normalized_overrides(overrides):
    result = dict(overrides)
    for key, env in SWITCH_ENV.items():
        if key in result and type(result[key]) is not bool:
            raise ValueError("Runtime switch must be a boolean: " + key)
        if env in result:
            # These Compressor switches use getenv(..., '0') == '1'. Keep
            # malformed values visible rather than silently treating typos as off.
            raw = result.pop(env)
            if raw not in (None, "0", "1"):
                raise ValueError("Runtime environment switch must be 0/1: " + env)
            enabled = raw == "1"
            if key in result and result[key] != enabled:
                raise ValueError(
                    "Execution profile has conflicting switch aliases: " + key
                )
            result[key] = enabled
        result.setdefault(key, False)
    return result


def _plugins(overrides):
    value = overrides.get("VLLM_PLUGINS")
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError("VLLM_PLUGINS must be a string or null")
    return [name.strip() for name in value.split(",") if name.strip()]


def _sha256(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def validate_execution_profile(profile):
    if not isinstance(profile, dict) or any(k not in profile for k in PROFILE_FIELDS):
        raise ValueError(
            "Execution profile requires image, versions, package hashes and runtime_overrides"
        )
    for key in ("fl_wheel_sha256", "runtime_wheel_sha256"):
        if not _sha256(profile[key]):
            raise ValueError("Execution profile requires a full SHA256: " + key)
    image = profile["image_digest"]
    if (
        not isinstance(image, str)
        or "sha256:" not in image
        or not _sha256(image.rsplit("sha256:", 1)[-1])
    ):
        raise ValueError("Execution profile requires a fixed image_digest")
    if not isinstance(profile["vllm_version"], str) or not profile["vllm_version"]:
        raise ValueError("Execution profile requires vllm_version")
    overrides = profile["runtime_overrides"]
    if not isinstance(overrides, dict) or any(
        not isinstance(k, str) for k in overrides
    ):
        raise ValueError("Execution profile requires runtime_overrides as an object")
    overrides = _normalized_overrides(overrides)
    plugins = _plugins(overrides)
    if plugins is not None and "flagos_compressor" not in plugins:
        if any(overrides[k] for k in SWITCH_ENV):
            raise ValueError(
                "Enabled Compressor override requires the Compressor plugin"
            )
        if str(overrides.get("quantization", "")).startswith("flagos_compressor"):
            raise ValueError("Compressor quantization requires the Compressor plugin")
    if sum(overrides.get(k, False) for k in GDN_FLAGS) > 1:
        raise ValueError("Execution profile selects conflicting GDN implementations")
    if overrides.get("npu_gdn_host_solve"):
        if not _sha256(overrides.get("npu_gdn_host_library_sha256")):
            raise ValueError("Host GDN profile requires npu_gdn_host_library_sha256")
    elif overrides.get("npu_gdn_host_library_sha256") is not None:
        raise ValueError("Host GDN library identity requires the enabled host solver")
    # Reject NaN and non-JSON values instead of accepting two equally invalid profiles.
    try:
        json.dumps(profile, allow_nan=False)
    except (TypeError, ValueError) as error:
        raise ValueError("Execution profile must contain finite JSON values") from error
    return {key: profile[key] for key in PROFILE_FIELDS}


def report_execution_profile(report):
    direct = report.get("execution_profile")
    journal = report.get("choice_journal_metadata") or {}
    if not isinstance(journal, dict):
        raise ValueError("Invalid choice journal metadata")
    nested = journal.get("execution_profile")
    if direct is not None and nested is not None and direct != nested:
        raise ValueError("Report and choice journal execution profiles disagree")
    profile = direct if direct is not None else nested
    return validate_execution_profile(profile) if profile is not None else None


def _comparable(profile):
    result = dict(profile)
    # Tags/repository spellings are not part of an immutable image identity.
    result["image_digest"] = (
        "sha256:" + profile["image_digest"].rsplit("sha256:", 1)[-1]
    )
    result["runtime_overrides"] = _normalized_overrides(profile["runtime_overrides"])
    return result


def _inactive_adapter(overrides):
    plugins = _plugins(overrides)
    return (
        plugins is not None
        and "flagos_compressor" not in plugins
        and "quantization" in overrides
        and overrides["quantization"] is None
    )


def _compare_profiles(baseline, candidate, across_weights=False):
    left, right = _comparable(baseline), _comparable(candidate)
    lo, ro = left["runtime_overrides"], right["runtime_overrides"]
    if _inactive_adapter(lo) and _inactive_adapter(ro):
        # An explicitly excluded entry point does not execute in either run.
        # Preserve both installed identities in the comparison result below.
        left.pop("runtime_wheel_sha256")
        right.pop("runtime_wheel_sha256")
    quantized_pair = (
        across_weights
        and "quantization" in lo
        and lo["quantization"] is None
        and ro.get("quantization")
        in ("flagos_compressor_npu", "flagos_compressor_cuda")
    )
    if quantized_pair:
        left_plugins, right_plugins = _plugins(lo), _plugins(ro)
        if right_plugins is None or "flagos_compressor" not in right_plugins:
            raise ValueError("Quantized comparison needs an explicit Compressor plugin")
        if left_plugins is None:
            raise ValueError("BF16 comparison needs an explicit plugin list")
        # Only the precision-specific adapter is allowed to differ. Other
        # plugins, their ordering, PYTHONPATH and unknown settings stay strict.
        lo["VLLM_PLUGINS"] = [p for p in left_plugins if p != "flagos_compressor"]
        ro["VLLM_PLUGINS"] = [p for p in right_plugins if p != "flagos_compressor"]
        for overrides in (lo, ro):
            overrides.pop("quantization")
            overrides.pop("npu_grouped_moe")  # packed MoE implementation only
        if "flagos_compressor" not in left_plugins:
            # An installed but explicitly disabled adapter cannot affect BF16.
            # Both-active comparisons (e.g. host GDN / DeepSeek) still pin it.
            left.pop("runtime_wheel_sha256")
            right.pop("runtime_wheel_sha256")
    for field in left:
        if left[field] != right[field]:
            detail = field
            if field == "runtime_overrides":
                keys = sorted(set(lo) | set(ro))
                detail += "." + next(
                    k for k in keys if (k in lo) != (k in ro) or lo.get(k) != ro.get(k)
                )
            raise ValueError("Serving execution profiles disagree: " + detail)


def matching_execution_profiles(*reports, required=False, roles=None):
    if roles is not None and (
        len(roles) != len(reports)
        or any(r not in ("baseline", "candidate") for r in roles)
    ):
        raise ValueError("Execution profile roles must label every compared report")
    profiles = [report_execution_profile(report) for report in reports]
    if required or any(p is not None for p in profiles):
        if not profiles or any(p is None for p in profiles):
            raise ValueError(
                "Every compared accuracy/performance report needs an execution profile"
            )
        if roles is None:
            for profile in profiles[1:]:
                _compare_profiles(profiles[0], profile)
            return dict(verified=True, profile=profiles[0])
        by_role = {}
        for role, profile in zip(roles, profiles):
            if role in by_role:
                _compare_profiles(by_role[role], profile)
            else:
                by_role[role] = profile
        if "baseline" in by_role and "candidate" in by_role:
            _compare_profiles(
                by_role["baseline"], by_role["candidate"], across_weights=True
            )
        result = dict(verified=True, profile=profiles[0], profiles_by_role=by_role)
        inactive = {}
        for role in by_role:
            values = {
                p["runtime_wheel_sha256"]
                for label, p in zip(roles, profiles)
                if label == role and _inactive_adapter(p["runtime_overrides"])
            }
            if len(values) > 1:
                inactive[role] = sorted(values)
        if inactive:
            result["inactive_adapter_wheels"] = inactive
        return result
    return dict(
        verified=False, reason="Legacy reports do not record execution profiles"
    )


def _has_override(events):
    return any(
        e.get("event")
        in ("runtime_override", "gdn_host_solve_executed", "cpu_offload_storage_swap")
        for e in events
    )


def validate_runtime_evidence(reports, candidate_audit, baseline_audit=None):
    """Require matching profiles and actual per-rank evidence for the host solver."""
    baseline_audit = baseline_audit or []
    match = matching_execution_profiles(
        *reports,
        required=_has_override(candidate_audit) or _has_override(baseline_audit),
        roles=("baseline", "candidate", "baseline", "candidate"),
    )
    if not match["verified"]:
        return match
    overrides = _normalized_overrides(match["profile"]["runtime_overrides"])
    expected_gdn = (
        "reference_host_eigen_solve"
        if overrides.get("npu_gdn_host_solve")
        else (
            "reference_fp32_unit_lower_solve"
            if overrides.get("npu_gdn_fp32_solve")
            else "stock_fl_flaggems_varlen" if overrides.get("npu_fast_gdn") else None
        )
    )
    for label, report, events in (
        ("baseline", reports[0], baseline_audit),
        ("candidate", reports[1], candidate_audit),
    ):
        registered = [
            e
            for e in events
            if e.get("event") == "runtime_override"
            and e.get("operation") == "gdn_prefill"
        ]
        if any(e.get("implementation") != expected_gdn for e in registered):
            raise ValueError(label + " GDN audit disagrees with the execution profile")
        if any(
            e.get("event") == "cpu_offload_storage_swap" for e in events
        ) and not overrides.get("npu_cpu_offload_swap"):
            raise ValueError(
                label + " offload audit disagrees with the execution profile"
            )
        executed = [e for e in events if e.get("event") == "gdn_host_solve_executed"]
        if not overrides.get("npu_gdn_host_solve"):
            if executed:
                raise ValueError(label + " host GDN execution was not declared")
            continue
        tp = report.get("run_config", {}).get("tensor_parallel_size")
        workers = {e.get("pid") for e in executed}
        if (
            type(tp) is not int
            or tp < 1
            or len(workers) != tp
            or any(type(pid) is not int or pid < 1 for pid in workers)
        ):
            raise ValueError(
                label + " host GDN needs actual execution evidence from every TP worker"
            )
        loaded_workers = {e["pid"] for e in events if e.get("event") == "loaded"}
        if loaded_workers and loaded_workers != workers:
            raise ValueError(
                label + " host GDN workers differ from packed-weight workers"
            )
        expected_sha = overrides["npu_gdn_host_library_sha256"]
        if any(
            e.get("implementation") != "reference_host_eigen_solve"
            or e.get("library_sha256") != expected_sha
            for e in executed + registered
        ):
            raise ValueError(
                label + " host GDN library differs from the recorded profile"
            )
    return match
