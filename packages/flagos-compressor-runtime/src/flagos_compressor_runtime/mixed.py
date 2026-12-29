"""Evidence-bound mixed-precision review without invented numeric thresholds."""

import math


def review_mixed(artifact, baseline_artifact, baseline, candidate, review, matching):
    if review is None:
        return {"status": "pending", "missing": ["mixed_review"]}
    if (
        review.get("artifact_sha256") != artifact["artifact_sha256"]
        or not baseline_artifact
        or review.get("baseline_artifact_sha256")
        != baseline_artifact["artifact_sha256"]
    ):
        raise ValueError("Mixed review belongs to another artifact/baseline")
    missing = []
    mode = review.get("comparison_mode", "uniform_full_models")
    if mode not in {"uniform_full_models", "paired_module_controls"}:
        raise ValueError("Unknown mixed comparison mode")
    paired = mode == "paired_module_controls"
    if paired and artifact.get("family") != "deepseek_v4":
        raise ValueError(
            "Paired module controls apply only to the DeepSeek mixed-only release case"
        )
    references = review.get("references", {})
    comparisons = {}
    for label, bits in (("uniform_INT4", 4), ("uniform_INT8", 8)):
        reference = references.get(label)
        if not reference:
            if not paired:
                missing.append(label)
            continue
        weights, evaluation = reference["artifact"], reference["evaluation"]
        if evaluation.get("artifact_sha256") != weights["artifact_sha256"]:
            raise ValueError("Mixed reference scores belong to another artifact")
        if {m["bits"] for m in weights["modules"]} != {bits}:
            raise ValueError(f"Mixed review reference is not {label}")
        if not weights.get("calibration", {}).get("verified"):
            missing.append(label + ".calibration")
        matching(baseline, evaluation)
        shapes = {m["name"]: (m["k"], m["n"]) for m in weights["modules"]}
        if any(shapes.get(m["name"]) != (m["k"], m["n"]) for m in artifact["modules"]):
            raise ValueError(
                "Mixed/reference module shapes or selected scopes disagree"
            )
        comparisons[label] = {
            "artifact_sha256": weights["artifact_sha256"],
            "safetensors_file_bytes": weights["safetensors_file_bytes"],
            "accuracy": evaluation.get("accuracy"),
        }
        if evaluation.get("scored_samples") != baseline.get("scored_samples"):
            raise ValueError("Mixed/reference scored sample counts disagree")
    if (
        not baseline.get("scored_samples")
        or candidate.get("scored_samples") != baseline["scored_samples"]
    ):
        missing.append("complete_matching_scored_samples")
    comparisons["BF16"] = {
        "artifact_sha256": baseline_artifact["artifact_sha256"],
        "safetensors_file_bytes": baseline_artifact["safetensors_file_bytes"],
        "accuracy": baseline.get("accuracy"),
    }
    comparisons["mixed"] = {
        "artifact_sha256": artifact["artifact_sha256"],
        "safetensors_file_bytes": artifact["safetensors_file_bytes"],
        "accuracy": candidate.get("accuracy"),
    }
    for label, item in comparisons.items():
        score = item["accuracy"]
        if score is None:
            missing.append(label + ".accuracy")
        elif (
            type(score) not in (int, float)
            or not math.isfinite(score)
            or not 0 <= score <= 1
        ):
            raise ValueError("Invalid mixed-comparison accuracy")
        size = item["safetensors_file_bytes"]
        if type(size) is not int or size <= 0:
            raise ValueError("Invalid mixed-comparison file bytes")
    sensitivity = review.get("sensitivity", {})
    for key in (
        "dataset_sha256",
        "sample_count",
        "observations",
        "selection_rationale",
    ):
        if not sensitivity.get(key):
            missing.append("sensitivity." + key)
    if sensitivity.get("sample_count") is not None and (
        type(sensitivity["sample_count"]) is not int or sensitivity["sample_count"] <= 0
    ):
        raise ValueError("Sensitivity sample count must be positive")
    observations = sensitivity.get("observations", [])
    if not isinstance(observations, list):
        raise ValueError(
            "Sensitivity observations must be measured module-group records"
        )
    for observation in observations:
        if not observation.get("group") or not observation.get("module_count"):
            raise ValueError("Sensitivity observation must identify the measured group")
        for key in ("relative_mse_int4", "relative_mse_int8"):
            value = observation.get(key)
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(
                    "Sensitivity observation needs finite nonnegative measured errors"
                )
    if sensitivity.get("dataset_sha256") == baseline.get("dataset_sha256"):
        raise ValueError(
            "Do not choose mixed bit widths on the final accuracy test set"
        )
    byte_analysis = None
    if paired:
        groups = {o["group"] for o in observations}
        if not {"attention", "moe.routed", "moe.shared"} <= groups:
            missing.append("sensitivity.attention_routed_shared_controls")
        for key in ("accuracy_change_review", "retained_precision_rationale"):
            if not isinstance(review.get(key), str) or not review[key].strip():
                missing.append(key)

        # These are layout estimates, never fabricated uniform-model files or
        # task scores. Include qzeros/scales/g_idx and unchanged tensor bytes.
        def packed_bytes(module, bits):
            k, n, group = module["k"], module["n"], module["group_size"]
            return k * n * bits // 8 + k // group * n * (16 + bits) // 8 + k * 4

        expected = sum(packed_bytes(m, m["bits"]) for m in artifact["modules"])
        if artifact.get("quantized_bytes") != expected:
            raise ValueError(
                "Mixed quantized payload bytes disagree with serialized layout"
            )
        unchanged = artifact.get("unchanged_tensor_bytes")
        if type(unchanged) is not int or unchanged < 0:
            raise ValueError("Mixed review requires actual unchanged tensor bytes")
        header = artifact["safetensors_file_bytes"] - expected - unchanged
        if header < 0:
            raise ValueError("Mixed file bytes are smaller than tensor payload")
        byte_analysis = {
            "actual_file_bytes": artifact["safetensors_file_bytes"],
            "quantized_tensor_bytes": expected,
            "unchanged_tensor_bytes": unchanged,
            "header_and_padding_bytes": header,
            "uniform_payload_estimates_not_files": {
                f"INT{bits}": unchanged
                + sum(packed_bytes(m, bits) for m in artifact["modules"])
                for bits in (4, 8)
            },
            "accuracy_change_review": review.get("accuracy_change_review"),
            "retained_precision_rationale": review.get("retained_precision_rationale"),
        }
    expected_bits = {m["name"]: m["bits"] for m in artifact["modules"]}
    if review.get("selected_bitwidths") != expected_bits:
        raise ValueError("Mixed review bitwidths disagree with serialized modules")
    if set(review.get("retained_float_modules", [])) != set(
        artifact.get("float_modules", [])
    ):
        raise ValueError("Mixed review float-module inventory disagrees with artifact")
    flags = []
    if (
        artifact["safetensors_file_bytes"]
        >= baseline_artifact["safetensors_file_bytes"]
    ):
        flags.append("mixed_file_not_smaller_than_bf16")
    if not missing and all(
        label in comparisons for label in ("uniform_INT4", "uniform_INT8")
    ):
        sizes = [
            comparisons[label]["safetensors_file_bytes"]
            for label in ("uniform_INT4", "uniform_INT8")
        ]
        if not min(sizes) <= artifact["safetensors_file_bytes"] <= max(sizes):
            flags.append("size_outside_uniform_range")
        if candidate["accuracy"] < min(
            comparisons[label]["accuracy"] for label in ("uniform_INT4", "uniform_INT8")
        ):
            flags.append("accuracy_below_both_uniform_references")
    explanations = review.get("anomaly_explanations", {})
    for flag in flags:
        if (
            not isinstance(explanations.get(flag), str)
            or not explanations[flag].strip()
        ):
            missing.append("explanation." + flag)
    decision = review.get("decision")
    if decision not in {"pass", "fail", "pending", None}:
        raise ValueError("Mixed review decision must be pass/fail/pending")
    if not isinstance(review.get("rationale"), str) or not review["rationale"].strip():
        missing.append("rationale")
    if review.get("unresolved_anomalies"):
        missing.append("unresolved_anomalies")
    status = (
        "fail"
        if decision == "fail"
        else "pass" if decision == "pass" and not missing else "pending"
    )
    elements = sum(m["k"] * m["n"] for m in artifact["modules"])
    return {
        "status": status,
        "missing": missing,
        "comparisons": comparisons,
        "comparison_mode": mode,
        "byte_analysis": byte_analysis,
        "flags_requiring_explanation": flags,
        "rationale": review.get("rationale"),
        "selected_weight_average_bits": sum(
            m["k"] * m["n"] * m["bits"] for m in artifact["modules"]
        )
        / elements,
        "numeric_thresholds": None,
    }
