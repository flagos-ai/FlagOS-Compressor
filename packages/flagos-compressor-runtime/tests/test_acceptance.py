import copy
import pytest

from flagos_compressor_runtime.cli import assess


def native_events(modules, tp):
    events = [{"event": "artifact", "artifact_sha256": "candidate"}]
    for pid in range(1, tp + 1):
        for module in modules:
            path = dict(
                pid=pid,
                module=module["name"],
                bits=module["bits"],
                kernel="npu_weight_quant_batchmatmul",
            )
            events.append(
                dict(
                    path,
                    event="loaded",
                    source_modules=[module["name"]],
                    float_weight_resident=False,
                    resident_bytes=100,
                )
            )
            events.append(dict(path, event="executed"))
    return events


def evidence(tp=1):
    artifact = {
        "artifact_sha256": "candidate",
        "calibration": {"verified": True},
        "same_scope_reduction": 0.7,
        "safetensors_file_bytes": 300,
        "modules": [{"name": "a", "bits": 4}],
    }
    baseline = {
        "artifact_sha256": "baseline",
        "dataset_sha256": "data",
        "max_tokens": 64,
        "seed": 42,
        "temperature": 0,
        "concurrency": 1,
        "accuracy": 0.8,
        "output_tokens_per_second": 10,
        "p50_latency_s": 2,
        "serving_ok": True,
        "run_config": {"tensor_parallel_size": tp},
    }
    candidate = {
        **baseline,
        "artifact_sha256": "candidate",
        "accuracy": 0.79,
        "output_tokens_per_second": 12,
        "p50_latency_s": 1.8,
    }
    audit = native_events(artifact["modules"], tp)
    return artifact, baseline, candidate, audit


def evaluate(items, **kw):
    return assess(
        *items,
        max_drop_pp=3,
        min_speedup=kw.get("speedup", 1.1),
        max_latency_ratio=kw.get("latency", 1.0),
        performance_mode=kw.get("performance_mode", "thresholds"),
        baseline_artifact=kw.get(
            "baseline_artifact",
            {
                "artifact_sha256": "baseline",
                "safetensors_file_bytes": 1000,
            },
        ),
    )


def test_three_gates_require_accuracy_native_execution_and_agreed_slo():
    assert evaluate(evidence())["release_pass"]
    assert not evaluate(evidence(), speedup=None)["release_pass"]
    assert not evaluate(evidence(), baseline_artifact=None)["release_pass"]
    artifact, baseline, candidate, audit = evidence()
    candidate["accuracy"] = None
    assert not evaluate((artifact, baseline, candidate, audit))["release_pass"]
    items = evidence()
    items[0]["calibration"]["verified"] = False
    assert not evaluate(items)["release_pass"]
    items = evidence()
    items[1]["serving_ok"] = False
    assert not evaluate(items)["release_pass"]


@pytest.mark.parametrize(
    "defect", ["no_execution", "wrong_coverage", "float_weight", "slow", "accuracy"]
)
def test_serving_success_alone_cannot_pass_release(defect):
    items = copy.deepcopy(evidence())
    if defect == "no_execution":
        items[3].pop()
    elif defect == "wrong_coverage":
        items[3][1]["source_modules"] = ["other"]
    elif defect == "float_weight":
        items[3][1]["float_weight_resident"] = True
    elif defect == "slow":
        items[2]["output_tokens_per_second"] = 5
    else:
        items[2]["accuracy"] = 0.70
    assert not evaluate(items)["release_pass"]


def test_evidence_for_another_checkpoint_or_dataset_is_rejected():
    items = evidence()
    items[2]["artifact_sha256"] = "different-weights"
    with pytest.raises(ValueError, match="artifact"):
        evaluate(items)
    items = evidence()
    items[2]["dataset_sha256"] = "different-dataset"
    with pytest.raises(ValueError, match="conditions"):
        evaluate(items)


@pytest.mark.parametrize("field,value", [("scoring_method", "choice_logprobs_v1"),
                                         ("choice_token_ids", [1, 2, 3, 4])])
def test_incomparable_scoring_evidence_is_rejected(field, value):
    items = evidence()
    items[2][field] = value
    with pytest.raises(ValueError, match=field):
        evaluate(items)


def test_file_compression_uses_actual_baseline_not_alias_inflated_estimate():
    # A same-layout estimate can count a tied embedding twice. It must not
    # make a 50% reduction pass the 60% INT4 target.
    result = evaluate(
        evidence(),
        baseline_artifact={
            "artifact_sha256": "baseline",
            "safetensors_file_bytes": 600,
        },
    )
    assert not result["release_pass"]
    assert result["gates"]["artifact_accuracy"]["measured_file_reduction"] == 0.5


def comparison_evidence():
    items = evidence(tp=2)
    for report in items[1:3]:
        report.update(p50_ttft_s=0.5, p95_ttft_s=0.7, p95_latency_s=3.0,
                      peak_device_memory_bytes=1000,
                      run_config={"hardware": "Ascend 910C", "device_ids": [14, 15],
                                  "tensor_parallel_size": 2, "max_model_len": 4096,
                                  "execution_mode": "eager", "kv_cache_memory_bytes": 500})
    return items


def compare(items):
    return evaluate(items, performance_mode="comparison", speedup=None, latency=None)


@pytest.mark.parametrize("tp", [0, -1, False, True, 2.0, "2", None])
def test_invalid_tp_cannot_qualify_native_execution(tp):
    items = comparison_evidence()
    for report in items[1:3]:
        report["run_config"]["tensor_parallel_size"] = tp
    assert not compare(items)["gates"]["native_performance"]["native_execution_verified"]


def test_explicit_comparison_mode_records_regression_without_inventing_slo():
    items = comparison_evidence()
    items[2]["output_tokens_per_second"] = 5
    result = compare(items)
    assert result["release_pass"]
    gate = result["gates"]["native_performance"]
    assert gate["throughput_speedup"] == 0.5
    assert gate["comparison"]["complete"]
    assert gate["min_speedup"] is None


@pytest.mark.parametrize("missing", ["p50_ttft_s", "p95_ttft_s", "p95_latency_s",
                                    "peak_device_memory_bytes", "run_config"])
def test_comparison_mode_still_requires_measured_evidence(missing):
    items = comparison_evidence()
    del items[2][missing]
    result = compare(items)
    assert not result["release_pass"]
    assert result["gates"]["native_performance"]["status"] == "pending"


def test_comparison_mode_rejects_different_kv_budget_and_false_native_execution():
    items = comparison_evidence()
    items[2]["run_config"]["kv_cache_memory_bytes"] = 400
    with pytest.raises(ValueError, match="execution conditions"):
        compare(items)
    items = comparison_evidence()
    items[3].pop()
    assert not compare(items)["release_pass"]


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -1, 0, True])
def test_comparison_mode_rejects_invalid_metrics(value):
    items = comparison_evidence()
    items[2]["peak_device_memory_bytes"] = value
    with pytest.raises(ValueError, match="Invalid measured performance"):
        compare(items)


def test_separate_accuracy_and_performance_reports_are_bound_to_same_weights():
    items = evidence(tp=2)
    perf = comparison_evidence()[1:3]
    for report in perf:
        report.update(dataset_sha256="performance-data", concurrency=4, fixed_output_tokens=True)
    for report in items[1:3]:
        report["performance_qualified"] = False
    result = assess(*items, baseline_artifact={"artifact_sha256": "baseline", "safetensors_file_bytes": 1000},
                    max_drop_pp=3, min_speedup=None, max_latency_ratio=None,
                    performance_mode="comparison", baseline_performance=perf[0], candidate_performance=perf[1])
    assert result["release_pass"]
    assert result["gates"]["native_performance"]["separate_performance_reports"]
    perf[1]["artifact_sha256"] = "other"
    with pytest.raises(ValueError, match="Performance evidence"):
        assess(*items, max_drop_pp=3, min_speedup=None, max_latency_ratio=None,
               baseline_performance=perf[0], candidate_performance=perf[1])


def test_explicit_unqualified_performance_cannot_be_accepted():
    items = comparison_evidence()
    items[2]["performance_qualified"] = False
    result = compare(items)
    assert not result["release_pass"]
    assert "performance_qualified" in result["gates"]["native_performance"]["comparison"]["missing"]


def mixed_evidence():
    items = comparison_evidence()
    artifact, baseline, candidate, audit = items
    artifact.update(safetensors_file_bytes=400, modules=[
        {"name": "a", "bits": 8, "k": 128, "n": 32},
        {"name": "b", "bits": 4, "k": 128, "n": 32}], float_modules=["norm"])
    baseline["scored_samples"] = candidate["scored_samples"] = 100
    audit[:] = native_events(artifact["modules"], tp=2)
    review = {"artifact_sha256": "candidate", "baseline_artifact_sha256": "baseline",
              "selected_bitwidths": {"a": 8, "b": 4}, "retained_float_modules": ["norm"],
              "decision": "pass", "rationale": "Measured group sensitivity explains attention W8 and expert W4.",
              "sensitivity": {"dataset_sha256": "independent-calibration-data", "sample_count": 16,
                              "selection_rationale": "Attention has the larger W4 output error.",
                              "observations": [{"group": "attention", "module_count": 1,
                                                "relative_mse_int4": .02, "relative_mse_int8": .001}]},
              "references": {}}
    for bits, size, accuracy in [(4, 300, .78), (8, 550, .795)]:
        identity = f"uniform-{bits}"
        reference = {**copy.deepcopy(artifact), "artifact_sha256": identity, "safetensors_file_bytes": size}
        for module in reference["modules"]:
            module["bits"] = bits
        review["references"][f"uniform_INT{bits}"] = {
            "artifact": reference, "evaluation": {**candidate, "artifact_sha256": identity, "accuracy": accuracy}}
    return items, review


def assess_mixed(items, review, baseline_bytes=1000):
    return assess(*items, baseline_artifact={"artifact_sha256": "baseline", "safetensors_file_bytes": baseline_bytes},
                  performance_mode="comparison", mixed_review=review)


def test_mixed_uses_comparisons_and_reasoned_review_without_numeric_thresholds():
    items, review = mixed_evidence()
    result = assess_mixed(items, review)
    assert result["release_pass"]
    gate = result["gates"]["artifact_accuracy"]
    assert gate["max_drop_pp"] is None and gate["reduction_target"] is None
    assert gate["mixed_comparison"]["selected_weight_average_bits"] == 6
    assert not assess_mixed(items, None)["release_pass"]
    review["decision"] = "pending"
    assert not assess_mixed(items, review)["release_pass"]


def test_mixed_anomalies_require_explanation_and_cannot_hide_unresolved_issues():
    items, review = mixed_evidence()
    items[2]["accuracy"] = .75
    assert not assess_mixed(items, review)["release_pass"]
    review["anomaly_explanations"] = {"accuracy_below_both_uniform_references": "Investigated the measured small-sample routing difference; evidence attached in review."}
    review["unresolved_anomalies"] = ["routing stability still under investigation"]
    assert not assess_mixed(items, review)["release_pass"]


@pytest.mark.parametrize("defect", ["wrong_weights", "wrong_bits", "test_set_tuning", "missing_reference", "no_sensitivity"])
def test_mixed_review_rejects_missing_or_mismatched_evidence(defect):
    items, review = mixed_evidence()
    if defect == "wrong_weights":
        review["artifact_sha256"] = "other"
    elif defect == "wrong_bits":
        review["selected_bitwidths"]["a"] = 4
    elif defect == "test_set_tuning":
        review["sensitivity"]["dataset_sha256"] = "data"
    elif defect == "missing_reference":
        del review["references"]["uniform_INT8"]
    else:
        review["sensitivity"]["observations"] = []
    if defect in {"missing_reference", "no_sensitivity"}:
        assert not assess_mixed(items, review)["release_pass"]
    else:
        with pytest.raises(ValueError):
            assess_mixed(items, review)


def test_deepseek_mixed_only_scope_uses_measured_module_controls_and_file_accounting():
    items, review = mixed_evidence()
    review.update(
        comparison_mode="paired_module_controls",
        references={},
        accuracy_change_review="Full mixed/BF16 core task scores reviewed against paired module errors.",
        retained_precision_rationale="Grouped output projection and non-selected controls retain BF16.",
    )
    # Existing Qwen full-uniform cases cannot use the mixed-only exception.
    with pytest.raises(ValueError, match="only to the DeepSeek"):
        assess_mixed(items, review)
    artifact = items[0]
    artifact.update(
        family="deepseek_v4",
        quantized_bytes=7344,
        unchanged_tensor_bytes=128,
        safetensors_file_bytes=7600,
    )
    for module in artifact["modules"]:
        module["group_size"] = 128
    review["sensitivity"]["observations"] += [
        dict(
            group=group, module_count=1, relative_mse_int4=0.01, relative_mse_int8=0.001
        )
        for group in ("moe.routed", "moe.shared")
    ]
    result = assess_mixed(items, review, baseline_bytes=20000)
    assert result["release_pass"]
    comparison = result["gates"]["artifact_accuracy"]["mixed_comparison"]
    assert set(comparison["comparisons"]) == {"BF16", "mixed"}
    assert comparison["byte_analysis"]["header_and_padding_bytes"] == 128
    assert not assess_mixed(items, review, baseline_bytes=1000)["release_pass"]
    del review["accuracy_change_review"]
    assert not assess_mixed(items, review, baseline_bytes=20000)["release_pass"]


@pytest.mark.parametrize(
    "defect",
    [
        "split_coverage",
        "missing_module",
        "extra_worker",
        "invalid_pid",
        "loaded_bits",
        "executed_bits",
        "executed_kernel",
        "missing_kernel",
        "extra_execution",
        "duplicate_load",
        "duplicate_execution",
    ],
)
def test_mixed_native_evidence_is_checked_on_each_worker(defect):
    items, review = mixed_evidence()
    audit = items[3]
    if defect == "split_coverage":
        # The union still covers both modules, but neither worker is complete.
        audit[:] = [
            e
            for e in audit
            if (e.get("pid"), e.get("module")) not in {(1, "a"), (2, "b")}
        ]
    elif defect == "missing_module":
        del audit[-2:]
    elif defect == "extra_worker":
        audit.extend({**e, "pid": 3} for e in audit[1:5])
    elif defect == "invalid_pid":
        for event in audit:
            if event.get("pid") == 2:
                event["pid"] = 0
    elif defect == "loaded_bits":
        # Both widths are still present, but assigned to the wrong source modules.
        for event in audit[-4:]:
            event["bits"] = 8 if event["bits"] == 4 else 4
    elif defect == "executed_bits":
        audit[-1]["bits"] = 8
    elif defect == "executed_kernel":
        audit[-1]["kernel"] = "npu_weight_quant_batchmatmul_per_expert"
    elif defect == "missing_kernel":
        del audit[-1]["kernel"]
        del audit[-2]["kernel"]
    elif defect == "extra_execution":
        audit.append({**audit[-1], "module": "unloaded"})
    elif defect == "duplicate_load":
        audit.insert(1, {**audit[1], "bits": 4})
    else:
        audit.insert(2, {**audit[2], "bits": 4})
    result = assess_mixed(items, review)
    assert not result["release_pass"]
    assert result["gates"]["deployment"]["status"] == "fail"
    assert result["gates"]["native_performance"]["status"] == "fail"


def test_separate_performance_evidence_cannot_reduce_the_expected_worker_count():
    items = comparison_evidence()
    perf = copy.deepcopy(items[1:3])
    for report in perf:
        report["run_config"]["tensor_parallel_size"] = 1
    items[3][:] = native_events(items[0]["modules"], tp=1)
    result = assess(
        *items,
        baseline_artifact=dict(artifact_sha256="baseline", safetensors_file_bytes=1000),
        performance_mode="comparison",
        baseline_performance=perf[0],
        candidate_performance=perf[1],
    )
    assert not result["release_pass"]
    assert "TP sizes disagree" in result["gates"]["deployment"]["native_execution_error"]


def test_undeclared_worker_count_cannot_be_inferred_from_partial_evidence():
    items = evidence()
    for report in items[1:3]:
        del report["run_config"]
    result = evaluate(items)
    assert not result["release_pass"]
    assert (
        "tensor_parallel_size"
        in result["gates"]["deployment"]["native_execution_error"]
    )


def test_fused_module_covers_multiple_same_width_sources_per_worker():
    items = comparison_evidence()
    items[0]["modules"].append(dict(name="b", bits=4))
    for event in items[3]:
        if event["event"] == "loaded":
            event["source_modules"].append("b")
    assert compare(items)["release_pass"]
