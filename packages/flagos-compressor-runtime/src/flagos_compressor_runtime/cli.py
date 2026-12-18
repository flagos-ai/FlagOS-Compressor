"""Small acceptance tools; missing evidence is never counted as a pass."""

import argparse
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import hashlib
from importlib import metadata
import json
import math
import os
from pathlib import Path
import re
import statistics
import time
import urllib.request
import zipfile
from contextlib import nullcontext

from .audit import validate_native_modules
from .contract import checkpoint_identity, inspect_checkpoint
from .comparison_controls import validate_driver_versions
from .execution_profile import matching_execution_profiles, validate_runtime_evidence


def write_report(path, result):
    text = json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    if path:
        Path(path).write_text(text)
    else:
        print(text, end="")


def doctor(wheel):
    import torch
    import vllm_fl

    cuda = torch.version.cuda is not None
    package_names = ["vllm", "vllm-plugin-fl", "torch", "transformers", "flagos-compressor-runtime"]
    if cuda:
        device_count = torch.cuda.device_count()
        expected_vllm = "0.32.0+cu129"
    else:
        import torch_npu  # noqa: F401

        package_names.append("torch-npu")
        device_count = torch.npu.device_count()
        expected_vllm = "0.32.0+empty"
    result = {
        "packages": {name: metadata.version(name) for name in package_names},
        "fl_import": vllm_fl.__file__,
        "device_type": "cuda" if cuda else "npu",
        "cuda_devices" if cuda else "npu_devices": device_count,
        "requested_runtime_overrides": {
            "npu_fast_gdn": os.getenv("FLAGOS_COMPRESSOR_NPU_FAST_GDN", "0") == "1",
            "npu_gdn_intermediate_dtype": os.getenv("FLAGOS_COMPRESSOR_NPU_GDN_INTERMEDIATE_DTYPE", "bf16"),
            "npu_gdn_host_solve": os.getenv("FLAGOS_COMPRESSOR_NPU_GDN_HOST_SOLVE", "0") == "1",
            "npu_gdn_host_library": os.getenv("FLAGOS_COMPRESSOR_NPU_GDN_HOST_LIBRARY"),
            "npu_cpu_offload_swap": os.getenv("FLAGOS_COMPRESSOR_NPU_OFFLOAD_SWAP", "0") == "1",
        },
    }
    if result["packages"]["vllm"] != expected_vllm:
        raise ValueError(f"Use the pinned vLLM {expected_vllm} image")
    if result["packages"]["vllm-plugin-fl"] != "0.5.0.dev0+g4856534":
        raise ValueError("Use the stock FL wheel from the locked official source")
    if not device_count:
        raise ValueError(f"Native stack cannot access a {result['device_type']} device")
    if wheel:
        distribution = metadata.distribution("vllm-plugin-fl")
        with zipfile.ZipFile(wheel) as archive:
            names = [
                n
                for n in archive.namelist()
                if n.startswith("vllm_fl/") and not n.endswith("/")
            ]
            for name in names:
                if Path(distribution.locate_file(name)).read_bytes() != archive.read(
                    name
                ):
                    raise ValueError(
                        f"Installed FL file differs from stock wheel: {name}"
                    )
        result["fl_wheel_sha256"] = hashlib.sha256(Path(wheel).read_bytes()).hexdigest()
        result["fl_files_verified"] = len(names)
    return result


def grade_answer(row, text):
    if "expected" not in row:
        return None
    if row.get("answer_type") == "multiple_choice":
        match = re.match(r"^\s*(?:Answer:\s*)?\(?([ABCD])(?:[\s.)]|$)", text, re.IGNORECASE)
        return bool(match and match.group(1).upper() == row["expected"].strip())
    return text.strip() == row["expected"].strip()


def benchmark(args):
    """Run fixed prompts through the OpenAI streaming API, record raw evidence.

    JSONL rows contain prompt and optional exact expected answer. This runner
    supports exact-match and explicit multiple-choice answers. Other
    task-specific evaluators can provide evidence using the same fields.
    """
    data = Path(args.dataset).read_bytes()
    cases = [json.loads(line) for line in data.splitlines() if line.strip()]
    if not cases:
        raise ValueError("Empty evaluation dataset")
    concurrency = getattr(args, "concurrency", 1)
    if concurrency < 1:
        raise ValueError("Concurrency must be positive")
    choice_ids = getattr(args, "choice_token_ids", None)
    if choice_ids is not None:
        if (len(choice_ids) != 4 or len(set(choice_ids)) != 4
                or any(type(i) is not int or i < 0 for i in choice_ids)):
            raise ValueError("Choice scoring requires four distinct nonnegative token IDs in A/B/C/D order")
        if args.max_tokens != 1:
            raise ValueError("Choice logprob scoring requires max_tokens=1")
        if any(row.get("answer_type") != "multiple_choice"
               or row.get("expected") not in ("A", "B", "C", "D")
               for row in cases):
            raise ValueError("Choice logprob scoring requires labelled A/B/C/D questions")

    def evaluate_one(row):
        payload = {
            "model": args.model,
            "prompt": row["prompt"],
            "temperature": 0,
            "max_tokens": args.max_tokens,
            "seed": 42,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if choice_ids is not None:
            payload.update(logprobs=4, logprob_token_ids=choice_ids,
                           return_tokens_as_token_ids=True)
        if getattr(args, "fixed_output_tokens", False):
            payload.update(ignore_eos=True, min_tokens=args.max_tokens)
        request = urllib.request.Request(
            args.url.rstrip("/") + "/v1/completions",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        start = time.perf_counter()
        first = None
        text = ""
        usage = {}
        choice_scores = None
        with urllib.request.urlopen(request, timeout=args.timeout) as response:
            for line in response:
                if not line.startswith(b"data: "):
                    continue
                body = line[6:].strip()
                if body == b"[DONE]":
                    break
                event = json.loads(body)
                usage = event.get("usage") or usage
                choices = event.get("choices", [])
                if choice_ids is not None and choices:
                    steps = (choices[0].get("logprobs") or {}).get("top_logprobs") or []
                    for scores in steps:
                        if choice_scores is not None:
                            raise ValueError("Expected exactly one choice scoring position")
                        if not scores or any(f"token_id:{i}" not in scores for i in choice_ids):
                            raise ValueError("Serving omitted requested choice logprobs")
                        choice_scores = {label: scores[f"token_id:{i}"]
                                         for label, i in zip("ABCD", choice_ids)}
                        if any(type(score) not in (int, float) or not math.isfinite(score)
                               for score in choice_scores.values()):
                            raise ValueError("Serving returned non-finite choice logprobs")
                        if first is None:
                            first = time.perf_counter()
                fragment = choices[0].get("text", "") if choices else ""
                if fragment and first is None:
                    first = time.perf_counter()
                text += fragment
        elapsed = time.perf_counter() - start
        if (choice_ids is None and not text) or first is None or not usage.get("completion_tokens"):
            raise ValueError("Serving returned empty text or missing token usage")
        if choice_ids is not None and (choice_scores is None or usage["completion_tokens"] != 1):
            raise ValueError("Serving did not return one complete choice scoring position")
        prediction = max(choice_scores, key=choice_scores.get) if choice_scores is not None else None
        sample = {
            "prompt": row["prompt"],
            "text": text,
            "elapsed_s": elapsed,
            "ttft_s": first - start,
            "output_tokens": usage["completion_tokens"],
            "input_tokens": usage.get("prompt_tokens"),
            "correct": prediction == row["expected"] if prediction is not None else grade_answer(row, text),
            "id": row.get("id"),
            "subject": row.get("subject"),
        }
        if choice_scores is not None:
            sample.update(predicted_choice=prediction, choice_logprobs=choice_scores)
        return sample

    samples = [None] * len(cases)
    journal = getattr(args, "samples_output", None)
    resume = getattr(args, "resume_manifest", None)
    provenance = []
    restored = {}
    if resume:
        if choice_ids is None or getattr(args, "fixed_output_tokens", False):
            raise ValueError("Only choice accuracy can resume; performance must be uninterrupted")
        from .choice_journal import load_resume

        restored, provenance = load_resume(resume, args.choice_metadata, cases)
        for index, sample in restored.items():
            samples[index] = sample
    if getattr(args, "choice_metadata", None) is not None:
        from .choice_journal import validate_metadata

        identity = args.choice_metadata
        validate_metadata(identity)
        expected = {
            "artifact_sha256": args.artifact_sha256,
            "dataset_sha256": hashlib.sha256(data).hexdigest(),
            "choice_token_ids": choice_ids,
            "concurrency": concurrency,
        }
        if any(identity[k] != value for k, value in expected.items()):
            raise ValueError("Choice journal metadata differs from this request")
        if not journal or Path(journal).exists():
            raise ValueError("Use a fresh samples output for each choice scoring segment")
        with Path(str(journal) + ".metadata.json").open("x") as descriptor:
            json.dump(identity, descriptor, indent=2)
            descriptor.write("\n")
    wall_start = time.perf_counter()
    with (Path(journal).open("x") if journal else nullcontext()) as stream:
        if stream and choice_ids is not None:
            from .choice_journal import lock_journal

            lock_journal(stream)
        executor = ThreadPoolExecutor(max_workers=concurrency)
        remaining = iter((i, row) for i, row in enumerate(cases) if samples[i] is None)
        pending = {}

        def submit_next():
            item = next(remaining, None)
            if item is not None:
                index, row = item
                pending[executor.submit(evaluate_one, row)] = index

        for _ in range(concurrency):
            submit_next()
        try:
            while pending:
                done, _ = wait(pending, return_when=FIRST_COMPLETED)
                for future in done:
                    index = pending.pop(future)
                    sample = future.result()
                    samples[index] = sample
                    if stream:
                        stream.write(json.dumps({"index": index, **sample}, ensure_ascii=False) + "\n")
                        stream.flush()
                    submit_next()
        finally:
            executor.shutdown(wait=True, cancel_futures=True)
    wall_elapsed = time.perf_counter() - wall_start
    graded = [s["correct"] for s in samples if s["correct"] is not None]

    def percentile(key, fraction):
        values = sorted(s[key] for s in samples)
        position = (len(values) - 1) * fraction
        low, high = math.floor(position), math.ceil(position)
        return values[low] + (values[high] - values[low]) * (position - low)

    report = {
        "schema_version": 1,
        "model": args.model,
        "artifact_sha256": args.artifact_sha256,
        "dataset_sha256": hashlib.sha256(data).hexdigest(),
        "max_tokens": args.max_tokens,
        "seed": 42,
        "temperature": 0,
        "concurrency": concurrency,
        "scoring_method": "choice_logprobs_v1" if choice_ids is not None else "generated_answer_v1",
        "choice_token_ids": choice_ids,
        "fixed_output_tokens": getattr(args, "fixed_output_tokens", False),
        "wall_elapsed_s": wall_elapsed,
        "serving_ok": True,
        "samples": samples,
        "accuracy": sum(graded) / len(graded) if graded else None,
        "scored_samples": len(graded),
        "output_tokens_per_second": sum(s["output_tokens"] for s in samples)
        / wall_elapsed,
        "p50_ttft_s": statistics.median(s["ttft_s"] for s in samples),
        "p95_ttft_s": percentile("ttft_s", .95),
        "p50_latency_s": statistics.median(s["elapsed_s"] for s in samples),
        "p95_latency_s": percentile("elapsed_s", .95),
    }
    if resume:
        # Discontinuous runs are accuracy evidence only. Never turn the new
        # segment's elapsed time into throughput for all restored requests.
        report.update(
            performance_qualified=False,
            resumed_samples=len(restored),
            new_samples=len(cases) - len(restored),
            resumed_from=provenance,
            segment_elapsed_s=wall_elapsed,
        )
        for key in ("wall_elapsed_s", "output_tokens_per_second", "p50_ttft_s", "p95_ttft_s", "p50_latency_s", "p95_latency_s"):
            report[key] = None
    return report


def _performance_comparison(baseline, candidate):
    """Require measured metrics and matching execution controls, without an SLO."""
    missing = []
    ratios = {}
    if any(report.get("performance_qualified") is False for report in (baseline, candidate)):
        missing.append("performance_qualified")
    methods = [report.get("memory_measurement", {}).get("method") for report in (baseline, candidate)]
    if methods[0] != methods[1]:
        raise ValueError("Baseline/candidate memory measurement methods disagree")
    for key in (
        "output_tokens_per_second", "p50_ttft_s", "p95_ttft_s",
        "p50_latency_s", "p95_latency_s", "peak_device_memory_bytes",
    ):
        values = [report.get(key) for report in (baseline, candidate)]
        if any(value is None for value in values):
            missing.append(key)
            continue
        if any(isinstance(value, bool) or not isinstance(value, (int, float))
               or not math.isfinite(value) or value <= 0 for value in values):
            raise ValueError(f"Invalid measured performance metric: {key}")
        ratios[key] = values[1] / values[0]
    for key in (
        "hardware", "device_ids", "tensor_parallel_size", "max_model_len",
        "execution_mode", "kv_cache_memory_bytes",
    ):
        values = [report.get("run_config", {}).get(key) for report in (baseline, candidate)]
        if any(value is None for value in values):
            missing.append(f"run_config.{key}")
        elif values[0] != values[1]:
            raise ValueError(f"Baseline/candidate execution conditions disagree: {key}")
    return {"complete": not missing, "missing": missing, "candidate_over_baseline": ratios}


def _matching_evaluation(baseline, candidate):
    validate_driver_versions(baseline, candidate)
    matching_execution_profiles(baseline, candidate, roles=("baseline", "candidate"))
    for key in ("dataset_sha256", "max_tokens", "seed", "temperature", "concurrency"):
        if baseline.get(key) is None or baseline.get(key) != candidate.get(key):
            raise ValueError(f"Baseline/candidate evaluation conditions disagree: {key}")
    for key, default in (("scoring_method", "generated_answer_v1"),
                         ("choice_token_ids", None), ("fixed_output_tokens", False)):
        if baseline.get(key, default) != candidate.get(key, default):
            raise ValueError(f"Baseline/candidate evaluation conditions disagree: {key}")


def assess(
    artifact,
    baseline,
    candidate,
    audit,
    *,
    max_drop_pp=None,
    min_speedup=None,
    max_latency_ratio=None,
    min_reduction=None,
    baseline_artifact=None,
    performance_mode="thresholds",
    baseline_performance=None,
    candidate_performance=None,
    mixed_review=None,
    baseline_audit=None,
):
    if performance_mode not in {"thresholds", "comparison"}:
        raise ValueError("Unknown performance acceptance mode")
    if performance_mode == "comparison" and (
        min_speedup is not None or max_latency_ratio is not None
    ):
        raise ValueError("Comparison mode does not accept performance thresholds")
    _matching_evaluation(baseline, candidate)
    if candidate.get("artifact_sha256") != artifact["artifact_sha256"]:
        raise ValueError("Candidate evidence belongs to another artifact")
    if (baseline_performance is None) != (candidate_performance is None):
        raise ValueError("Provide both baseline and candidate performance reports")
    perf_base = baseline_performance if baseline_performance is not None else baseline
    perf_candidate = candidate_performance if candidate_performance is not None else candidate
    _matching_evaluation(perf_base, perf_candidate)
    validate_driver_versions(baseline, candidate, perf_base, perf_candidate)
    runtime = validate_runtime_evidence(
        (baseline, candidate, perf_base, perf_candidate), audit, baseline_audit
    )
    if (perf_base.get("artifact_sha256") != baseline.get("artifact_sha256")
            or perf_candidate.get("artifact_sha256") != artifact["artifact_sha256"]):
        raise ValueError("Performance evidence belongs to another artifact")
    reduction = None
    if baseline_artifact is not None:
        if baseline.get("artifact_sha256") != baseline_artifact["artifact_sha256"]:
            raise ValueError("Baseline evidence belongs to another artifact")
        reduction = (
            1
            - artifact["safetensors_file_bytes"]
            / baseline_artifact["safetensors_file_bytes"]
        )
    artifacts = [e for e in audit if e.get("event") == "artifact"]
    if not artifacts or any(
        e.get("artifact_sha256") != artifact["artifact_sha256"] for e in artifacts
    ):
        raise ValueError("Use a fresh audit directory for this artifact/run")
    loaded = [e for e in audit if e.get("event") == "loaded"]
    executed = [e for e in audit if e.get("event") == "executed"]
    tp = perf_candidate.get("run_config", {}).get("tensor_parallel_size")
    native_error = None
    try:
        accuracy_tp = candidate.get("run_config", {}).get("tensor_parallel_size")
        if accuracy_tp is not None and (
            type(accuracy_tp) is not int or accuracy_tp != tp
        ):
            raise ValueError("Candidate accuracy and performance TP sizes disagree")
        validate_native_modules(artifact["modules"], loaded, executed, tp)
    except ValueError as error:
        # Preserve the failed gates and their reason in every profile report.
        native_error = str(error)
    native = native_error is None
    bits = {m["bits"] for m in artifact["modules"]}
    is_mixed = len(bits) > 1
    if mixed_review is not None and not is_mixed:
        raise ValueError("A mixed review requires multiple serialized integer bitwidths")
    homogeneous_max_drop = 1 if bits == {8} else 3 if bits == {4} else None
    if max_drop_pp is None:
        max_drop_pp = homogeneous_max_drop
    elif (not math.isfinite(max_drop_pp) or max_drop_pp < 0
          or homogeneous_max_drop is not None and max_drop_pp > homogeneous_max_drop):
        raise ValueError("Cannot weaken the homogeneous INT4/INT8 accuracy target")
    # Mixed checkpoints use their actual byte-weighted budget; do not call a
    # mixed W8/W4 artifact homogeneous INT4 and apply its 60% threshold.
    reduction_target = 0.4 if bits == {8} else 0.6 if bits == {4} else None
    if min_reduction is not None:
        if not 0 <= min_reduction < 1:
            raise ValueError("Compression target must lie in [0,1)")
        if reduction_target is not None and min_reduction < reduction_target:
            raise ValueError("Cannot weaken the homogeneous INT4/INT8 release target")
        reduction_target = min_reduction
    accuracy = None
    if baseline.get("accuracy") is not None and candidate.get("accuracy") is not None:
        accuracy = (baseline["accuracy"] - candidate["accuracy"]) * 100
    mixed_comparison = None
    if is_mixed:
        from .mixed import review_mixed

        mixed_comparison = review_mixed(artifact, baseline_artifact, baseline, candidate,
                                        mixed_review, _matching_evaluation)
    speedup = (
        perf_candidate["output_tokens_per_second"] / perf_base["output_tokens_per_second"]
    )
    latency_ratio = perf_candidate["p50_latency_s"] / perf_base["p50_latency_s"]
    comparison = (
        _performance_comparison(perf_base, perf_candidate)
        if performance_mode == "comparison" else None
    )
    if performance_mode == "comparison":
        if tp is None:
            performance_status = "pending"
        elif not native:
            performance_status = "fail"
        else:
            performance_status = "pass" if comparison["complete"] else "pending"
    elif min_speedup is None or max_latency_ratio is None:
        performance_status = "pending"
    else:
        performance_status = (
            "pass" if native and speedup >= min_speedup
            and latency_ratio <= max_latency_ratio else "fail"
        )
    gates = {
        "artifact_accuracy": {
            "status": (
                "pending"
                if accuracy is None
                or reduction is None
                or (reduction_target is None and not is_mixed)
                or not artifact.get("calibration", {}).get("verified")
                else (
                    "pass"
                    if (max_drop_pp is None or accuracy <= max_drop_pp)
                    and (reduction_target is None or reduction >= reduction_target)
                    else "fail"
                )
            ),
            "accuracy_drop_pp": accuracy,
            "max_drop_pp": max_drop_pp,
            "calibration_verified": artifact.get("calibration", {}).get(
                "verified", False
            ),
            "measured_file_reduction": reduction,
            "estimated_same_layout_reduction": artifact["same_scope_reduction"],
            "baseline_scope_requires_confirmation": "Use the same text/vision/tied-weight scope, checked by the test owner.",
            "reduction_target": reduction_target,
            "mixed_compression_budget_requires_review": reduction_target is None,
            "mixed_comparison": mixed_comparison,
        },
        "deployment": {
            "status": (
                "pass"
                if baseline.get("serving_ok") and candidate.get("serving_ok") and native
                else "fail"
            ),
            "native_execution_error": native_error,
            "loaded_runtime_modules": len(loaded),
            "executed_runtime_modules": len(executed),
        },
        "native_performance": {
            "status": performance_status,
            "mode": performance_mode,
            "comparison": comparison,
            "native_execution_verified": native,
            "throughput_speedup": speedup,
            "latency_ratio": latency_ratio,
            "min_speedup": min_speedup,
            "max_latency_ratio": max_latency_ratio,
            "benchmark_scope": f"supplied fixed prompts, concurrency={perf_base['concurrency']}; qualify every required load separately",
            "separate_performance_reports": baseline_performance is not None,
        },
    }
    if is_mixed and gates["artifact_accuracy"]["status"] == "pass":
        gates["artifact_accuracy"]["status"] = mixed_comparison["status"]
    return {
        "schema_version": 1,
        "scope": "one artifact and the supplied evaluation suite; not the complete release matrix",
        "artifact_sha256": artifact["artifact_sha256"],
        "runtime_comparison": runtime,
        "gates": gates,
        "release_pass": all(g["status"] == "pass" for g in gates.values()),
    }


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    inspect = commands.add_parser("inspect")
    inspect.add_argument("model")
    identity = commands.add_parser("fingerprint")
    identity.add_argument("model")
    doctor_parser = commands.add_parser("doctor")
    doctor_parser.add_argument("--fl-wheel")
    bench = commands.add_parser("evaluate")
    bench.add_argument("--url", required=True)
    bench.add_argument("--model", required=True)
    bench.add_argument("--dataset", required=True)
    bench.add_argument("--artifact-sha256", required=True)
    bench.add_argument("--max-tokens", type=int, default=64)
    bench.add_argument("--timeout", type=float, default=1800)
    bench.add_argument("--concurrency", type=int, default=1)
    bench.add_argument(
        "--tensor-parallel-size",
        type=int,
        help="Record the serving TP size for native execution assessment",
    )
    bench.add_argument("--samples-output", help="New JSONL journal; completed requests are flushed immediately")
    bench.add_argument("--choice-token-ids", type=int, nargs=4, metavar=("A", "B", "C", "D"),
                       help="Score four single-token answer continuations by first-step logprob; requires max-tokens=1")
    bench.add_argument("--fixed-output-tokens", action="store_true",
                       help="Performance only: ignore EOS and generate exactly max-tokens")
    report = commands.add_parser("assess")
    report.add_argument("--artifact", required=True)
    report.add_argument("--baseline", required=True)
    report.add_argument("--baseline-artifact", required=True)
    report.add_argument("--candidate", required=True)
    report.add_argument("--baseline-performance", help="Separate isolated generation report")
    report.add_argument("--candidate-performance", help="Matching candidate generation report")
    report.add_argument("--audit-dir", required=True)
    report.add_argument("--baseline-audit-dir", help="BF16 runtime audit; required when using the host GDN solver")
    report.add_argument("--max-drop-pp", type=float, help="Defaults to INT8 1pp / INT4 3pp; mixed uses an evidence review")
    report.add_argument("--mixed-review", help="BF16/INT4/INT8 comparisons, sensitivity evidence and explained mixed decision")
    report.add_argument("--min-speedup", type=float)
    report.add_argument("--max-latency-ratio", type=float)
    report.add_argument("--performance-mode", choices=("thresholds", "comparison"),
                        default="thresholds")
    report.add_argument("--min-reduction", type=float)
    for sub in (inspect, identity, doctor_parser, bench, report):
        sub.add_argument("--output")
    args = parser.parse_args()
    if args.command == "inspect":
        result = inspect_checkpoint(args.model)
    elif args.command == "fingerprint":
        result = checkpoint_identity(args.model)
    elif args.command == "doctor":
        result = doctor(args.fl_wheel)
    elif args.command == "evaluate":
        if args.tensor_parallel_size is not None and args.tensor_parallel_size < 1:
            parser.error("--tensor-parallel-size must be positive")
        result = benchmark(args)
        if args.tensor_parallel_size is not None:
            result["run_config"] = {"tensor_parallel_size": args.tensor_parallel_size}
    else:
        reports = [
            json.loads(Path(p).read_text())
            for p in (args.artifact, args.baseline, args.candidate)
        ]
        events = [
            json.loads(line)
            for p in Path(args.audit_dir).glob("runtime-*.jsonl")
            for line in p.read_text().splitlines()
            if line.strip()
        ]
        result = assess(
            *reports,
            events,
            max_drop_pp=args.max_drop_pp,
            min_speedup=args.min_speedup,
            max_latency_ratio=args.max_latency_ratio,
            min_reduction=args.min_reduction,
            baseline_artifact=json.loads(Path(args.baseline_artifact).read_text()),
            performance_mode=args.performance_mode,
            baseline_performance=json.loads(Path(args.baseline_performance).read_text()) if args.baseline_performance else None,
            candidate_performance=json.loads(Path(args.candidate_performance).read_text()) if args.candidate_performance else None,
            mixed_review=json.loads(Path(args.mixed_review).read_text()) if args.mixed_review else None,
            baseline_audit=[
                json.loads(line)
                for p in Path(args.baseline_audit_dir).glob("runtime-*.jsonl")
                for line in p.read_text().splitlines() if line.strip()
            ] if args.baseline_audit_dir else None,
        )
    write_report(args.output, result)
    if args.command == "assess" and not result["release_pass"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
