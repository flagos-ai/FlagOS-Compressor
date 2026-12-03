"""Assemble one hardware/case result from complete, artifact-bound evidence.

Manifest paths resolve relative to the manifest, including the frozen policy
and matrix paths. Raw accuracy reports are required; score summaries and short
deployment probes cannot satisfy the complete accuracy gate.
"""

import argparse
import hashlib
import json
from pathlib import Path

from flagos_compressor_runtime.release import (
    assess_profiles,
    validate_accuracy,
    validate_execution,
)
from flagos_compressor_runtime.profile_binding import load_choice_profile_binding
from flagos_compressor_runtime.execution_profile import report_execution_profile
from flagos_compressor_runtime.comparison_controls import validate_driver_versions


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    manifest = json.loads(args.manifest.read_text())
    root = args.manifest.resolve().parent
    hashes = {}

    def read(path):
        file = root / path
        raw = file.read_bytes()
        hashes[str(file)] = hashlib.sha256(raw).hexdigest()
        return json.loads(raw)

    policy = read(manifest["policy"])
    matrix = read(manifest["matrix"])
    cases = {c["id"]: c for c in matrix["cases"]}
    case = cases[manifest["case"]]
    executor = {**matrix["executor"], **case.get("executor", {})}
    platform = manifest["platform"]
    if platform not in ("npu", "cuda") or (
        platform == "cuda" and not case["model"].startswith("Qwen3.6")
    ):
        raise ValueError("Case/platform is outside the current release matrix")
    environment = read(manifest["environment"])
    if (
        environment.get("device_type") != platform
        or environment.get("fl_files_verified") != 336
        or environment.get("fl_wheel_sha256")
        != "2d6f54d5fe08fb1c641f5615a478ab8ba7bf9e6d6b84dfe1cef594af340aa1b3"
    ):
        raise ValueError("Release requires the unchanged locked FL environment")
    artifact = read(manifest["artifact"])
    baseline_artifact = read(manifest["baseline_artifact"])
    if not manifest.get("same_scope"):
        raise ValueError("Release manifest requires the actual same-scope report")
    same_scope = read(manifest["same_scope"])
    if artifact["algorithm"] != case["algorithm"]:
        raise ValueError("Artifact algorithm differs from release case")
    bits = {m["bits"] for m in artifact["modules"]}
    if bits != ({case["bits"]} if isinstance(case.get("bits"), int) else {4, 8}):
        raise ValueError("Artifact bit widths differ from release case")
    dataset_raw = (root / manifest["dataset"]).read_bytes()
    dataset_sha = hashlib.sha256(dataset_raw).hexdigest()
    dataset = [json.loads(line) for line in dataset_raw.splitlines() if line.strip()]
    bindings = manifest.get("accuracy_profile_bindings", {})
    if not isinstance(bindings, dict) or set(bindings) - {"baseline", "candidate"}:
        raise ValueError(
            "Accuracy profile bindings must name baseline/candidate reports"
        )

    def read_accuracy(role):
        path = manifest[role + "_accuracy"]
        if role in bindings:
            return load_choice_profile_binding(
                root / path, root / bindings[role], hashes
            )
        return read(path)

    baseline = read_accuracy("baseline")
    candidate = read_accuracy("candidate")
    validate_driver_versions(baseline, candidate, required=True)

    def validate_environment_profile(report):
        profile = report_execution_profile(report)
        if (
            profile is not None
            and profile["fl_wheel_sha256"] != environment["fl_wheel_sha256"]
        ):
            raise ValueError(
                "Execution profile differs from the verified FL environment"
            )

    accuracy = {}
    choice_ids = policy["accuracy"][
        (
            "qwen36_choice_token_ids"
            if case["model"].startswith("Qwen")
            else "deepseek_choice_token_ids"
        )
    ]
    for label, report in (("BF16", baseline), ("candidate", candidate)):
        validate_environment_profile(report)
        validate_execution(report, executor)
        if report.get("choice_token_ids") != choice_ids:
            raise ValueError("Accuracy report uses different choice tokens")
        accuracy[label] = validate_accuracy(
            report, dataset, dataset_sha, policy["accuracy"]
        )
    # Accuracy jobs may use different physical cards of the same platform,
    # but the model's execution semantics must match.
    for key in (
        "hardware",
        "tensor_parallel_size",
        "max_model_len",
        "execution_mode",
        "kv_cache_memory_bytes",
    ):
        value = baseline.get("run_config", {}).get(key)
        if value is None or value != candidate.get("run_config", {}).get(key):
            raise ValueError(f"Accuracy execution conditions disagree: {key}")

    def read_audit(directory):
        events = []
        for file in sorted((root / directory).glob("runtime-*.jsonl")):
            raw = file.read_bytes()
            hashes[str(file)] = hashlib.sha256(raw).hexdigest()
            events.extend(json.loads(line) for line in raw.splitlines() if line.strip())
        return events

    audit = read_audit(manifest["audit_dir"])
    baseline_audit = (
        read_audit(manifest["baseline_audit_dir"])
        if manifest.get("baseline_audit_dir")
        else None
    )
    pairs = [
        (read(pair["baseline"]), read(pair["candidate"]))
        for pair in manifest["performance"]
    ]
    driver_comparison = validate_driver_versions(
        baseline,
        candidate,
        *(report for pair in pairs for report in pair),
        required=True,
    )
    for pair in pairs:
        for report in pair:
            validate_environment_profile(report)
            validate_execution(report, executor)
    review = read(manifest["mixed_review"]) if manifest.get("mixed_review") else None
    result = assess_profiles(
        artifact,
        baseline_artifact,
        baseline,
        candidate,
        audit,
        pairs,
        policy["performance"],
        review,
        same_scope=same_scope,
        baseline_audit=baseline_audit,
    )
    result.update(
        case=manifest["case"],
        platform=platform,
        driver_comparison=driver_comparison,
        accuracy=accuracy,
        evidence_sha256=hashes,
        dataset_sha256=dataset_sha,
        manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
    )
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {
                k: v
                for k, v in result.items()
                if k not in ("profiles", "evidence_sha256")
            }
        )
    )
    if not result["release_pass"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
