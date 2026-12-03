"""Reassess supplied manifests and account for every required hardware/case.

All raw evidence referenced by each manifest must be available locally. Missing
manifests remain missing; previous case summaries are never used as substitutes.
The output directory must be new and retains every case result and failure log.
"""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def required_cases(matrix):
    cases = matrix["cases"]
    if not cases or len({case["id"] for case in cases}) != len(cases):
        raise ValueError("Release matrix must have unique, nonempty cases")
    required = []
    for case in cases:
        required.append((case["id"], "npu"))
        if case["model"].startswith("Qwen3.6"):
            required.append((case["id"], "cuda"))
    return required


def native_platform(manifest_path, manifest, platform, evidence_hashes):
    allowed = {
        "cuda": {"marlin_gemm", "moe_wna16_marlin_gemm"},
        "npu": {
            "npu_weight_quant_batchmatmul",
            "npu_weight_quant_batchmatmul_per_expert",
            "npu_grouped_matmul_int4",
            "npu_grouped_matmul_int8_k_groups",
        },
    }[platform]
    kernels = set()
    for path in (manifest_path.parent / manifest["audit_dir"]).glob("runtime-*.jsonl"):
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != evidence_hashes.get(str(path)):
            raise ValueError("Native audit changed after case assessment")
        for line in raw.splitlines():
            if not line.strip():
                continue
            event = json.loads(line)
            if event.get("event") in ("loaded", "executed"):
                kernel = event.get("kernel")
                if kernel not in allowed:
                    raise ValueError(
                        f"Native kernel does not match {platform}: {kernel}"
                    )
                kernels.add(kernel)
    if not kernels:
        raise ValueError("No native platform evidence")
    return sorted(kernels)


def assess_matrix(matrix_path, policy_path, manifests, output_dir):
    matrix_path, policy_path = matrix_path.resolve(), policy_path.resolve()
    matrix_sha, policy_sha = digest(matrix_path), digest(policy_path)
    matrix = json.loads(matrix_path.read_text())
    required = required_cases(matrix)
    selected = {}
    for path in manifests:
        path = path.resolve()
        manifest = json.loads(path.read_text())
        key = (manifest["case"], manifest["platform"])
        if key not in required:
            raise ValueError(f"Manifest is outside the release matrix: {key}")
        if key in selected:
            raise ValueError(f"Duplicate hardware/case manifest: {key}")
        for field, expected in (("matrix", matrix_sha), ("policy", policy_sha)):
            if digest(path.parent / manifest[field]) != expected:
                raise ValueError(f"Manifest uses a different frozen {field}: {path}")
        selected[key] = (path, digest(path))

    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    assessor = Path(__file__).with_name("assess_release_case.py")
    package = importlib.util.find_spec("flagos_compressor_runtime")
    if package is None:
        raise ValueError(
            "Install the runtime package or set PYTHONPATH to its src directory"
        )
    sources = [Path(__file__), assessor, *Path(package.origin).parent.glob("*.py")]
    source_hashes = {str(path.resolve()): digest(path) for path in sources}
    result = dict(
        schema_version=1,
        scope="Complete release matrix; raw evidence reassessed for each supplied manifest",
        matrix_sha256=matrix_sha,
        policy_sha256=policy_sha,
        assessor_sha256=digest(assessor),
        validator_source_sha256=source_hashes,
        release_pass=False,
        cases=[],
    )
    for index, (case, platform) in enumerate(required):
        row = dict(case=case, platform=platform, status="missing", release_pass=False)
        if (case, platform) in selected:
            path, manifest_sha = selected[(case, platform)]
            output = output_dir / f"case-{index:02d}.json"
            log = output_dir / f"case-{index:02d}.log"
            row.update(
                manifest=str(path),
                manifest_sha256=manifest_sha,
                log=log.name,
                status="error",
            )
            with log.open("x") as stream:
                run = subprocess.run(
                    [
                        sys.executable,
                        str(assessor),
                        "--manifest",
                        str(path),
                        "--output",
                        str(output),
                    ],
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                )
            row.update(returncode=run.returncode, log_sha256=digest(log))
            try:
                if run.returncode not in (0, 2) or not output.is_file():
                    raise ValueError("Case assessor failed; inspect its retained log")
                report = json.loads(output.read_text())
                if (
                    report["case"] != case
                    or report["platform"] != platform
                    or report["manifest_sha256"] != manifest_sha
                    or digest(path) != manifest_sha
                ):
                    raise ValueError(
                        "Case identity or manifest changed during assessment"
                    )
                bindings = report["evidence_sha256"]
                manifest = json.loads(path.read_text())
                for field, expected in (("matrix", matrix_sha), ("policy", policy_sha)):
                    if bindings.get(str(path.parent / manifest[field])) != expected:
                        raise ValueError("Case result uses a different frozen " + field)
                passed = report.get("release_pass") is True
                if run.returncode != (0 if passed else 2):
                    raise ValueError("Case result disagrees with its exit code")
                if not report.get("same_scope", {}).get("verified"):
                    raise ValueError(
                        "Case result is missing full checkpoint scope evidence"
                    )
                if passed:
                    row["native_kernels"] = native_platform(
                        path, manifest, platform, bindings
                    )
                row.update(
                    status="passed" if passed else "failed",
                    release_pass=passed,
                    report=output.name,
                    report_sha256=digest(output),
                    artifact_sha256=report["artifact_sha256"],
                    baseline_artifact_sha256=report["baseline_artifact_sha256"],
                )
            except (OSError, ValueError, KeyError, TypeError) as error:
                row["error"] = str(error)
        result["cases"].append(row)
        print(f"{case} / {platform}: {row['status']}", flush=True)
    if digest(matrix_path) != matrix_sha or digest(policy_path) != policy_sha:
        raise ValueError("Frozen matrix or policy changed during assessment")
    if any(digest(Path(path)) != sha for path, sha in source_hashes.items()):
        raise ValueError("Validator source changed during assessment")
    result["counts"] = {
        status: sum(row["status"] == status for row in result["cases"])
        for status in ("passed", "failed", "error", "missing")
    }
    result["required_hardware_cases"] = len(required)
    result["release_pass"] = result["counts"]["passed"] == len(required)
    (output_dir / "release-matrix-result.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    return result


def main():
    parser = argparse.ArgumentParser(__doc__)
    package = Path(__file__).resolve().parents[1]
    parser.add_argument("--matrix", type=Path, default=package / "release-matrix.json")
    parser.add_argument(
        "--policy", type=Path, default=package / "acceptance-policy.json"
    )
    parser.add_argument("--manifest", type=Path, action="append", default=[])
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    result = assess_matrix(args.matrix, args.policy, args.manifest, args.output_dir)
    print(
        json.dumps(dict(counts=result["counts"], release_pass=result["release_pass"]))
    )
    if not result["release_pass"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
