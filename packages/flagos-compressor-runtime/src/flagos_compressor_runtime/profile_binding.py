"""Bind completed legacy choice reports to contemporaneous serving observations.

The binding is separate evidence. Raw reports, journals and observations are
never rewritten, and a profile cannot be attached without matching every score.
"""

import hashlib
import json
import os
from pathlib import Path
from urllib.parse import urlsplit

from .choice_journal import sealed_bytes, validate_metadata, validate_records
from .execution_profile import report_execution_profile, validate_execution_profile


def _option(argv, name, default=None):
    if not isinstance(argv, list) or any(not isinstance(x, str) for x in argv):
        raise ValueError("Serving observation requires recorded argument lists")
    if argv.count(name) > 1:
        raise ValueError("Ambiguous observed option: " + name)
    if name not in argv:
        return default
    index = argv.index(name) + 1
    if index >= len(argv):
        raise ValueError("Missing observed option value: " + name)
    return argv[index]


def _sha(value):
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(c in "0123456789abcdef" for c in value)
    )


def validate_observation(observation, metadata, report):
    """Check a recorded live process/package capture, without inventing history."""
    profile = validate_execution_profile(metadata["execution_profile"])
    if (
        observation.get("execution_profile") != metadata["execution_profile"]
        or observation.get("run_config") != metadata["run_config"]
    ):
        raise ValueError("Serving observation and metadata disagree")
    if not observation.get("observed_at_utc") or not observation.get("container"):
        raise ValueError("Binding requires a contemporaneous serving observation")
    for role in ("server", "evaluator"):
        process = observation.get(role, {})
        if any(
            type(process.get(k)) is not int or process[k] < 1
            for k in ("host_pid", "start_ticks")
        ):
            raise ValueError("Observation requires recorded process identities")
    server = observation["server"]["argv"]
    client = observation["evaluator"]["argv"]
    if _option(server, "--served-model-name") != report.get("model") or _option(
        client, "--model"
    ) != report.get("model"):
        raise ValueError("Observed server/client model differs from the report")
    url = urlsplit(_option(client, "--url", ""))
    if url.hostname not in ("localhost", "127.0.0.1", "::1") or str(
        url.port
    ) != _option(server, "--port"):
        raise ValueError(
            "Observed evaluator does not address the recorded local server"
        )
    if (
        _option(client, "--artifact-sha256") != metadata["artifact_sha256"]
        or int(_option(client, "--concurrency", "4")) != metadata["concurrency"]
    ):
        raise ValueError("Observed evaluator identity or concurrency differs")
    if _option(client, "--samples-output") != observation.get("journal"):
        raise ValueError("Observation refers to another score journal")
    controls = metadata["run_config"]
    for option, field in (
        ("--tensor-parallel-size", "tensor_parallel_size"),
        ("--max-model-len", "max_model_len"),
        ("--kv-cache-memory-bytes", "kv_cache_memory_bytes"),
    ):
        if int(_option(server, option, "0")) != controls[field]:
            raise ValueError("Observed serving controls differ: " + field)
    if controls["execution_mode"] != "eager" or "--enforce-eager" not in server:
        raise ValueError(
            "Legacy binding currently requires the recorded eager executor"
        )
    if profile["runtime_overrides"].get("quantization") != _option(
        server, "--quantization"
    ):
        raise ValueError("Observed quantization differs from the execution profile")
    packages = observation.get("package_verification", {})
    for package, field, count in (
        ("vllm-plugin-fl", "fl_wheel_sha256", 336),
        ("flagos-compressor-runtime", "runtime_wheel_sha256", None),
    ):
        verified = packages.get(package, {})
        n = verified.get("verified_files")
        if (
            verified.get("wheel_sha256") != profile[field]
            or type(n) is not int
            or n < 1
            or count is not None
            and n != count
        ):
            raise ValueError(
                "Observation lacks matching verified package bytes: " + package
            )
    if any(packages.get(k) != profile[k] for k in ("image_digest", "vllm_version")):
        raise ValueError("Observed serving image/version differs")
    source = observation.get("legacy_scoring_source", {})
    if (
        not _sha(observation.get("evaluator_source_sha256"))
        or not _sha(source.get("sha256"))
        or not _sha(source.get("request_function_ast_sha256"))
        or source.get("choice_scoring_matches_resume_candidate") is not True
    ):
        raise ValueError("Legacy scoring source was not verified in the observation")


def validate_choice_binding(report, metadata, observation, journal, dataset):
    validate_metadata(metadata, resumable=True)
    validate_observation(observation, metadata, report)
    dataset_sha = hashlib.sha256(dataset).hexdigest()
    if dataset_sha != metadata["dataset_sha256"]:
        raise ValueError("Profile binding dataset digest differs")
    for key, value in metadata.items():
        if (
            key not in ("execution_profile", "tokenizer_sha256")
            and report.get(key) != value
        ):
            raise ValueError("Profile binding report metadata differs: " + key)
    if report.get("resumed_from") or report.get("resumed_samples"):
        raise ValueError("Legacy binding requires one complete observed scoring run")
    rows = [json.loads(line) for line in dataset.splitlines() if line.strip()]
    records = [json.loads(line) for line in journal.splitlines() if line.strip()]
    restored = validate_records(records, rows)
    if len(restored) != len(rows) or report.get("scored_samples") != len(rows):
        raise ValueError(
            "Profile binding requires the complete score journal and report"
        )
    if report.get("samples") != [restored[i] for i in range(len(rows))]:
        raise ValueError(
            "Profile binding report differs from its original score journal"
        )
    profile = validate_execution_profile(metadata["execution_profile"])
    existing = report_execution_profile(report)
    if existing is not None and existing != profile:
        raise ValueError("Existing report execution profile conflicts with the binding")
    return {**report, "execution_profile": profile}


def _validate_recorded_paths(paths, observation):
    # Evidence can move between the container, host and a review directory.
    # Preserve filenames plus content hashes; do not silently bind a different
    # evaluator output or a diagnostic subset under another dataset name.
    argv = observation["evaluator"]["argv"]
    for name, option in (
        ("report", "--output"),
        ("journal", "--samples-output"),
        ("dataset", "--dataset"),
    ):
        recorded = _option(argv, option)
        if not recorded or Path(recorded).name != paths[name].name:
            raise ValueError(
                "Bound file differs from the observed evaluator path: " + name
            )


def load_choice_profile_binding(report_path, binding_path, evidence_sha256=None):
    """Return an in-memory profiled report after checking the complete hash chain."""
    report_path, binding_path = (
        Path(report_path).resolve(),
        Path(binding_path).resolve(),
    )
    hashes = evidence_sha256 if evidence_sha256 is not None else {}
    raw_binding = binding_path.read_bytes()
    hashes[str(binding_path)] = hashlib.sha256(raw_binding).hexdigest()
    binding = json.loads(raw_binding)
    if (
        binding.get("schema_version") != 1
        or binding.get("kind") != "completed_choice_execution_profile"
    ):
        raise ValueError("Unknown choice execution profile binding")
    contents, paths = {}, {}
    for name in ("report", "metadata", "observation", "journal", "dataset"):
        reference = binding.get(name, {})
        if not isinstance(reference.get("path"), str) or not _sha(
            reference.get("sha256")
        ):
            raise ValueError(
                "Profile binding requires file paths and SHA256 identities"
            )
        path = (binding_path.parent / reference["path"]).resolve()
        paths[name] = path
        if name == "report" and path != report_path:
            raise ValueError("Profile binding belongs to another report path")
        raw = path.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        if sha != reference["sha256"]:
            raise ValueError("Bound execution profile evidence changed: " + name)
        hashes[str(path)] = sha
        contents[name] = raw
    _validate_recorded_paths(paths, json.loads(contents["observation"]))
    return validate_choice_binding(
        *(json.loads(contents[k]) for k in ("report", "metadata", "observation")),
        contents["journal"],
        contents["dataset"],
    )


def create_choice_profile_binding(
    *, report, metadata, observation, journal, dataset, output
):
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    paths = {
        k: Path(v).resolve()
        for k, v in dict(
            report=report,
            metadata=metadata,
            observation=observation,
            journal=journal,
            dataset=dataset,
        ).items()
    }
    raw = {
        k: sealed_bytes(p) if k == "journal" else p.read_bytes()
        for k, p in paths.items()
    }
    _validate_recorded_paths(paths, json.loads(raw["observation"]))
    validate_choice_binding(
        *(json.loads(raw[k]) for k in ("report", "metadata", "observation")),
        raw["journal"],
        raw["dataset"],
    )
    # Read-only on all inputs; retain the exact on-disk bytes and references.
    if any(p.read_bytes() != raw[k] for k, p in paths.items()):
        raise ValueError("Profile binding inputs changed during validation")
    result = dict(schema_version=1, kind="completed_choice_execution_profile")
    result.update(
        {
            k: dict(
                path=os.path.relpath(p, output.parent),
                sha256=hashlib.sha256(raw[k]).hexdigest(),
            )
            for k, p in paths.items()
        }
    )
    with output.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    return result
