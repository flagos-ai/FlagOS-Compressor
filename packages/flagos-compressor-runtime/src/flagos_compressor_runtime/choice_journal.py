"""Immutable, artifact-bound recovery of complete choice-scoring records."""

import hashlib
import fcntl
import json
import math
import os
from pathlib import Path


def fingerprint_tokenizer(tokenizer):
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is None:
        raise ValueError(
            "Resumable choice scoring requires a serializable fast tokenizer"
        )
    return hashlib.sha256(backend.to_str().encode()).hexdigest()


def choice_metadata(args, tokenizer_sha256, run_config, execution_profile=None):
    return {
        "schema_version": 1,
        "artifact_sha256": args.artifact_sha256,
        "dataset_sha256": hashlib.sha256(Path(args.dataset).read_bytes()).hexdigest(),
        "tokenizer_sha256": tokenizer_sha256,
        "choice_token_ids": args.choice_token_ids,
        "scoring_method": "choice_logprobs_v1",
        "max_tokens": 1,
        "temperature": 0,
        "seed": 42,
        "concurrency": args.concurrency,
        "run_config": run_config,
        "execution_profile": execution_profile,
    }


def validate_metadata(metadata, *, resumable=False):
    if not isinstance(metadata, dict):
        raise ValueError("Choice journal requires bound scoring metadata")
    for key in ("artifact_sha256", "dataset_sha256", "tokenizer_sha256"):
        value = metadata.get(key)
        if (
            not isinstance(value, str)
            or len(value) != 64
            or any(c not in "0123456789abcdef" for c in value)
        ):
            raise ValueError(f"Choice journal requires a SHA256 identity: {key}")
    if (
        metadata.get("schema_version") != 1
        or metadata.get("scoring_method") != "choice_logprobs_v1"
        or metadata.get("max_tokens") != 1
        or metadata.get("temperature") != 0
        or metadata.get("seed") != 42
        or type(metadata.get("concurrency")) is not int
        or metadata["concurrency"] < 1
    ):
        raise ValueError("Choice journal scoring settings are invalid")
    ids = metadata.get("choice_token_ids", [])
    if (
        not isinstance(ids, list)
        or len(ids) != 4
        or any(type(i) is not int or i < 0 for i in ids)
        or len(set(ids)) != 4
    ):
        raise ValueError("Choice journal needs four distinct answer token IDs")
    if resumable:
        controls = metadata.get("run_config", {})
        required = (
            "hardware",
            "device_ids",
            "tensor_parallel_size",
            "max_model_len",
            "execution_mode",
            "kv_cache_memory_bytes",
        )
        if not isinstance(controls, dict) or any(k not in controls for k in required):
            raise ValueError("Resuming requires frozen hardware/execution controls")
        ids = controls["device_ids"]
        if (
            not isinstance(controls["hardware"], str)
            or not controls["hardware"]
            or not isinstance(controls["execution_mode"], str)
            or not controls["execution_mode"]
            or not isinstance(ids, list)
            or not ids
            or any(type(i) is not int or i < 0 for i in ids)
            or len(set(ids)) != len(ids)
            or any(
                type(controls[k]) is not int or controls[k] < 1
                for k in (
                    "tensor_parallel_size",
                    "max_model_len",
                    "kv_cache_memory_bytes",
                )
            )
            or len(ids) != controls["tensor_parallel_size"]
        ):
            raise ValueError("Frozen hardware/execution controls are invalid")
        profile = metadata.get("execution_profile")
        if not isinstance(profile, dict) or any(
            k not in profile
            for k in (
                "image_digest",
                "vllm_version",
                "fl_wheel_sha256",
                "runtime_wheel_sha256",
                "runtime_overrides",
            )
        ):
            raise ValueError("Resuming requires a verified inference execution profile")
        for key in ("fl_wheel_sha256", "runtime_wheel_sha256"):
            digest = profile[key]
            if (
                not isinstance(digest, str)
                or len(digest) != 64
                or any(c not in "0123456789abcdef" for c in digest)
            ):
                raise ValueError(
                    "Inference profile requires full package SHA256 identities"
                )
        image = profile["image_digest"]
        digest = image.rsplit("sha256:", 1)[-1] if isinstance(image, str) else ""
        if (
            not isinstance(image, str)
            or "sha256:" not in image
            or len(digest) != 64
            or any(c not in "0123456789abcdef" for c in digest)
        ):
            raise ValueError("Inference profile requires a fixed image digest")
        if (
            not isinstance(profile["runtime_overrides"], dict)
            or not isinstance(profile["vllm_version"], str)
            or not profile["vllm_version"]
        ):
            raise ValueError("Inference profile requires runtime version and overrides")


def validate_records(records, dataset):
    """Re-score every stored answer; keep dataset indices global across segments."""
    if (
        not dataset
        or len({r.get("id") for r in dataset}) != len(dataset)
        or any(r.get("id") is None for r in dataset)
    ):
        raise ValueError("Choice dataset requires unique non-null IDs")
    result = {}
    for record in records:
        if not isinstance(record, dict):
            raise ValueError("Choice journal records must be objects")
        index = record.get("index")
        if type(index) is not int or not 0 <= index < len(dataset) or index in result:
            raise ValueError("Duplicate or invalid global choice journal index")
        row = dataset[index]
        if any(record.get(k) != row.get(k) for k in ("id", "prompt", "subject")):
            raise ValueError("Choice journal question differs from the dataset")
        scores = record.get("choice_logprobs", {})
        if (
            not isinstance(scores, dict)
            or set(scores) != set("ABCD")
            or any(
                type(v) not in (int, float) or not math.isfinite(v)
                for v in scores.values()
            )
        ):
            raise ValueError("Choice journal needs four finite raw logprobs")
        predicted = max("ABCD", key=scores.__getitem__)
        if (
            row.get("expected") not in ("A", "B", "C", "D")
            or record.get("predicted_choice") != predicted
            or record.get("correct") is not (predicted == row["expected"])
            or type(record.get("output_tokens")) is not int
            or record["output_tokens"] != 1
            or not isinstance(record.get("text"), str)
        ):
            raise ValueError("Choice journal answer or token usage is inconsistent")
        # Legacy choice scorers did not record prompt usage. It is unnecessary
        # for accuracy, and resumed runs cannot qualify as performance evidence.
        if "input_tokens" in record and (
            type(record["input_tokens"]) is not int or record["input_tokens"] < 1
        ):
            raise ValueError("Choice journal prompt token usage is invalid")
        for metric in ("elapsed_s", "ttft_s"):
            value = record.get(metric)
            if (
                type(value) not in (int, float)
                or not math.isfinite(value)
                or value <= 0
            ):
                raise ValueError("Choice journal request timing is invalid")
        if record["ttft_s"] > record["elapsed_s"]:
            raise ValueError("Choice journal first token occurs after completion")
        result[index] = {k: v for k, v in record.items() if k != "index"}
    return result


def lock_journal(stream):
    try:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        raise ValueError(
            "Stop the journal producer before sealing or resuming"
        ) from error


def sealed_bytes(journal):
    with Path(journal).open("rb") as stream:
        lock_journal(stream)
        before = Path(journal).stat()
        raw = stream.read()
        after = Path(journal).stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise ValueError("Stop the journal producer before sealing")
    return raw


def seal_journal(journal, metadata, dataset, output):
    """Seal a stopped journal without modifying or silently repairing it."""
    journal, output = Path(journal).resolve(), Path(output).resolve()
    validate_metadata(metadata, resumable=True)
    data = Path(dataset).read_bytes()
    if hashlib.sha256(data).hexdigest() != metadata["dataset_sha256"]:
        raise ValueError("Journal metadata belongs to a different dataset")
    raw = sealed_bytes(journal)
    rows = [json.loads(line) for line in data.splitlines() if line.strip()]
    records = [json.loads(line) for line in raw.splitlines() if line.strip()]
    validated = validate_records(records, rows)
    result = {
        "schema_version": 1,
        "metadata": metadata,
        "journal": os.path.relpath(journal, output.parent),
        "journal_sha256": hashlib.sha256(raw).hexdigest(),
        "journal_bytes": len(raw),
        "scored_samples": len(validated),
    }
    with output.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    return result


def load_resume(manifests, metadata, dataset):
    validate_metadata(metadata, resumable=True)
    samples, provenance = {}, []
    for path in manifests:
        path = Path(path).resolve()
        manifest_raw = path.read_bytes()
        manifest = json.loads(manifest_raw)
        if manifest.get("schema_version") != 1 or manifest.get("metadata") != metadata:
            raise ValueError(
                "Resume model, tokenizer, dataset or execution metadata differ"
            )
        journal = path.parent / manifest["journal"]
        raw = sealed_bytes(journal)
        if len(raw) != manifest.get("journal_bytes") or hashlib.sha256(
            raw
        ).hexdigest() != manifest.get("journal_sha256"):
            raise ValueError("Sealed choice journal changed; preserve it and review")
        restored = validate_records(
            [json.loads(line) for line in raw.splitlines() if line.strip()], dataset
        )
        if len(restored) != manifest.get("scored_samples"):
            raise ValueError("Sealed journal sample count differs")
        if set(restored) & set(samples):
            raise ValueError("Resume segments contain duplicate questions")
        samples.update(restored)
        provenance.append(
            {
                "manifest": str(path),
                "manifest_sha256": hashlib.sha256(manifest_raw).hexdigest(),
                "journal_sha256": manifest["journal_sha256"],
                "scored_samples": len(restored),
            }
        )
    return samples, provenance
