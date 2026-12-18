"""Recovery must retain original logits and reject incompatible or partial evidence."""

import copy
import hashlib
import io
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from flagos_compressor_runtime.choice_journal import (
    choice_metadata,
    load_resume,
    lock_journal,
    seal_journal,
    validate_metadata,
    validate_records,
)
from flagos_compressor_runtime.cli import benchmark
from flagos_compressor_runtime.release import validate_accuracy


def setup_case(tmp_path):
    rows = [
        dict(
            id=f"subject/{i}",
            subject="subject",
            prompt=f"Question\u2028{i}",
            answer_type="multiple_choice",
            expected="A",
        )
        for i in range(4)
    ]
    path = tmp_path / "dataset.jsonl"
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    args = SimpleNamespace(
        dataset=str(path),
        model="candidate",
        artifact_sha256="a" * 64,
        concurrency=1,
        samples_output=str(tmp_path / "first.jsonl"),
        url="http://localhost:1",
        max_tokens=1,
        timeout=10,
        choice_token_ids=[1, 2, 3, 4],
    )
    controls = dict(
        hardware="Ascend 910C",
        device_ids=[2, 3],
        tensor_parallel_size=2,
        max_model_len=4096,
        execution_mode="eager",
        kv_cache_memory_bytes=4294967296,
    )
    profile = dict(
        image_digest="sha256:" + "b" * 64,
        vllm_version="0.32.0+empty",
        fl_wheel_sha256="c" * 64,
        runtime_wheel_sha256="d" * 64,
        runtime_overrides={"npu_fast_gdn": False, "npu_grouped_moe": False},
    )
    args.choice_metadata = choice_metadata(args, "e" * 64, controls, profile)
    return args, rows


def response():
    event = {
        "choices": [
            {
                "text": "unrelated",
                "logprobs": {
                    "top_logprobs": [
                        {
                            "token_id:1": -1.0,
                            "token_id:2": -2.0,
                            "token_id:3": -3.0,
                            "token_id:4": -4.0,
                        }
                    ]
                },
            }
        ],
        "usage": {"completion_tokens": 1, "prompt_tokens": 10},
    }
    return io.BytesIO(("data: " + json.dumps(event) + "\n\ndata: [DONE]\n").encode())


def interrupt_after(args, count, monkeypatch):
    requests = []

    def request(req, timeout):
        prompt = json.loads(req.data)["prompt"]
        requests.append(prompt)
        if len(requests) > count:
            raise TimeoutError("simulated interrupted API")
        return response()

    monkeypatch.setattr("urllib.request.urlopen", request)
    with pytest.raises(TimeoutError):
        benchmark(args)
    return requests


def seal(args, path):
    metadata = json.loads(Path(args.samples_output + ".metadata.json").read_text())
    return seal_journal(args.samples_output, metadata, args.dataset, path)


def test_resume_only_requests_missing_questions_and_preserves_full_accuracy(
    tmp_path, monkeypatch
):
    args, rows = setup_case(tmp_path)
    interrupt_after(args, 2, monkeypatch)
    original = Path(args.samples_output).read_bytes()
    manifest = tmp_path / "sealed.json"
    sealed = seal(args, manifest)
    assert sealed["scored_samples"] == 2
    resumed = copy.deepcopy(args)
    resumed.samples_output = str(tmp_path / "second.jsonl")
    resumed.resume_manifest = [manifest]
    requested = []

    def request(req, timeout):
        requested.append(json.loads(req.data)["prompt"])
        return response()

    monkeypatch.setattr("urllib.request.urlopen", request)
    report = benchmark(resumed)
    assert requested == [r["prompt"] for r in rows[2:]]
    assert Path(args.samples_output).read_bytes() == original
    assert report["resumed_samples"] == 2 and report["new_samples"] == 2
    assert report["performance_qualified"] is False
    assert (
        report["output_tokens_per_second"] is None and report["wall_elapsed_s"] is None
    )
    assert [
        s["index"]
        for s in map(json.loads, Path(resumed.samples_output).read_bytes().splitlines())
    ] == [2, 3]
    assert [s["id"] for s in report["samples"]] == [r["id"] for r in rows]
    sha = hashlib.sha256(Path(args.dataset).read_bytes()).hexdigest()
    assert (
        validate_accuracy(
            report,
            rows,
            sha,
            dict(questions=4, subject_count=1, prepared_dataset_sha256=sha),
        )["correct"]
        == 4
    )


def test_multiple_interrupted_segments_are_joined_without_rescoring(
    tmp_path, monkeypatch
):
    args, rows = setup_case(tmp_path)
    interrupt_after(args, 1, monkeypatch)
    first = tmp_path / "first-seal.json"
    seal(args, first)
    second = copy.deepcopy(args)
    second.samples_output = str(tmp_path / "second.jsonl")
    second.resume_manifest = [first]
    interrupt_after(second, 1, monkeypatch)
    second_seal = tmp_path / "second-seal.json"
    seal(second, second_seal)
    final = copy.deepcopy(second)
    final.samples_output = str(tmp_path / "final.jsonl")
    final.resume_manifest = [first, second_seal]
    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **kw: response())
    report = benchmark(final)
    assert report["scored_samples"] == 4 and report["accuracy"] == 1
    assert report["resumed_samples"] == 2
    assert len(report["resumed_from"]) == 2
    with pytest.raises(ValueError, match="duplicate"):
        load_resume([first, first], args.choice_metadata, rows)


@pytest.mark.parametrize(
    "field",
    [
        "artifact_sha256",
        "dataset_sha256",
        "tokenizer_sha256",
        "choice_token_ids",
        "run_config",
        "execution_profile",
    ],
)
def test_resume_rejects_changed_identity_before_network_or_output(
    tmp_path, monkeypatch, field
):
    args, _ = setup_case(tmp_path)
    interrupt_after(args, 1, monkeypatch)
    manifest = tmp_path / "sealed.json"
    seal(args, manifest)
    resumed = copy.deepcopy(args)
    resumed.samples_output = str(tmp_path / "resume.jsonl")
    resumed.resume_manifest = [manifest]
    if field.endswith("sha256"):
        resumed.choice_metadata[field] = "f" * 64
    elif field == "choice_token_ids":
        resumed.choice_metadata[field] = [5, 6, 7, 8]
    elif field == "run_config":
        resumed.choice_metadata[field]["tensor_parallel_size"] = 1
        resumed.choice_metadata[field]["device_ids"] = [2]
    else:
        resumed.choice_metadata[field]["runtime_overrides"]["npu_fast_gdn"] = True
    monkeypatch.setattr(
        "urllib.request.urlopen",
        lambda *a, **kw: pytest.fail("No API request on incompatible resume"),
    )
    with pytest.raises(ValueError, match="differ"):
        benchmark(resumed)
    assert not Path(resumed.samples_output).exists()


def test_sealed_journal_tampering_and_active_writer_are_rejected(tmp_path, monkeypatch):
    args, rows = setup_case(tmp_path)
    interrupt_after(args, 1, monkeypatch)
    manifest = tmp_path / "sealed.json"
    seal(args, manifest)
    with Path(args.samples_output).open("a") as writer:
        lock_journal(writer)
        with pytest.raises(ValueError, match="Stop the journal producer"):
            load_resume([manifest], args.choice_metadata, rows)
    with Path(args.samples_output).open("a") as writer:
        writer.write("\n")
    with pytest.raises(ValueError, match="changed"):
        load_resume([manifest], args.choice_metadata, rows)


@pytest.mark.parametrize(
    "defect",
    [
        "duplicate",
        "index",
        "prompt",
        "subject",
        "prediction",
        "correct",
        "missing_score",
        "nan",
        "tokens",
        "truncated",
    ],
)
def test_bad_records_cannot_be_sealed(tmp_path, monkeypatch, defect):
    args, rows = setup_case(tmp_path)
    interrupt_after(args, 1, monkeypatch)
    path = Path(args.samples_output)
    records = [json.loads(l) for l in path.read_bytes().splitlines()]
    if defect == "duplicate":
        records.append(copy.deepcopy(records[0]))
    elif defect == "index":
        records[0]["index"] = 1
    elif defect in ("prompt", "subject"):
        records[0][defect] = "changed"
    elif defect == "prediction":
        records[0]["predicted_choice"] = "B"
    elif defect == "correct":
        records[0]["correct"] = False
    elif defect == "missing_score":
        del records[0]["choice_logprobs"]["D"]
    elif defect == "nan":
        records[0]["choice_logprobs"]["D"] = float("nan")
    elif defect == "tokens":
        records[0]["output_tokens"] = 8
    else:
        path.write_bytes(path.read_bytes()[:-10])
        with pytest.raises(ValueError):
            seal(args, tmp_path / "sealed.json")
        return
    path.write_text("".join(json.dumps(record) + "\n" for record in records))
    with pytest.raises(ValueError):
        seal(args, tmp_path / "sealed.json")


def test_unbound_execution_profile_cannot_resume_and_performance_cannot_resume(
    tmp_path, monkeypatch
):
    args, _ = setup_case(tmp_path)
    interrupt_after(args, 1, monkeypatch)
    metadata = copy.deepcopy(args.choice_metadata)
    metadata["execution_profile"] = None
    with pytest.raises(ValueError, match="execution profile"):
        seal_journal(
            args.samples_output, metadata, args.dataset, tmp_path / "invalid.json"
        )
    manifest = tmp_path / "sealed.json"
    seal(args, manifest)
    args.resume_manifest = [manifest]
    args.fixed_output_tokens = True
    with pytest.raises(ValueError, match="performance must be uninterrupted"):
        benchmark(args)


def test_complete_journal_can_rebuild_a_missing_summary_without_requests(
    tmp_path, monkeypatch
):
    args, rows = setup_case(tmp_path)
    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **kw: response())
    original = benchmark(args)
    manifest = tmp_path / "sealed.json"
    seal(args, manifest)
    resumed = copy.deepcopy(args)
    resumed.samples_output = str(tmp_path / "summary-recovery.jsonl")
    resumed.resume_manifest = [manifest]
    monkeypatch.setattr(
        "urllib.request.urlopen",
        lambda *a, **kw: pytest.fail("Complete journal needs no requests"),
    )
    result = benchmark(resumed)
    assert result["samples"] == original["samples"]
    assert result["new_samples"] == 0 and result["resumed_samples"] == 4
    assert Path(resumed.samples_output).read_bytes() == b""


def test_sealed_bundle_can_move_without_changing_identity(tmp_path, monkeypatch):
    import shutil

    args, rows = setup_case(tmp_path)
    interrupt_after(args, 1, monkeypatch)
    manifest = tmp_path / "sealed.json"
    seal(args, manifest)
    moved = tmp_path / "moved"
    moved.mkdir()
    shutil.copy2(manifest, moved / manifest.name)
    shutil.copy2(args.samples_output, moved / Path(args.samples_output).name)
    restored, _ = load_resume([moved / manifest.name], args.choice_metadata, rows)
    assert list(restored) == [0]


@pytest.mark.parametrize(
    "field,value",
    [
        ("device_ids", [2, 2]),
        ("device_ids", [2]),
        ("tensor_parallel_size", None),
        ("max_model_len", 0),
        ("kv_cache_memory_bytes", True),
        ("hardware", ""),
        ("execution_mode", None),
    ],
)
def test_invalid_execution_controls_cannot_bind_a_resume(tmp_path, field, value):
    args, _ = setup_case(tmp_path)
    args.choice_metadata["run_config"][field] = value
    with pytest.raises(ValueError, match="controls are invalid"):
        validate_metadata(args.choice_metadata, resumable=True)


def test_legacy_prompt_usage_is_not_invented_for_accuracy(tmp_path, monkeypatch):
    args, rows = setup_case(tmp_path)
    interrupt_after(args, 2, monkeypatch)
    path = Path(args.samples_output)
    records = [json.loads(line) for line in path.read_bytes().splitlines()]
    for record in records:
        del record["input_tokens"]
    path.write_text("".join(json.dumps(record) + "\n" for record in records))
    manifest = tmp_path / "legacy-seal.json"
    seal(args, manifest)
    args.resume_manifest = [manifest]
    args.samples_output = str(tmp_path / "resumed.jsonl")
    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **kw: response())
    result = benchmark(args)
    assert all("input_tokens" not in sample for sample in result["samples"][:2])
    assert result["resumed_samples"] == 2 and result["new_samples"] == 2
    assert result["performance_qualified"] is False
    sha = hashlib.sha256(Path(args.dataset).read_bytes()).hexdigest()
    assert (
        validate_accuracy(
            result,
            rows,
            sha,
            dict(questions=4, subject_count=1, prepared_dataset_sha256=sha),
        )["correct"]
        == 4
    )
