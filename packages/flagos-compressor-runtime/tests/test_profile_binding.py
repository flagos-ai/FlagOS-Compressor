import copy
import hashlib
import json
from pathlib import Path

import pytest

from flagos_compressor_runtime.cli import benchmark
from flagos_compressor_runtime.profile_binding import (
    create_choice_profile_binding,
    load_choice_profile_binding,
)
from test_choice_journal import response, setup_case


def write(path, value):
    path.write_text(json.dumps(value) + "\n")
    return path


def binding_fixture(tmp_path, monkeypatch):
    args, _ = setup_case(tmp_path)
    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **kw: response())
    report = benchmark(args)
    report.update(
        run_config=args.choice_metadata["run_config"], performance_qualified=False
    )
    metadata = args.choice_metadata
    profile = metadata["execution_profile"]
    observation = dict(
        observed_at_utc="2026-11-27T01:00:00+00:00",
        container="fixture",
        execution_profile=profile,
        run_config=metadata["run_config"],
        journal=str(args.samples_output),
        server=dict(
            host_pid=11,
            start_ticks=123,
            argv=[
                "vllm",
                "serve",
                "fixture-model",
                "--served-model-name",
                args.model,
                "--port",
                "1",
                "--tensor-parallel-size",
                "2",
                "--max-model-len",
                "4096",
                "--kv-cache-memory-bytes",
                "4294967296",
                "--enforce-eager",
            ],
        ),
        evaluator=dict(
            host_pid=12,
            start_ticks=456,
            argv=[
                "python",
                "evaluate_choices.py",
                "--url",
                "http://127.0.0.1:1",
                "--model",
                args.model,
                "--artifact-sha256",
                args.artifact_sha256,
                "--samples-output",
                str(args.samples_output),
                "--concurrency",
                "1",
                "--dataset",
                str(args.dataset),
                "--output",
                str(tmp_path / "report.json"),
            ],
        ),
        evaluator_source_sha256="1" * 64,
        legacy_scoring_source=dict(
            sha256="2" * 64,
            request_function_ast_sha256="3" * 64,
            choice_scoring_matches_resume_candidate=True,
        ),
        package_verification={
            "image_digest": profile["image_digest"],
            "vllm_version": profile["vllm_version"],
            "vllm-plugin-fl": dict(
                wheel_sha256=profile["fl_wheel_sha256"], verified_files=336
            ),
            "flagos-compressor-runtime": dict(
                wheel_sha256=profile["runtime_wheel_sha256"], verified_files=12
            ),
        },
    )
    paths = dict(
        report=write(tmp_path / "report.json", report),
        metadata=write(tmp_path / "metadata.json", metadata),
        observation=write(tmp_path / "observation.json", observation),
        journal=Path(args.samples_output),
        dataset=Path(args.dataset),
        output=tmp_path / "binding.json",
    )
    return paths


def test_complete_binding_preserves_all_raw_inputs_and_records_provenance(
    tmp_path, monkeypatch
):
    paths = binding_fixture(tmp_path, monkeypatch)
    original = {k: p.read_bytes() for k, p in paths.items() if k != "output"}
    create_choice_profile_binding(**paths)
    hashes = {}
    bound = load_choice_profile_binding(paths["report"], paths["output"], hashes)
    assert (
        bound["execution_profile"]
        == json.loads(original["metadata"])["execution_profile"]
    )
    assert bound["samples"] == json.loads(original["report"])["samples"]
    assert {str(p) for p in paths.values()} == set(hashes)
    for key, raw in original.items():
        assert paths[key].read_bytes() == raw
        assert hashes[str(paths[key])] == hashlib.sha256(raw).hexdigest()
    with pytest.raises(FileExistsError):
        create_choice_profile_binding(**paths)


@pytest.mark.parametrize(
    "changed", ["report", "metadata", "observation", "journal", "dataset"]
)
def test_binding_rejects_modified_evidence_files(tmp_path, monkeypatch, changed):
    paths = binding_fixture(tmp_path, monkeypatch)
    create_choice_profile_binding(**paths)
    with paths[changed].open("a") as stream:
        stream.write("\n")
    with pytest.raises(ValueError, match="evidence changed"):
        load_choice_profile_binding(paths["report"], paths["output"])


@pytest.mark.parametrize(
    "defect",
    [
        "different_score",
        "incomplete",
        "artifact",
        "dataset",
        "existing_profile",
        "server",
        "package",
        "source",
        "profile",
        "resumed",
        "process",
        "tp",
    ],
)
def test_unbound_or_incompatible_evidence_cannot_create_a_binding(
    tmp_path, monkeypatch, defect
):
    paths = binding_fixture(tmp_path, monkeypatch)
    report = json.loads(paths["report"].read_text())
    observation = json.loads(paths["observation"].read_text())
    if defect == "different_score":
        report["samples"][0]["choice_logprobs"]["B"] -= 1
    elif defect == "incomplete":
        raw = paths["journal"].read_bytes().splitlines(keepends=True)
        paths["journal"].write_bytes(b"".join(raw[:-1]))
    elif defect in ("artifact", "dataset"):
        report[defect + "_sha256"] = "f" * 64
    elif defect == "existing_profile":
        report["execution_profile"] = copy.deepcopy(observation["execution_profile"])
        report["execution_profile"]["runtime_wheel_sha256"] = "f" * 64
    elif defect == "server":
        observation["server"]["argv"][
            observation["server"]["argv"].index("--port") + 1
        ] = "2"
    elif defect == "package":
        observation["package_verification"]["vllm-plugin-fl"]["verified_files"] = 335
    elif defect == "source":
        observation["legacy_scoring_source"][
            "choice_scoring_matches_resume_candidate"
        ] = False
    elif defect == "profile":
        observation["execution_profile"]["runtime_overrides"]["npu_fast_gdn"] = True
    elif defect == "resumed":
        report["resumed_samples"] = 1
    elif defect == "process":
        observation["evaluator"]["start_ticks"] = None
    else:
        observation["server"]["argv"][
            observation["server"]["argv"].index("--tensor-parallel-size") + 1
        ] = "4"
    write(paths["report"], report)
    write(paths["observation"], observation)
    with pytest.raises(ValueError):
        create_choice_profile_binding(**paths)
    assert not paths["output"].exists()


def test_binding_cannot_be_reused_for_another_report_path(tmp_path, monkeypatch):
    paths = binding_fixture(tmp_path, monkeypatch)
    create_choice_profile_binding(**paths)
    other = tmp_path / "another-report.json"
    other.write_bytes(paths["report"].read_bytes())
    with pytest.raises(ValueError, match="another report path"):
        load_choice_profile_binding(other, paths["output"])


@pytest.mark.parametrize("defect", [None, "changed_journal", "wrong_environment"])
def test_case_assessor_consumes_bindings_and_hashes_all_original_evidence(
    tmp_path, monkeypatch, defect
):
    from test_release_matrix import fixture, run

    manifests = fixture(tmp_path)
    # Give the small matrix fixture full artifact identities, as real reports do.
    identities = {"baseline": "a" * 64, "candidate": "b" * 64}

    def identify(value):
        if isinstance(value, dict):
            return {
                k: (
                    identities.get(v, v)
                    if k in ("artifact_sha256", "baseline_artifact_sha256")
                    else identify(v)
                )
                for k, v in value.items()
            }
        if isinstance(value, list):
            return [identify(v) for v in value]
        return value

    for path in tmp_path.rglob("*.json"):
        write(path, identify(json.loads(path.read_text())))
    for path in tmp_path.rglob("runtime-*.jsonl"):
        path.write_text(
            "".join(
                json.dumps(identify(json.loads(line))) + "\n"
                for line in path.read_text().splitlines()
            )
        )

    template = tmp_path / "template"
    template.mkdir()
    example = binding_fixture(template, monkeypatch)
    original_observation = json.loads(example["observation"].read_text())
    original_metadata = json.loads(example["metadata"].read_text())
    manifest = json.loads(manifests[0].read_text())
    bindings, originals = {}, {}
    for role in ("baseline", "candidate"):
        path = tmp_path / manifest[role + "_accuracy"]
        report = json.loads(path.read_text())
        report.update(schema_version=1, model=role, performance_qualified=False)
        for sample in report["samples"]:
            sample.update(output_tokens=1, text="A", ttft_s=0.1, elapsed_s=1.0)
        write(path, report)
        journal = tmp_path / (role + "-scores.jsonl")
        journal.write_text(
            "".join(
                json.dumps(dict(index=i, **s)) + "\n"
                for i, s in enumerate(report["samples"])
            )
        )
        metadata = copy.deepcopy(original_metadata)
        for k in metadata:
            if k not in ("execution_profile", "tokenizer_sha256"):
                metadata[k] = report[k]
        metadata["execution_profile"][
            "fl_wheel_sha256"
        ] = "2d6f54d5fe08fb1c641f5615a478ab8ba7bf9e6d6b84dfe1cef594af340aa1b3"
        if defect == "wrong_environment":
            metadata["execution_profile"]["fl_wheel_sha256"] = "f" * 64
        observation = copy.deepcopy(original_observation)
        observation.update(
            execution_profile=metadata["execution_profile"],
            run_config=metadata["run_config"],
            journal=str(journal),
        )

        def option(argv, name, value):
            argv[argv.index(name) + 1] = str(value)

        for which in ("server", "evaluator"):
            argv = observation[which]["argv"]
            option(
                argv, "--served-model-name" if which == "server" else "--model", role
            )
        option(
            observation["server"]["argv"],
            "--kv-cache-memory-bytes",
            metadata["run_config"]["kv_cache_memory_bytes"],
        )
        for key, value in {
            "--output": path,
            "--dataset": tmp_path / "dataset.jsonl",
            "--artifact-sha256": report["artifact_sha256"],
            "--samples-output": journal,
            "--concurrency": metadata["concurrency"],
        }.items():
            option(observation["evaluator"]["argv"], key, value)
        observation["package_verification"]["vllm-plugin-fl"]["wheel_sha256"] = (
            metadata["execution_profile"]["fl_wheel_sha256"]
        )
        create_choice_profile_binding(
            report=path,
            metadata=write(tmp_path / (role + "-metadata.json"), metadata),
            observation=write(tmp_path / (role + "-observation.json"), observation),
            journal=journal,
            dataset=tmp_path / "dataset.jsonl",
            output=tmp_path / (role + "-binding.json"),
        )
        bindings[role] = role + "-binding.json"
        originals[str(path)] = path.read_bytes()
        for pair in manifest["performance"]:
            perf_path = tmp_path / pair[role]
            performance = json.loads(perf_path.read_text())
            performance["execution_profile"] = metadata["execution_profile"]
            write(perf_path, performance)
    manifest["accuracy_profile_bindings"] = bindings
    write(manifests[0], manifest)
    if defect == "changed_journal":
        with (tmp_path / "candidate-scores.jsonl").open("a") as stream:
            stream.write("\n")
    result = run(tmp_path, manifests[:1])
    assert result["counts"] == dict(
        passed=int(defect is None), failed=0, error=int(defect is not None), missing=1
    )
    if defect is None:
        case = json.loads((tmp_path / "result/case-00.json").read_text())
        for role in ("baseline", "candidate"):
            for suffix in (
                "binding.json",
                "metadata.json",
                "observation.json",
                "scores.jsonl",
                "accuracy.json",
            ):
                p = tmp_path / (role + "-" + suffix)
                assert (
                    case["evidence_sha256"][str(p)]
                    == hashlib.sha256(p.read_bytes()).hexdigest()
                )
    for path, raw in originals.items():
        assert Path(path).read_bytes() == raw
