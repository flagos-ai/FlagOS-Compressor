import io
import json
from pathlib import Path
import threading
from types import SimpleNamespace

import pytest

from flagos_compressor_runtime.cli import benchmark


def args_for(tmp_path):
    dataset = tmp_path / "data.jsonl"
    # U+2028 is legal inside a JSON string and must not split the input row.
    rows = [{"id": str(i), "prompt": f"Question\u2028{i}", "expected": "A",
             "answer_type": "multiple_choice"} for i in range(4)]
    dataset.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    return SimpleNamespace(dataset=str(dataset), model="candidate", artifact_sha256="identity",
                           concurrency=2, samples_output=str(tmp_path / "samples.jsonl"),
                           url="http://localhost:1", max_tokens=8, timeout=10)


def test_concurrent_evaluation_preserves_order_grading_and_streamed_evidence(tmp_path, monkeypatch):
    args = args_for(tmp_path)
    barrier = threading.Barrier(2)

    def response(request, timeout):
        row = json.loads(request.data)
        barrier.wait(timeout=10)  # Two simultaneous calls are required to proceed.
        choice = "A" if row["prompt"].endswith(("0", "2")) else "B"
        event = {"choices": [{"text": choice}], "usage": {"completion_tokens": 1}}
        return io.BytesIO(("data: " + json.dumps(event) + "\n\ndata: [DONE]\n").encode())

    monkeypatch.setattr("urllib.request.urlopen", response)
    result = benchmark(args)
    assert result["serving_ok"] and result["accuracy"] == .5
    assert result["scored_samples"] == 4
    assert [sample["id"] for sample in result["samples"]] == ["0", "1", "2", "3"]
    assert result["output_tokens_per_second"] == 4 / result["wall_elapsed_s"]
    for metric in ("ttft_s", "latency_s"):
        assert result["p95_" + metric] >= result["p50_" + metric] > 0
    journal = [json.loads(line) for line in Path(args.samples_output).read_bytes().splitlines()]
    assert sorted(row["index"] for row in journal) == list(range(4))
    assert {row["text"] for row in journal} == {"A", "B"}


def test_failed_stream_never_returns_a_success_report(tmp_path, monkeypatch):
    args = args_for(tmp_path)
    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **kw: io.BytesIO(b"data: [DONE]\n"))
    with pytest.raises(ValueError, match="empty text"):
        benchmark(args)


@pytest.mark.parametrize("generated", ["unrelated", ""])
def test_choice_scoring_uses_all_four_logits_and_keeps_raw_response(tmp_path, monkeypatch, generated):
    args = args_for(tmp_path)
    args.choice_token_ids = [357, 417, 351, 414]
    args.max_tokens = 1

    def response(request, timeout):
        payload = json.loads(request.data)
        assert payload["logprob_token_ids"] == args.choice_token_ids
        assert payload["logprobs"] == 4 and payload["return_tokens_as_token_ids"]
        assert "allowed_token_ids" not in payload  # Unmodified model distribution.
        event = {"choices": [{"text": generated, "logprobs": {"top_logprobs": [
            {"token_id:357": -1., "token_id:417": -2., "token_id:351": -3., "token_id:414": -4.}
        ]}}], "usage": {"completion_tokens": 1}}
        return io.BytesIO(("data: " + json.dumps(event) + "\n\ndata: [DONE]\n").encode())

    monkeypatch.setattr("urllib.request.urlopen", response)
    result = benchmark(args)
    assert result["accuracy"] == 1.
    assert result["scoring_method"] == "choice_logprobs_v1"
    assert all(s["text"] == generated and s["predicted_choice"] == "A"
               and len(s["choice_logprobs"]) == 4 for s in result["samples"])


@pytest.mark.parametrize("scores", [
    {"token_id:357": -1.},
    {"token_id:357": -1., "token_id:417": float("nan"), "token_id:351": -3., "token_id:414": -4.},
])
def test_choice_scoring_rejects_missing_or_invalid_scores(tmp_path, monkeypatch, scores):
    args = args_for(tmp_path)
    args.choice_token_ids = [357, 417, 351, 414]
    args.max_tokens = 1
    event = {"choices": [{"text": "A", "logprobs": {"top_logprobs": [scores]}}],
             "usage": {"completion_tokens": 1}}
    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **kw: io.BytesIO(
        ("data: " + json.dumps(event) + "\n\ndata: [DONE]\n").encode()))
    with pytest.raises(ValueError, match="choice logprobs"):
        benchmark(args)


@pytest.mark.parametrize("tp", [0, 2])
def test_evaluate_records_positive_tp_for_native_assessment(monkeypatch, capsys, tp):
    from flagos_compressor_runtime import cli

    monkeypatch.setattr(cli, "benchmark", lambda args: {"serving_ok": True})
    monkeypatch.setattr(
        "sys.argv",
        [
            "runtime",
            "evaluate",
            "--url",
            "http://localhost:1",
            "--model",
            "model",
            "--artifact-sha256",
            "identity",
            "--dataset",
            "data.jsonl",
            "--tensor-parallel-size",
            str(tp),
        ],
    )
    if tp == 0:
        with pytest.raises(SystemExit) as error:
            cli.main()
        assert error.value.code == 2
        assert "must be positive" in capsys.readouterr().err
    else:
        cli.main()
        assert (
            json.loads(capsys.readouterr().out)["run_config"]["tensor_parallel_size"]
            == tp
        )
