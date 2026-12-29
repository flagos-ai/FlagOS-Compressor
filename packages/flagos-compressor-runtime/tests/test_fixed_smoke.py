import importlib.util
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import threading

import pytest

spec = importlib.util.spec_from_file_location(
    "fixed_smoke", Path(__file__).parents[1] / "scripts/run_smoke.py"
)
smoke = importlib.util.module_from_spec(spec)
spec.loader.exec_module(smoke)


def test_warning_about_future_triton_error_is_not_a_runtime_failure():
    warning = (
        "/opt/flagtree/triton/spec/ascend/language/semantic.py:1720: "
        "UserWarning: tl.where with a non-boolean condition is deprecated "
        "and will error out in a future triton release. Got int8"
    )
    assert smoke.server_log_errors(warning) == []
    errors = [
        "(EngineCore pid=92) ERROR 11-30 10:58:33 [core.py:1512] Worker failed",
        "Traceback (most recent call last):",
        "RuntimeError: out of memory",
        "NCCL error: unhandled cuda error",
        "CRITICAL: service crashed",
    ]
    assert smoke.server_log_errors(warning + "\n" + "\n".join(errors)) == errors


def response(prompt=10, completion=16):
    return dict(
        choices=[dict(index=0, text="test output", finish_reason="length")],
        usage=dict(
            prompt_tokens=prompt,
            completion_tokens=completion,
            total_tokens=prompt + completion,
        ),
    )


@pytest.mark.parametrize(
    "case,reply",
    [
        ("S3", response(completion=15)),
        ("S4", response(prompt=1024)),
        ("S1", {"error": "server failed"}),
        (
            "S2",
            dict(response(), choices=[dict(index=0, text="", finish_reason="stop")]),
        ),
    ],
)
def test_nonempty_short_decode_and_long_input_failures(case, reply):
    request = dict(smoke.cases([1] * 2048))[case]
    with pytest.raises(ValueError):
        smoke.validate_response(case, request, reply)


def test_fixed_suite_issues_all_requests_with_four_in_flight(tmp_path):
    received = []
    round_barrier = threading.Barrier(4)
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            with lock:
                received.append(body)
                index = len(received)
            # A serial implementation cannot pass this server barrier.
            if index > 4:
                round_barrier.wait(timeout=10)
            raw = json.dumps(
                response(
                    prompt=2048 if isinstance(body["prompt"], list) else 10,
                    completion=body["max_tokens"],
                )
            ).encode()
            self.send_response(200)
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    try:
        rows = smoke.run_requests(
            f"http://127.0.0.1:{server.server_port}",
            "candidate",
            {"cases": smoke.cases([1] * 2048)},
            tmp_path,
            15,
        )
    finally:
        server.shutdown()
        server.server_close()
        worker.join()
    assert len(rows) == len(received) == 12
    assert all(r["passed"] for r in rows)
    assert len(list(tmp_path.glob("*-response.bin"))) == 12
    assert all(r["temperature"] == 0 and r["seed"] == 42 for r in received)


def audit_fixture():
    artifact = dict(
        artifact_sha256="correct",
        modules=[
            dict(name="layer.experts.0.gate_proj", bits=4),
            dict(name="layer.attn", bits=8),
        ],
    )
    events = [dict(event="artifact", artifact_sha256="correct", pid=10, time=200)]
    for pid in (11, 12):
        for module in artifact["modules"]:
            common = dict(
                pid=pid,
                time=200,
                module=module["name"],
                bits=module["bits"],
                kernel="npu_weight_quant_batchmatmul",
            )
            events.append(
                dict(
                    common,
                    event="loaded",
                    resident_bytes=256,
                    float_weight_resident=False,
                    source_modules=[module["name"]],
                )
            )
            events.append(dict(common, event="executed"))
    return artifact, events


def verify(events, artifact, **extra):
    return smoke.native_audit(
        events,
        artifact,
        "npu",
        2,
        10,
        check_pid=lambda p: dict(pid=p, start_epoch=100),
        is_descendant=extra.pop("is_descendant", lambda p, a: True),
        **extra,
    )


def test_mixed_audit_requires_actual_both_width_paths():
    artifact, events = audit_fixture()
    result = verify(events, artifact)
    assert result["bits"] == [4, 8]
    assert result["moe_runtime_modules"] == 2
    assert result["all_experts_execution_proven"] is False
    events = [e for e in events if not (e["event"] == "executed" and e["bits"] == 8)]
    with pytest.raises(ValueError, match="Incomplete native"):
        verify(events, artifact)


@pytest.mark.parametrize(
    "fault",
    [
        "identity",
        "pid_reused",
        "foreign_process",
        "float",
        "kernel",
        "wrong_bits",
        "missing_source",
        "missing_rank",
    ],
)
def test_rejects_unbound_or_incomplete_native_evidence(fault):
    artifact, events = audit_fixture()
    extra = {}
    if fault == "identity":
        events[0]["artifact_sha256"] = "other"
    elif fault == "pid_reused":
        events[1]["time"] = 50
    elif fault == "foreign_process":
        extra["is_descendant"] = lambda p, a: p != 12
    elif fault == "float":
        events[1]["float_weight_resident"] = True
    elif fault == "kernel":
        events[1]["kernel"] = "torch_matmul"
    elif fault == "wrong_bits":
        events[1]["bits"] = 8
    elif fault == "missing_source":
        events[1]["source_modules"] = []
    elif fault == "missing_rank":
        events = [e for e in events if e["pid"] != 12]
    with pytest.raises(ValueError):
        verify(events, artifact, **extra)


def test_pre_request_audit_allows_loading_before_execution_only():
    artifact, events = audit_fixture()
    events = [e for e in events if e["event"] != "executed"]
    result = verify(events, artifact, require_execution=False)
    assert result["loaded_runtime_modules"] == 4
    assert result["executed_runtime_modules"] == 0
    with pytest.raises(ValueError, match="Incomplete native"):
        verify(events, artifact)


def test_archived_smoke_reassessment_recognizes_the_current_runner(monkeypatch):
    runner = Path(smoke.__file__)
    monkeypatch.syspath_prepend(str(runner.parent))
    import reassess_smoke_log

    assert smoke.sha(runner) in reassess_smoke_log.CORRECTED_RUNNERS
