"""Frozen S1--S5 inference checks. Run in the API's Linux PID namespace.

Prepare one input file per model and reuse its exact bytes on both platforms.
This script uses the standard library except for tokenizer preparation. It does
not alter the installed runtime. Native audit events describe the current
service lifetime (including warmup), not per-request or all-expert coverage.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import re
import threading
import time
import urllib.error
import urllib.request


VERSION = "compressor-fixed-smoke-v1"
CHINESE = "请用一句话介绍北京。"
ENGLISH = "Write one sentence about the ocean."
DECODE = "The capital of France is"
LONG_TEXT = "这是一段用于验证长输入推理的测试文本。"
KERNELS = {
    "npu": {
        "npu_weight_quant_batchmatmul",
        "npu_weight_quant_batchmatmul_per_expert",
        "npu_grouped_matmul_int4",
        "npu_grouped_matmul_int8_k_groups",
    },
    "cuda": {"marlin_gemm", "moe_wna16_marlin_gemm"},
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def server_log_errors(log):
    # Severity labels are uppercase in the pinned runtime. A warning saying
    # something "will error out in a future release" is not an ERROR record.
    failure = re.compile(
        r"Traceback \(most recent|OutOfMemoryError|out of memory|illegal memory|"
        r"illegal access|HCCL.*(?:fail|error)|NCCL.*(?:fail|error)|"
        r"EngineDeadError|unhandled exception",
        re.I,
    )
    severity = re.compile(r"\b(?:ERROR|CRITICAL|FATAL)\b")
    return [
        line
        for line in log.splitlines()
        if failure.search(line) or severity.search(line)
    ]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, separators=(",", ":")).encode()).hexdigest()


def write_new(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def payload(prompt, max_tokens=64, **extra):
    return dict(prompt=prompt, max_tokens=max_tokens, temperature=0, seed=42, **extra)


def cases(ids):
    result = [
        ("S1", payload(CHINESE)),
        ("S2", payload(ENGLISH)),
        ("S3", payload(DECODE, 16, min_tokens=16, ignore_eos=True)),
        ("S4", payload(ids)),
    ]
    for round_id in (1, 2):
        for index, prompt in enumerate((CHINESE, ENGLISH, CHINESE, ENGLISH), 1):
            result.append((f"S5-r{round_id}-{index}", payload(prompt)))
    return result


def tokenizer_files(model):
    names = (
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "vocab.json",
        "merges.txt",
        "tokenizer.model",
        "added_tokens.json",
    )
    return {name: sha(model / name) for name in names if (model / name).is_file()}


def prepare(args):
    from transformers import AutoTokenizer
    from importlib.metadata import version

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    ids = tokenizer.encode(LONG_TEXT * 512, add_special_tokens=False)[:2048]
    require(len(ids) == 2048, "Tokenizer did not produce 2048 input tokens")
    write_new(
        args.output,
        dict(
            version=VERSION,
            model_family=args.family,
            tokenizer_files_sha256=tokenizer_files(args.model_dir),
            transformers_version=version("transformers"),
            long_input=dict(
                text=LONG_TEXT,
                repetitions=512,
                add_special_tokens=False,
                slice=[0, 2048],
                token_ids=ids,
                token_ids_sha256=digest(ids),
            ),
            cases=cases(ids),
        ),
    )


def validate_suite(suite, model_dir):
    require(suite["version"] == VERSION, "Unknown smoke version")
    long = suite["long_input"]
    ids = long["token_ids"]
    require(
        len(ids) == 2048 and all(type(i) is int and i >= 0 for i in ids),
        "Long input must contain exactly 2048 token IDs",
    )
    require(long["token_ids_sha256"] == digest(ids), "Long input digest mismatch")
    require(
        long["text"] == LONG_TEXT
        and long["repetitions"] == 512
        and long["add_special_tokens"] is False
        and long["slice"] == [0, 2048],
        "Unexpected long input generation rule",
    )
    require(suite["cases"] == [list(c) for c in cases(ids)], "Fixed cases changed")
    require(
        suite["tokenizer_files_sha256"] == tokenizer_files(model_dir)
        and suite["tokenizer_files_sha256"],
        "Model tokenizer differs from frozen input",
    )


def process(pid):
    root = Path("/proc") / str(pid)
    fields = (root / "stat").read_text().rsplit(")", 1)[1].split()
    require(fields[0] != "Z", "Service process is a zombie")
    boot = next(
        int(s.split()[1])
        for s in Path("/proc/stat").read_text().splitlines()
        if s.startswith("btime ")
    )
    return dict(
        pid=pid,
        ppid=int(fields[1]),
        start_ticks=int(fields[19]),
        start_epoch=boot + int(fields[19]) / os.sysconf("SC_CLK_TCK"),
        argv=(root / "cmdline").read_bytes().decode().strip("\0").split("\0"),
    )


def descendant(pid, api):
    visited = set()
    while pid > 1 and pid not in visited:
        if pid == api:
            return True
        visited.add(pid)
        pid = process(pid)["ppid"]
    return False


def native_audit(
    events,
    artifact,
    platform,
    tp,
    api_pid,
    check_pid=process,
    is_descendant=descendant,
    require_execution=True,
):
    require(
        {e["artifact_sha256"] for e in events if e["event"] == "artifact"}
        == {artifact["artifact_sha256"]},
        "Wrong or missing audit artifact identity",
    )
    expected = {m["name"]: m["bits"] for m in artifact["modules"]}
    require(
        expected and set(expected.values()) <= {4, 8}, "Invalid artifact bit widths"
    )
    loaded = {(e["pid"], e["module"]): e for e in events if e["event"] == "loaded"}
    executed = {(e["pid"], e["module"]): e for e in events if e["event"] == "executed"}
    require(loaded, "Missing packed weight loading evidence")
    if require_execution:
        require(set(loaded) == set(executed), "Incomplete native wrapper execution")
    worker_pids = {p for p, _ in loaded}
    require(len(worker_pids) == tp, "Native worker count differs from TP")
    bound_pids = worker_pids | {e["pid"] for e in events if e["event"] == "artifact"}
    identities = {}
    # Reject stale/reused PID events and workers outside this API's process tree.
    for pid in sorted(bound_pids):
        ident = check_pid(pid)
        require(
            is_descendant(pid, api_pid), "Audit process is outside the current API tree"
        )
        start = ident["start_epoch"]
        require(
            all(e["time"] >= start - 1 for e in events if e["pid"] == pid),
            "Audit predates the current process",
        )
        identities[str(pid)] = ident
    for pid in worker_pids:
        rows = [e for (p, _), e in loaded.items() if p == pid]
        require(
            {n for e in rows for n in e["source_modules"]} == set(expected),
            "Incomplete source module loading on a TP worker",
        )
        require(
            {e["bits"] for e in rows} == set(expected.values()),
            "Missing mixed bit-width execution on a TP worker",
        )
    for key, event in loaded.items():
        require(event["kernel"] in KERNELS[platform], "Unqualified native kernel")
        require(
            event.get("float_weight_resident") is False and event["resident_bytes"] > 0,
            "Missing packed resident weight evidence",
        )
        require(
            event["source_modules"]
            and all(expected[n] == event["bits"] for n in event["source_modules"]),
            "Loaded bit width differs from artifact",
        )
        if key in executed:
            require(
                executed[key]["bits"] == event["bits"]
                and executed[key]["kernel"] == event["kernel"],
                "Execution path changed",
            )
    moe = [
        e for e in loaded.values() if any(".experts." in n for n in e["source_modules"])
    ]
    return dict(
        loaded_runtime_modules=len(loaded),
        executed_runtime_modules=len(executed),
        selected_source_modules=len(expected),
        bits=sorted(set(expected.values())),
        kernels=sorted({e["kernel"] for e in loaded.values()}),
        moe_runtime_modules=len(moe),
        all_experts_execution_proven=False,
        execution_scope="current service lifetime, including warmup; routed expert paths only",
        processes=identities,
    )


def read_audit(directory):
    return [
        json.loads(line)
        for path in sorted(directory.glob("runtime-*.jsonl"))
        for line in path.read_text().splitlines()
    ]


def validate_response(case_id, request, response):
    require(
        isinstance(response, dict) and not response.get("error"), "API error response"
    )
    choices = response.get("choices", [])
    require(
        len(choices) == 1 and choices[0].get("index") == 0, "Invalid completion choices"
    )
    require(
        isinstance(choices[0].get("text"), str) and choices[0]["text"].strip(),
        "Empty completion text",
    )
    require(
        choices[0].get("finish_reason") in ("stop", "length"), "Invalid finish reason"
    )
    usage = response.get("usage", {})
    count = usage.get("completion_tokens")
    require(
        type(count) is int and 1 <= count <= request["max_tokens"],
        "Invalid decode length",
    )
    require(
        type(usage.get("prompt_tokens")) is int and usage["prompt_tokens"] > 0,
        "Missing input token usage",
    )
    require(
        usage.get("total_tokens") == usage["prompt_tokens"] + count,
        "Inconsistent total token usage",
    )
    if case_id == "S3":
        require(count == 16, "S3 did not decode exactly 16 tokens")
    if case_id == "S4":
        require(
            usage["prompt_tokens"] == 2048, "S4 long input was changed or truncated"
        )


def request_one(url, model, case, output, timeout, barrier=None):
    case_id, data = case
    body = dict(data, model=model)
    write_new(output / (case_id + "-request.json"), body)
    if barrier is not None:
        barrier.wait(timeout=30)
    record = dict(case=case_id, started_at=time.time(), passed=False)
    started = time.monotonic()
    try:
        req = urllib.request.Request(
            url.rstrip("/") + "/v1/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as reply:
                raw = reply.read()
                record["http_status"] = reply.status
        except urllib.error.HTTPError as error:
            (output / (case_id + "-response.bin")).write_bytes(error.read())
            raise
        (output / (case_id + "-response.bin")).write_bytes(raw)
        response = json.loads(raw)
        validate_response(case_id, body, response)
        record.update(passed=True, usage=response["usage"])
    except Exception as error:
        record["error"] = repr(error)
    record.update(finished_at=time.time(), elapsed_seconds=time.monotonic() - started)
    write_new(output / (case_id + "-result.json"), record)
    return record


def run_requests(url, model, suite, output, timeout):
    selected = suite["cases"]
    results = [request_one(url, model, c, output, timeout) for c in selected[:4]]
    for offset in (4, 8):
        barrier = threading.Barrier(4)
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = [
                pool.submit(request_one, url, model, c, output, timeout, barrier)
                for c in selected[offset : offset + 4]
            ]
            results.extend(f.result() for f in futures)
    return results


def healthy(url):
    with urllib.request.urlopen(url.rstrip("/") + "/health", timeout=10) as response:
        require(response.status == 200, "Unhealthy service")


def run(args):
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(
        version=VERSION,
        smoke_pass=False,
        release_pass=False,
        accuracy_status="not_evaluated_by_smoke",
        platform=args.platform,
        started_at=time.time(),
        request_timeout_seconds=args.request_timeout,
        runner_sha256=sha(Path(__file__)),
    )
    try:
        suite = json.loads(args.inputs.read_text())
        validate_suite(suite, args.model_dir)
        artifact = json.loads((args.model_dir / "runtime-artifact.json").read_text())
        report.update(
            artifact_sha256=artifact["artifact_sha256"],
            input_file_sha256=sha(args.inputs),
            suite=suite,
            artifact_report_sha256=sha(args.model_dir / "runtime-artifact.json"),
        )
        api = process(args.api_pid)
        require(
            args.model in api["argv"] and str(args.model_dir) in api["argv"],
            "Current API command differs from requested model",
        )
        report["api_before"] = api
        healthy(args.url)
        before = native_audit(
            read_audit(args.audit_dir),
            artifact,
            args.platform,
            args.tp,
            args.api_pid,
            require_execution=False,
        )
        report["audit_before"] = before
        report["requests"] = run_requests(
            args.url, args.model, suite, args.output, args.request_timeout
        )
        healthy(args.url)
        require(process(args.api_pid) == api, "API restarted during smoke")
        after = native_audit(
            read_audit(args.audit_dir), artifact, args.platform, args.tp, args.api_pid
        )
        require(
            before["processes"] == after["processes"], "Workers changed during smoke"
        )
        report["audit_after"] = after
        log = args.server_log.read_text(errors="replace")
        errors = server_log_errors(log)
        report["server_log_errors"] = errors
        require(not errors, "Server log contains errors; inspect raw log")
        require(
            len(report["requests"]) == 12
            and all(r["passed"] for r in report["requests"]),
            "One or more fixed requests failed",
        )
        report["smoke_pass"] = True
    except Exception as error:
        report["error"] = repr(error)
    finally:
        report["finished_at"] = time.time()
        report["server_log_sha256"] = sha(args.server_log)
        report["audit_files_sha256"] = {
            p.name: sha(p) for p in args.audit_dir.glob("runtime-*.jsonl")
        }
        write_new(args.output / "report.json", report)
    print(
        json.dumps(
            {k: report.get(k) for k in ("smoke_pass", "error", "artifact_sha256")}
        )
    )
    return 0 if report["smoke_pass"] else 1


def main():
    parser = argparse.ArgumentParser(__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--model-dir", type=Path, required=True)
    prep.add_argument("--family", required=True)
    prep.add_argument("--output", type=Path, required=True)
    check = commands.add_parser("run")
    for name in ("inputs", "model-dir", "audit-dir", "server-log", "output"):
        check.add_argument("--" + name, type=Path, required=True)
    for name in ("url", "model"):
        check.add_argument("--" + name, required=True)
    check.add_argument("--platform", choices=("npu", "cuda"), required=True)
    check.add_argument("--api-pid", type=int, required=True)
    check.add_argument("--tp", type=int, required=True)
    check.add_argument("--request-timeout", type=int, default=1800)
    args = parser.parse_args()
    return prepare(args) if args.command == "prepare" else run(args)


if __name__ == "__main__":
    raise SystemExit(main())
