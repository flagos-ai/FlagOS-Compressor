"""Correct only the known v1 Triton-warning false negative on archived smoke.

Recheck original requests/responses, audit digests and the exact pre-cleanup log
snapshot. Keep the original failed report; do not rerun or rewrite requests.
"""

import argparse
import hashlib
import io
import json
from pathlib import Path
import time

import run_smoke as smoke

ORIGINAL_RUNNER = "e8998f66acbf033571c2f072d6b24fa9f8b93085f70f2befaf08d9c61626c082"
# Both pinned runners use the same log, response and request checks. This
# historical reassessment never executes the live native audit.
CORRECTED_RUNNERS = {
    "1daaaaedfc2e638f7b775fdd84300b78272debdc1830d25bcf6033c86d5fc33e",
    "1f0ef48aa71f6c73e6c6711806744c377c51cea4530913e3e5bab18ba46a96e3",
}
WARNING = (
    "UserWarning: tl.where with a non-boolean condition is deprecated "
    "and will error out in a future triton release. Got int8"
)


def checked_prefix(raw, expected):
    digest = hashlib.sha256()
    length = 0
    for line in io.BytesIO(raw):
        digest.update(line)
        length += len(line)
        if digest.hexdigest() == expected:
            return raw[:length]
    raise ValueError("Cannot recover the exact log snapshot hashed by the runner")


def reassess(directory, original_runner, inputs):
    def read(p):
        return json.loads(p.read_text())

    report_path = directory / "requests/report.json"
    report = read(report_path)
    state = read(directory / "state.json")
    assert smoke.sha(original_runner) == report["runner_sha256"] == ORIGINAL_RUNNER
    corrected_runner = smoke.sha(Path(smoke.__file__))
    assert corrected_runner in CORRECTED_RUNNERS
    assert report["smoke_pass"] is False
    assert (
        report["error"] == "ValueError('Server log contains errors; inspect raw log')"
    )
    assert (
        state["cleanup_completed"]
        and state["packages_before"] == state["packages_after"]
    )
    assert report["artifact_sha256"] == state["artifact_sha256"]
    assert report["audit_before"]["processes"] == report["audit_after"]["processes"]
    assert smoke.sha(inputs) == report["input_file_sha256"] == state["inputs_sha256"]
    suite = read(inputs)
    assert suite == report["suite"]
    ids = suite["long_input"]["token_ids"]
    assert (
        len(ids) == 2048
        and smoke.digest(ids) == suite["long_input"]["token_ids_sha256"]
    )
    assert suite["cases"] == [list(c) for c in smoke.cases(ids)]
    records = report["requests"]
    assert len(records) == 12 and [r["case"] for r in records] == [
        c[0] for c in suite["cases"]
    ]
    assert all(r["passed"] and r["http_status"] == 200 for r in records)
    for (case_id, expected), record in zip(suite["cases"], records):
        request = read(directory / "requests" / (case_id + "-request.json"))
        assert request == dict(expected, model=directory.name)
        response = read(directory / "requests" / (case_id + "-response.bin"))
        smoke.validate_response(case_id, request, response)
        assert response["usage"] == record["usage"]
        assert read(directory / "requests" / (case_id + "-result.json")) == record
    # The original barrier-based runner must also have observed overlapping requests.
    for group in (records[4:8], records[8:12]):
        assert max(r["started_at"] for r in group) < min(
            r["finished_at"] for r in group
        )
    assert set(report["audit_files_sha256"]) == {
        p.name for p in (directory / "audit").glob("runtime-*.jsonl")
    }
    for name, expected in report["audit_files_sha256"].items():
        assert smoke.sha(directory / "audit" / name) == expected
    raw = (directory / "serve.log").read_bytes()
    log = checked_prefix(raw, report["server_log_sha256"])
    assert report["server_log_errors"] and all(
        line.endswith(WARNING) for line in report["server_log_errors"]
    )
    assert not smoke.server_log_errors(log.decode(errors="replace"))
    return dict(
        smoke_pass=True,
        release_pass=False,
        requests_rerun=False,
        method="Reassess complete original S1-S5 evidence after log-severity fix",
        original_report_sha256=smoke.sha(report_path),
        original_runner_sha256=ORIGINAL_RUNNER,
        corrected_runner_sha256=corrected_runner,
        artifact_sha256=report["artifact_sha256"],
        requests_passed=12,
        original_log_snapshot_bytes=len(log),
        original_log_snapshot_sha256=report["server_log_sha256"],
        original_audit_files_sha256=report["audit_files_sha256"],
        audit_after=report["audit_after"],
        assessed_at=time.time(),
        original_report_preserved=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    for name in ("directory", "original-runner", "inputs", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    result = reassess(args.directory, args.original_runner, args.inputs)
    smoke.write_new(args.output, result)
    print(
        json.dumps(
            {k: result[k] for k in ("smoke_pass", "requests_rerun", "requests_passed")}
        )
    )
