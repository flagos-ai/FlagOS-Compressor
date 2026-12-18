"""Reproducible first-token A/B/C/D scoring through the stock serving API."""

import argparse
import hashlib
import json
from pathlib import Path

from transformers import AutoTokenizer

from flagos_compressor_runtime.cli import benchmark, write_report
from flagos_compressor_runtime.choice_journal import (
    choice_metadata,
    fingerprint_tokenizer,
)
from flagos_compressor_runtime.execution_profile import validate_execution_profile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "url",
        "model",
        "tokenizer",
        "dataset",
        "artifact-sha256",
        "output",
        "samples-output",
    ):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument(
        "--run-config", help="JSON file recording hardware and execution controls"
    )
    parser.add_argument(
        "--execution-profile",
        help="JSON describing fixed serving image, packages and runtime overrides; required for resumable evidence",
    )
    parser.add_argument(
        "--resume-manifest",
        action="append",
        help="Sealed prior scoring segment; repeat for multiple segments. Always use a new samples-output path.",
    )
    args = parser.parse_args()
    if Path(args.output).exists():
        raise FileExistsError(args.output)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    continuations = [" " + label for label in "ABCD"]
    encoded = [
        tokenizer.encode(text, add_special_tokens=False) for text in continuations
    ]
    if any(len(ids) != 1 for ids in encoded):
        raise ValueError("This evaluator requires single-token answer continuations")
    args.choice_token_ids = [ids[0] for ids in encoded]
    args.max_tokens = 1
    run_config = (
        json.loads(Path(args.run_config).read_text()) if args.run_config else None
    )
    execution_profile = (
        json.loads(Path(args.execution_profile).read_text())
        if args.execution_profile
        else None
    )
    if execution_profile is not None:
        validate_execution_profile(execution_profile)
    args.choice_metadata = choice_metadata(
        args, fingerprint_tokenizer(tokenizer), run_config, execution_profile
    )
    data = Path(args.dataset).read_bytes()
    rows = [json.loads(line) for line in data.splitlines() if line.strip()]
    if not rows or any(not row["prompt"].endswith("\nAnswer:") for row in rows):
        raise ValueError("Expected the fixed MMLU prompt suffix newline+Answer:")
    # Check that the four labels are continuations, not retokenizations of the
    # last prompt token. The suffix is identical across all prepared questions.
    prompt_ids = tokenizer.encode(rows[0]["prompt"], add_special_tokens=False)
    for text, token_id in zip(continuations, args.choice_token_ids):
        if tokenizer.encode(
            rows[0]["prompt"] + text, add_special_tokens=False
        ) != prompt_ids + [token_id]:
            raise ValueError("Answer continuation changes prompt tokenization")
    print(
        json.dumps(
            {
                "state": "starting",
                "expected_samples": len(rows),
                "choice_token_ids": args.choice_token_ids,
                "dataset_sha256": hashlib.sha256(data).hexdigest(),
            }
        ),
        flush=True,
    )
    result = benchmark(args)
    result["scope"] = (
        "Complete supplied multiple-choice dataset; performance qualification is separate"
    )
    result["performance_qualified"] = False
    if args.run_config:
        result["run_config"] = run_config
    result["choice_journal_metadata"] = args.choice_metadata
    subjects = sorted({s["subject"] for s in result["samples"] if s["subject"]})
    result["subjects"] = {
        subject: {
            "samples": len(selected),
            "accuracy": sum(s["correct"] for s in selected) / len(selected),
        }
        for subject in subjects
        for selected in [[s for s in result["samples"] if s["subject"] == subject]]
    }
    write_report(args.output, result)
    print(
        json.dumps(
            {k: v for k, v in result.items() if k not in {"samples", "subjects"}}
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
