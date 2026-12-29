"""Freeze independent training-text windows for DeepSeek routing diagnostics."""

import argparse
import hashlib
import json
import random
from pathlib import Path
from transformers import AutoTokenizer
from flagos_compressor.calibration.data import build_calibration_batches
from flagos_compressor.core.policy import CalibrationPolicy

parser = argparse.ArgumentParser(__doc__)
parser.add_argument("--pools", type=Path, required=True)
parser.add_argument("--wiki", type=Path, required=True)
parser.add_argument("--wiki-sha256", required=True)
parser.add_argument("--tokenizer", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
pools = args.pools
out = args.output
out.mkdir(parents=True, exist_ok=False)
tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
all_rows = []
domains = []
for domain in ["wiki", "python", "math"]:
    path = args.wiki if domain == "wiki" else pools / (domain + "-pool.jsonl")
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    expected = (
        args.wiki_sha256
        if domain == "wiki"
        else json.loads((pools / (domain + "-pool-manifest.json")).read_text())[
            "sha256"
        ]
    )
    if digest != expected:
        raise ValueError("Source pool identity mismatch: " + domain)
    records = [json.loads(line) for line in raw.splitlines() if line.strip()]
    rng = random.Random(42)
    order = list(range(len(records)))
    rng.shuffle(order)
    selected = []
    for index in order:
        row = records[index]
        text = row if isinstance(row, str) else row["text"]
        ids = tokenizer.encode(text, add_special_tokens=False)
        if len(ids) < 256:
            continue
        start = rng.randrange(len(ids) - 2000 + 1) if len(ids) > 2000 else 0
        window = tokenizer.decode(
            ids[start : start + 2000],
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )
        if "\ufffd" in window and "\ufffd" not in text:
            continue
        packed = tokenizer.encode(window, add_special_tokens=True)
        if not 256 <= len(packed) <= 2048:
            continue
        selected.append(
            dict(
                text=window,
                domain=domain,
                source_pool_row=index,
                source_document_sha256=hashlib.sha256(text.encode()).hexdigest(),
                source_token_start=start,
                source_token_length=min(2000, len(ids)),
                encoded_tokens=len(packed),
                source=row.get("source") if isinstance(row, dict) else None,
            )
        )
        if len(selected) == 128:
            break
    if len(selected) != 128:
        raise ValueError("Fewer than 128 eligible source records: " + domain)
    target = out / (domain + ".jsonl")
    with target.open("x") as stream:
        for row in selected:
            stream.write(json.dumps(row, ensure_ascii=True) + "\n")
    policy = CalibrationPolicy(
        data=str(target), samples=128, sequence_length=2048, seed=42
    )
    batches = build_calibration_batches(tokenizer, policy)
    domain_report = dict(
        domain=domain,
        source_file=str(path),
        source_file_sha256=digest,
        output_file=str(target),
        output_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
        source_documents=128,
        sample_blocks=len(batches),
        input_tokens=sum(b["input_ids"].numel() for b in batches),
        block_token_sha256=[
            hashlib.sha256(b["input_ids"].numpy().tobytes()).hexdigest()
            for b in batches
        ],
    )
    domains.append(domain_report)
    all_rows.extend(selected)
    print(
        json.dumps(
            {k: v for k, v in domain_report.items() if k != "block_token_sha256"}
        ),
        flush=True,
    )
target = out / "combined.jsonl"
with target.open("x") as stream:
    for row in all_rows:
        stream.write(json.dumps(row, ensure_ascii=True) + "\n")
batches = build_calibration_batches(
    tokenizer,
    CalibrationPolicy(data=str(target), samples=384, sequence_length=2048, seed=42),
)
report = dict(
    scope="Independent training-text routing diagnostic; no MMLU questions or answers used in selection; no release qualification",
    tokenizer_source=str(args.tokenizer),
    seed=42,
    window_selection="128 source records per domain, at least 256 tokens; deterministic random contiguous window capped at 2000 tokens, then decoded and re-encoded with normal calibration special tokens; pack at 2048",
    tokenizer_sha256=hashlib.sha256(
        tokenizer.backend_tokenizer.to_str().encode()
    ).hexdigest(),
    domains=domains,
    combined=dict(
        file=str(target),
        sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
        source_documents=384,
        sample_blocks=len(batches),
        input_tokens=sum(b["input_ids"].numel() for b in batches),
        block_token_sha256=[
            hashlib.sha256(b["input_ids"].numpy().tobytes()).hexdigest()
            for b in batches
        ],
    ),
    release_pass=False,
)
with (out / "manifest.json").open("x") as stream:
    json.dump(report, stream, indent=2)
    stream.write("\n")
print(
    json.dumps(
        {
            "state": "prepared",
            "combined": {
                k: v for k, v in report["combined"].items() if k != "block_token_sha256"
            },
        }
    ),
    flush=True,
)
