"""Prepare fixed-length natural-text token-ID prompts for API comparisons."""

import argparse
import hashlib
import json
from pathlib import Path
import random

from transformers import AutoTokenizer


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--texts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--input-tokens", nargs="+", type=int, default=[256, 2048])
    parser.add_argument("--requests", type=int, default=32)
    args = parser.parse_args()
    if args.requests < 4 or min(args.input_tokens) <= 0:
        parser.error("Use at least four requests and positive token lengths")
    if args.output.exists():
        raise FileExistsError(args.output)
    data = args.texts.read_bytes()
    records = [json.loads(line) for line in data.splitlines() if line.strip()]
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    tokens = []
    for row in records[:512]:
        text = row if isinstance(row, str) else row["text"]
        tokens.extend(tokenizer.encode(text + "\n", add_special_tokens=False))
    if len(tokens) <= max(args.input_tokens) + args.requests:
        raise ValueError("Not enough source tokens for distinct prompt windows")
    args.output.mkdir(parents=True)
    manifest = {"source_sha256": hashlib.sha256(data).hexdigest(),
        "tokenizer": args.tokenizer, "source_records_used": min(512, len(records)),
        "source_token_count": len(tokens), "seed": 42,
        "prompt_format": "token IDs from natural text; no retokenization or added special tokens",
        "requests_per_length": args.requests, "profiles": []}
    for length in sorted(set(args.input_tokens)):
        offsets = random.Random(42 + length).sample(range(len(tokens) - length + 1), args.requests)
        rows = [{"id": f"performance-{length}-{i}", "prompt": tokens[start:start + length],
                 "input_tokens": length, "source_token_offset": start}
                for i, start in enumerate(offsets)]
        path = args.output / f"input-{length}.jsonl"
        raw = ("\n".join(json.dumps(row) for row in rows) + "\n").encode()
        path.write_bytes(raw)
        manifest["profiles"].append({"input_tokens": length, "path": path.name,
                                     "dataset_sha256": hashlib.sha256(raw).hexdigest()})
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest), flush=True)


if __name__ == "__main__":
    main()
