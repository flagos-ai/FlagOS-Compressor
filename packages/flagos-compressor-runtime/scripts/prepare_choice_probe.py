"""Select four fixed length-spanning questions for a serving migration probe."""

import argparse
import hashlib
import json
from pathlib import Path

from transformers import AutoTokenizer

from flagos_compressor_runtime.choice_journal import (
    fingerprint_tokenizer,
    validate_metadata,
)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    metadata = json.loads(args.metadata.read_bytes())
    validate_metadata(metadata, resumable=True)
    raw = args.dataset.read_bytes()
    source_sha = hashlib.sha256(raw).hexdigest()
    if source_sha != metadata["dataset_sha256"]:
        raise ValueError("Source dataset differs from the serving metadata")
    rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    if len(rows) < 4 or len({row.get("id") for row in rows}) != len(rows):
        raise ValueError("Require at least four uniquely identified source questions")
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    if fingerprint_tokenizer(tokenizer) != metadata["tokenizer_sha256"]:
        raise ValueError("Probe tokenizer differs from the serving metadata")
    lengths = [
        len(tokenizer.encode(row["prompt"], add_special_tokens=False)) for row in rows
    ]
    order = sorted(range(len(rows)), key=lambda index: (lengths[index], index))
    positions = [0, (len(rows) - 1) // 2, (len(rows) - 1) * 9 // 10, len(rows) - 1]
    indices = [order[position] for position in positions]
    if (
        len(set(indices)) != 4
        or max(lengths) + 1 > metadata["run_config"]["max_model_len"]
    ):
        raise ValueError(
            "Probe questions are not distinct or exceed the frozen context"
        )
    selected = [rows[index] for index in indices]
    output = "".join(
        json.dumps(row, ensure_ascii=False) + "\n" for row in selected
    ).encode()
    metadata["dataset_sha256"] = hashlib.sha256(output).hexdigest()
    metadata["concurrency"] = 1
    manifest = dict(
        scope=__doc__,
        release_pass=False,
        api_requests_made=0,
        source_sha256=source_sha,
        source_questions=len(rows),
        selection="ascending (token_length, original_index), floor ranks 0%, 50%, 90%, 100%",
        selected=[
            dict(source_index=i, id=rows[i]["id"], input_tokens=lengths[i])
            for i in indices
        ],
        dataset_sha256=metadata["dataset_sha256"],
        tokenizer_sha256=metadata["tokenizer_sha256"],
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    args.output_dir.mkdir(parents=True)
    (args.output_dir / "dataset.jsonl").write_bytes(output)
    for name, value in (("metadata", metadata), ("manifest", manifest)):
        with (args.output_dir / f"{name}.json").open("x") as stream:
            json.dump(value, stream, indent=2)
            stream.write("\n")
    print(json.dumps(manifest))


if __name__ == "__main__":
    main()
