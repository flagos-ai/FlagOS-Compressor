"""Prepare the complete MMLU CSV test split with five dev examples per subject."""

import argparse
import csv
import hashlib
import json
from pathlib import Path


def read_rows(path):
    with path.open(newline="") as stream:
        rows = list(csv.reader(stream))
    if any(len(row) != 6 or row[-1] not in "ABCD" or len(row[-1]) != 1 for row in rows):
        raise ValueError(f"Invalid MMLU CSV: {path}")
    return rows


def question(row, include_answer):
    text = row[0].strip() + "\n"
    text += "\n".join(f"{label}. {answer.strip()}" for label, answer in zip("ABCD", row[1:5]))
    return text + "\nAnswer:" + (" " + row[-1] + "\n\n" if include_answer else "")


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    tests = sorted((args.source / "test").glob("*_test.csv"))
    if len(tests) != 57:
        raise ValueError(f"Expected all 57 MMLU subjects, found {len(tests)}")
    records, sources = [], {}
    for test_path in tests:
        subject = test_path.name.removesuffix("_test.csv")
        dev_path = args.source / "dev" / f"{subject}_dev.csv"
        dev = read_rows(dev_path)
        if len(dev) < 5:
            raise ValueError(f"Not enough dev examples: {subject}")
        prefix = f"The following are multiple choice questions (with answers) about {subject.replace('_', ' ')}.\n\n"
        prefix += "".join(question(row, True) for row in dev[:5])
        for index, row in enumerate(read_rows(test_path)):
            records.append({"id": f"{subject}/{index}", "subject": subject,
                            "prompt": prefix + question(row, False),
                            "expected": row[-1], "answer_type": "multiple_choice"})
        for path in (test_path, dev_path):
            sources[str(path.relative_to(args.source))] = hashlib.sha256(path.read_bytes()).hexdigest()
    if len(records) != 14042:
        raise ValueError(f"Expected the complete 14042-question test split, found {len(records)}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite prepared data: {args.output}")
    payload = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records).encode()
    args.output.write_bytes(payload)
    manifest = {"dataset": "MMLU", "split": "test", "subjects": len(tests),
                "questions": len(records), "few_shot": 5, "few_shot_split": "dev",
                "dataset_sha256": hashlib.sha256(payload).hexdigest(),
                "source_files": sources}
    args.output.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({key: value for key, value in manifest.items() if key != "source_files"}))


if __name__ == "__main__":
    main()
