"""Compare two quiet C1 repeats before and after a serving migration.

This is a numerical prerequisite, not proof of process isolation, a completed
migration, task accuracy, or performance. Those checks require separate evidence.
"""

import argparse
import hashlib
import json
from pathlib import Path

from flagos_compressor_runtime.choice_journal import (
    validate_metadata,
    validate_records,
)


TOLERANCE = 1e-4


def compare_reports(reports, dataset, metadata):
    validate_metadata(metadata, resumable=True)
    if metadata["concurrency"] != 1 or len(reports) != 4 or len(dataset) != 4:
        raise ValueError("Require four questions and two C1 repeats on each service")
    samples = []
    for report in reports:
        if report.get("choice_journal_metadata") != metadata:
            raise ValueError("Probe metadata differs from the frozen identity")
        for key in (
            "artifact_sha256",
            "dataset_sha256",
            "choice_token_ids",
            "scoring_method",
            "max_tokens",
            "temperature",
            "seed",
            "concurrency",
            "run_config",
        ):
            if report.get(key) != metadata[key]:
                raise ValueError(f"Probe report differs from its metadata: {key}")
        if (
            report.get("serving_ok") is not True
            or report.get("performance_qualified") is not False
            or report.get("scored_samples") != len(dataset)
            or report.get("fixed_output_tokens") is not False
            or "resumed_from" in report
            or len(report.get("samples", [])) != len(dataset)
        ):
            raise ValueError("Require a complete fresh choice-only probe report")
        validated = validate_records(
            [
                dict(sample, index=index)
                for index, sample in enumerate(report["samples"])
            ],
            dataset,
        )
        samples.append([validated[index] for index in range(len(dataset))])
    comparisons = []
    for left in range(4):
        for right in range(left + 1, 4):
            difference = max(
                abs(
                    samples[left][i]["choice_logprobs"][label]
                    - samples[right][i]["choice_logprobs"][label]
                )
                for i in range(len(dataset))
                for label in "ABCD"
            )
            same_predictions = all(
                a["predicted_choice"] == b["predicted_choice"]
                for a, b in zip(samples[left], samples[right])
            )
            comparisons.append(
                dict(
                    left=left,
                    right=right,
                    max_logprob_difference=difference,
                    predictions_equal=same_predictions,
                    passed=difference <= TOLERANCE and same_predictions,
                )
            )
    return dict(
        scope=__doc__,
        release_pass=False,
        performance_qualified=False,
        numerical_equivalence_pass=all(c["passed"] for c in comparisons),
        tolerance=TOLERANCE,
        questions=len(dataset),
        comparisons=comparisons,
        metadata=metadata,
    )


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--before", nargs=2, type=Path, required=True)
    parser.add_argument("--after", nargs=2, type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    paths = args.before + args.after
    if len({path.resolve() for path in paths}) != 4:
        raise ValueError("Each probe must have a separate report path")
    if args.output.exists():
        raise FileExistsError(args.output)
    raw = args.dataset.read_bytes()
    metadata = json.loads(args.metadata.read_bytes())
    if hashlib.sha256(raw).hexdigest() != metadata["dataset_sha256"]:
        raise ValueError("Probe dataset differs from the frozen identity")
    data = [json.loads(line) for line in raw.splitlines() if line.strip()]
    report_bytes = [path.read_bytes() for path in paths]
    result = compare_reports([json.loads(raw) for raw in report_bytes], data, metadata)
    result["report_order"] = [
        "before_repeat_1",
        "before_repeat_2",
        "after_repeat_1",
        "after_repeat_2",
    ]
    result["report_sha256"] = [hashlib.sha256(raw).hexdigest() for raw in report_bytes]
    result["script_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps(result))
    raise SystemExit(0 if result["numerical_equivalence_pass"] else 2)


if __name__ == "__main__":
    main()
