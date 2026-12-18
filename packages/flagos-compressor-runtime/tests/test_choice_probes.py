"""Migration scores must retain identity, complete questions, and strict tolerance."""

import copy
from pathlib import Path
import runpy

import pytest

from test_choice_journal import response, setup_case
from flagos_compressor_runtime.cli import benchmark


compare = runpy.run_path(
    str(Path(__file__).parents[1] / "scripts/compare_choice_probes.py")
)["compare_reports"]


@pytest.fixture
def probe(tmp_path, monkeypatch):
    args, rows = setup_case(tmp_path)
    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **k: response())
    report = benchmark(args)
    report.update(
        choice_journal_metadata=args.choice_metadata,
        run_config=args.choice_metadata["run_config"],
        performance_qualified=False,
    )
    return [copy.deepcopy(report) for _ in range(4)], rows, args.choice_metadata


def test_complete_identical_scores_pass_only_numerical_prerequisite(probe):
    result = compare(*probe)
    assert result["numerical_equivalence_pass"]
    assert result["release_pass"] is False
    assert result["performance_qualified"] is False
    assert len(result["comparisons"]) == 6


def test_unchanged_predictions_do_not_hide_raw_score_drift(probe):
    reports, rows, metadata = probe
    reports[3]["samples"][2]["choice_logprobs"]["D"] -= 0.01
    result = compare(reports, rows, metadata)
    assert not result["numerical_equivalence_pass"]
    assert all(c["predictions_equal"] for c in result["comparisons"])


@pytest.mark.parametrize(
    "mutation", ["runtime", "hardware", "partial", "resumed", "nonfinite"]
)
def test_incompatible_or_incomplete_evidence_is_rejected(probe, mutation):
    reports, rows, metadata = probe
    changed = reports[2]
    if mutation == "runtime":
        changed["choice_journal_metadata"]["execution_profile"][
            "runtime_wheel_sha256"
        ] = ("f" * 64)
    elif mutation == "hardware":
        changed["run_config"]["device_ids"] = [4, 5]
    elif mutation == "partial":
        changed["samples"].pop()
    elif mutation == "resumed":
        changed["resumed_from"] = []
    else:
        changed["samples"][0]["choice_logprobs"]["D"] = float("nan")
    with pytest.raises(ValueError):
        compare(reports, rows, metadata)
