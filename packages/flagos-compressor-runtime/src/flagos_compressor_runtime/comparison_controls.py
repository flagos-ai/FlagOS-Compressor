"""Check recorded driver conditions before comparing evaluation results."""


def validate_driver_versions(*reports, required=False):
    """Reject partial or conflicting driver evidence without guessing a version.

    Legacy low-level comparisons may omit the field on every report; that is
    returned as unverified. Formal release assessment requires explicit values
    for all accuracy and performance reports, including cross-workload checks.
    Physical card IDs and hostnames need not be identical for accuracy runs.
    """
    versions = [
        report.get("run_config", {}).get("driver_version") for report in reports
    ]
    if versions and not required and all(value is None for value in versions):
        return dict(verified=False, reason="Legacy reports omit driver_version")
    if not versions or any(
        not isinstance(value, str)
        or not value.strip()
        or value != value.strip()
        or value.lower() in {"unknown", "unavailable", "n/a"}
        for value in versions
    ):
        raise ValueError(
            "Comparison requires recorded run_config.driver_version on every report"
        )
    if len(set(versions)) != 1:
        raise ValueError(
            "Baseline/candidate execution conditions disagree: driver_version"
        )
    return dict(verified=True, driver_version=versions[0])
