"""Allow repository-wide tests without installing the optional runtime wheel."""

from pathlib import Path
import os
import sys
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


@pytest.fixture(autouse=True)
def source_package_for_subprocesses(monkeypatch):
    """CLI subprocesses must resolve this checkout without an editable install."""
    package = Path(__file__).resolve().parents[1]
    paths = [str(package / "src"), str(package.parents[1] / "src")]
    if os.environ.get("PYTHONPATH"):
        paths.append(os.environ["PYTHONPATH"])
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(paths))
