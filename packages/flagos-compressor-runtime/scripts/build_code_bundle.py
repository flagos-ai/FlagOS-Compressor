"""Build a committed code snapshot and both wheels without fetching dependencies.

Run with Python3.11+ and installed pip, setuptools>=68 and wheel. The output
manifest identifies code and build inputs; release qualification is separate.
"""

import argparse
import base64
import configparser
import csv
from email.parser import BytesParser
import gzip
import hashlib
import importlib.metadata
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile
import zlib

PACKAGE = Path("packages/flagos-compressor-runtime")
SCRIPT = PACKAGE / "scripts/build_code_bundle.py"


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def git(repository, *args):
    return subprocess.check_output(
        ["git", "-C", str(repository), *args], text=True
    ).strip()


def inspect_wheel(path, project, module, command, plugin):
    expected = {
        str(p.relative_to(project / "src")): p.read_bytes()
        for p in (project / "src" / module).rglob("*.py")
    }
    if not expected:
        raise ValueError("No committed Python sources for " + module)
    with zipfile.ZipFile(path) as wheel:
        names = wheel.namelist()
        if len(names) != len(set(names)):
            raise ValueError("Duplicate wheel members")
        metadata_names = [n for n in names if n.endswith(".dist-info/METADATA")]
        if len(metadata_names) != 1:
            raise ValueError("Expected one wheel distribution")
        info = metadata_names[0].rsplit("/", 1)[0]
        actual = {n for n in names if n.startswith(module + "/") and n.endswith(".py")}
        if actual != set(expected) or any(
            wheel.read(n) != raw for n, raw in expected.items()
        ):
            raise ValueError("Wheel code differs from committed source: " + module)
        records = list(csv.reader(io.StringIO(wheel.read(info + "/RECORD").decode())))
        if len(records) != len(names) or {r[0] for r in records} != set(names):
            raise ValueError("Incomplete wheel RECORD")
        for name, checksum, size in records:
            if name == info + "/RECORD":
                if checksum or size:
                    raise ValueError("Unexpected RECORD self-hash")
                continue
            raw = wheel.read(name)
            encoded = (
                base64.urlsafe_b64encode(hashlib.sha256(raw).digest())
                .rstrip(b"=")
                .decode()
            )
            if checksum != "sha256=" + encoded or size != str(len(raw)):
                raise ValueError("Invalid wheel RECORD for " + name)
        entrypoints = configparser.ConfigParser()
        entrypoints.read_string(wheel.read(info + "/entry_points.txt").decode())
        expected_command = module + (
            ".cli.main:main" if module == "flagos_compressor" else ".cli:main"
        )
        if entrypoints["console_scripts"][command] != expected_command:
            raise ValueError("Unexpected command entry point")
        if entrypoints["vllm.general_plugins"][plugin[0]] != plugin[1]:
            raise ValueError("Unexpected vLLM plugin entry point")
        metadata = BytesParser().parsebytes(wheel.read(metadata_names[0]))
        import tomllib

        project_metadata = tomllib.loads((project / "pyproject.toml").read_text())[
            "project"
        ]
        for field, key in (
            ("Name", "name"),
            ("Version", "version"),
            ("Requires-Python", "requires-python"),
        ):
            if metadata[field] != project_metadata[key]:
                raise ValueError(
                    "Wheel metadata differs from committed project: " + field
                )
        return dict(
            name=metadata["Name"],
            version=metadata["Version"],
            requires_python=metadata["Requires-Python"],
            source_files_sha256={
                n: hashlib.sha256(raw).hexdigest()
                for n, raw in sorted(expected.items())
            },
            console_entrypoint=entrypoints["console_scripts"][command],
            plugin_entrypoint=entrypoints["vllm.general_plugins"][plugin[0]],
            wheel_record_verified=True,
        )


def build(repository, revision, output):
    if sys.version_info < (3, 11):
        raise ValueError("Use Python3.11 or later to build both release packages")
    commit = git(
        repository, "rev-parse", "--verify", "--end-of-options", revision + "^{commit}"
    )
    tree = git(repository, "rev-parse", commit + "^{tree}")
    epoch = max(315532800, int(git(repository, "show", "-s", "--format=%ct", commit)))
    for row in git(repository, "ls-tree", "-r", commit).splitlines():
        if row.split(None, 1)[0] not in {"100644", "100755"}:
            raise ValueError(
                "Code bundle requires ordinary tracked files, without symlinks or submodules"
            )
    versions = {
        name: importlib.metadata.version(name)
        for name in ("pip", "setuptools", "wheel")
    }
    output.mkdir(parents=True, exist_ok=False)
    marker = output / "_INCOMPLETE"
    marker.write_text("Code bundle construction and verification are incomplete.\n")
    logs = output / "logs"
    logs.mkdir()
    artifacts = {}
    prefix = "flagos-compressor-" + commit[:12]
    source_name = prefix + ".tar.gz"
    env = {
        **os.environ,
        "SOURCE_DATE_EPOCH": str(epoch),
        "PYTHONHASHSEED": "0",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONPATH": "",
        "PIP_NO_INDEX": "1",
        "PIP_DISABLE_PIP_VERSION_CHECK": "1",
        "TZ": "UTC",
        "LC_ALL": "C",
    }
    with tempfile.TemporaryDirectory(prefix="compressor-code-build-") as directory:
        temporary = Path(directory)
        archive = temporary / "source.tar"
        subprocess.run(
            [
                "git",
                "-C",
                str(repository),
                "archive",
                "--format=tar",
                "--prefix=" + prefix + "/",
                "--output=" + str(archive),
                commit,
            ],
            check=True,
        )
        with (
            archive.open("rb") as source,
            (output / source_name).open("xb") as destination,
        ):
            with gzip.GzipFile(
                filename="",
                mode="wb",
                fileobj=destination,
                mtime=epoch,
                compresslevel=9,
            ) as compressed:
                shutil.copyfileobj(source, compressed)
        with tarfile.open(archive) as source:
            for member in source.getmembers():
                path = Path(member.name)
                if (
                    path.is_absolute()
                    or ".." in path.parts
                    or path.parts[0] != prefix
                    or not (member.isfile() or member.isdir())
                ):
                    raise ValueError("Unexpected source archive entry")
            options = {"filter": "data"} if hasattr(tarfile, "data_filter") else {}
            source.extractall(temporary, **options)
        snapshot = temporary / prefix
        if (
            not (snapshot / SCRIPT).is_file()
            or (snapshot / SCRIPT).read_bytes() != Path(__file__).read_bytes()
        ):
            raise ValueError(
                "Build using the script version committed in the selected revision"
            )
        package_reports = {}
        projects = [
            (
                Path("."),
                "flagos_compressor",
                "flagos-compressor",
                (
                    "flagos_source_formats",
                    "flagos_compressor.integrations.vllm:register",
                ),
            ),
            (
                PACKAGE,
                "flagos_compressor_runtime",
                "flagos-compressor-runtime",
                ("flagos_compressor", "flagos_compressor_runtime:register"),
            ),
        ]
        wheel_dir = output / "wheels"
        wheel_dir.mkdir()
        for relative, module, command, plugin in projects:
            project = snapshot / relative
            before = set(wheel_dir.glob("*.whl"))
            with (logs / (module + ".log")).open("x") as log:
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "pip",
                        "wheel",
                        "--no-deps",
                        "--no-build-isolation",
                        "--no-cache-dir",
                        "--wheel-dir",
                        str(wheel_dir),
                        str(project),
                    ],
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
            created = set(wheel_dir.glob("*.whl")) - before
            if len(created) != 1:
                raise ValueError("Expected exactly one built wheel for " + module)
            wheel = created.pop()
            package_reports[module] = inspect_wheel(
                wheel, project, module, command, plugin
            )
        inputs = [
            PACKAGE / name
            for name in (
                "release-matrix.json",
                "acceptance-policy.json",
                "environment-lock.json",
                "environment-cuda-lock.json",
            )
        ]
        inputs += [
            p.relative_to(snapshot)
            for p in sorted((snapshot / PACKAGE / "profiles").glob("*"))
            if p.is_file()
        ]
        frozen = {str(p): digest(snapshot / p) for p in inputs}
        for path in [output / source_name, *sorted(wheel_dir.glob("*.whl"))]:
            artifacts[str(path.relative_to(output))] = dict(
                sha256=digest(path), bytes=path.stat().st_size
            )
    manifest = dict(
        schema_version=1,
        source_commit=commit,
        source_tree=tree,
        source_date_epoch=epoch,
        builder_sha256=digest(Path(__file__)),
        build_environment=dict(
            python=sys.version, dependencies=versions, zlib=zlib.ZLIB_RUNTIME_VERSION
        ),
        artifacts=artifacts,
        packages=package_reports,
        frozen_inputs_sha256=frozen,
        qualification="code_bundle_only",
        release_pass=False,
        qualification_source="packages/flagos-compressor-runtime/docs/validation.md and separately archived per-case assessment manifests",
    )
    with (output / "bundle.json").open("x") as stream:
        json.dump(manifest, stream, indent=2, sort_keys=True)
        stream.write("\n")
    marker.unlink()
    print(
        json.dumps(
            dict(
                output=str(output),
                source_commit=commit,
                artifacts=artifacts,
                release_pass=False,
            )
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument(
        "--revision",
        default="HEAD",
        help="Committed revision containing this exact builder",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="New directory for source, wheels and their manifest",
    )
    args = parser.parse_args()
    repository = Path(
        git(Path(__file__).resolve().parent, "rev-parse", "--show-toplevel")
    )
    build(repository, args.revision, args.output.resolve())
