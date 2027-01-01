"""Atomic layer checkpoints for calibrated weights and propagated sample streams."""

from __future__ import annotations

from dataclasses import asdict, fields
import hashlib
import json
import os
from pathlib import Path
import shutil
import uuid

import torch


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(16 * 1024**2), b""):
            h.update(chunk)
    return h.hexdigest()


def calibration_identity(source, policy, batches, *, excluded_paths=()):
    """Bind recovery to source contents and the actual tokenized calibration data.

    Hashing batches supports local files, inline recipe texts and dataset names
    without assuming that ``--calibration-data`` was supplied. Output and
    checkpoint directories may be below the source but are not model inputs.
    """
    source = Path(source).resolve()
    excluded = tuple(Path(path).resolve() for path in excluded_paths)
    if any(source == path or source.is_relative_to(path) for path in excluded):
        raise ValueError(
            "Output/checkpoint directories must not contain the model source"
        )
    source_files = {}
    for path in sorted(source.rglob("*")):
        if not path.is_file() or any(path.is_relative_to(root) for root in excluded):
            continue
        relative = path.relative_to(source)
        if any(part in {".git", "__pycache__", ".cache"} for part in relative.parts):
            continue
        source_files[str(relative)] = sha256(path)
    if "config.json" not in source_files:
        raise ValueError(
            "Checkpoint recovery requires a local model source with config.json"
        )
    digest = hashlib.sha256()
    for index, batch in enumerate(batches):
        for name, tensor in sorted(batch.items()):
            header = [index, name, str(tensor.dtype), list(tensor.shape)]
            digest.update(json.dumps(header).encode("utf-8"))
            values = tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
            digest.update(values.numpy().tobytes())
    package = Path(__file__).resolve().parents[1]
    return {
        "source_files_sha256": source_files,
        "calibration_batches_sha256": digest.hexdigest(),
        "policy": json.loads(json.dumps(asdict(policy), default=str)),
        "code_sha256": {
            str(path.relative_to(package)): sha256(path)
            for path in sorted(package.rglob("*.py"))
        },
    }


def _sync_json(path, value):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w") as stream:
        json.dump(value, stream, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def _save(path, value):
    with path.open("wb") as stream:
        torch.save(value, stream)
        stream.flush()
        os.fsync(stream.fileno())


def _encode_results(results):
    return {
        name: {
            "metadata": {
                f.name: getattr(result, f.name)
                for f in fields(result)
                if f.name != "packed"
            },
            "packed_type": type(result.packed).__name__,
            "packed": {
                f.name: getattr(result.packed, f.name).detach().cpu()
                for f in fields(result.packed)
            },
        }
        for name, result in results.items()
    }


def _decode_results(values):
    from .runner import NativeQuantizedLayer, W8A8ChannelWeights
    from ..packing.autogptq import AutoGPTQPacked
    from ..packing.autoawq import AutoAWQPacked

    types = {c.__name__: c for c in [AutoGPTQPacked, AutoAWQPacked, W8A8ChannelWeights]}
    return {
        name: NativeQuantizedLayer(
            packed=types[record["packed_type"]](**record["packed"]),
            **record["metadata"],
        )
        for name, record in values.items()
    }


class LayerCheckpoints:
    """Only a closed manifest advances progress; interrupted writes are ignored.

    All packed layers and floating exceptions are retained. Only the latest
    propagated activation streams are retained to bound checkpoint disk usage.
    Identity must pin source weights, calibration data, policy and code bundle.
    """

    def __init__(self, directory, identity):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.identity = json.loads(json.dumps(identity, sort_keys=True))
        self.index_path = self.directory / "latest.json"
        self.index = {"schema": 1, "identity": self.identity, "layers": []}
        if self.index_path.exists():
            self.index = json.loads(self.index_path.read_text())
            if (
                self.index.get("schema") != 1
                or self.index.get("identity") != self.identity
            ):
                raise ValueError(
                    "Calibration checkpoint identity differs from this run"
                )

    def _load(self, record, name):
        path = self.directory / record["directory"] / name
        if sha256(path) != record["files"][name]:
            raise ValueError(f"Calibration checkpoint checksum mismatch: {path}")
        return torch.load(path, map_location="cpu", weights_only=True)

    def restore(self, layers):
        from .memory import release_finished_weights, reclaim_host_memory

        results = {}
        for index, record in enumerate(self.index["layers"]):
            layer_name, layer = layers[index]
            if record["name"] != layer_name:
                raise ValueError("Calibration checkpoint layer order changed")
            saved = self._load(record, "weights.pt")
            packed = _decode_results(saved["quantized"])
            expected_missing = {
                name[len(layer_name) + 1 :] + ".weight" for name in packed
            }
            incompatible = layer.load_state_dict(saved["floating"], strict=False)
            if (
                set(incompatible.missing_keys) != expected_missing
                or incompatible.unexpected_keys
            ):
                raise ValueError(
                    f"Calibration checkpoint state differs for {layer_name}"
                )
            release_finished_weights(layer_name, layer, packed)
            results.update(packed)
        if not self.index["layers"]:
            return None
        streams = self._load(self.index["layers"][-1], "streams.pt")
        reclaim_host_memory()
        return {
            **streams,
            "results": results,
            "completed_layers": len(self.index["layers"]),
        }

    def save(self, layer_name, layer, results, samples, fp_samples, report, awq_layers):
        number = len(self.index["layers"])
        name = f"layer-{number:04d}"
        staging = self.directory / (name + ".partial-" + uuid.uuid4().hex)
        staging.mkdir()
        removed = {key[len(layer_name) + 1 :] + ".weight" for key in results}
        floating = {
            key: tensor.detach().cpu()
            for key, tensor in layer.state_dict().items()
            if key not in removed and tensor.device.type != "meta"
        }
        try:
            _save(
                staging / "weights.pt",
                {"floating": floating, "quantized": _encode_results(results)},
            )
            _save(
                staging / "streams.pt",
                {
                    "samples": samples,
                    "fp_samples": fp_samples,
                    "report": json.loads(json.dumps(report)),
                    "awq_layers": awq_layers,
                },
            )
            record = {
                "name": layer_name,
                "directory": name,
                "files": {f: sha256(staging / f) for f in ["weights.pt", "streams.pt"]},
            }
            _sync_json(staging / "manifest.json", record)
            target = self.directory / name
            if target.exists():
                # An earlier write may have closed its directory but died before
                # committing latest.json. It was never an accepted checkpoint.
                target.rename(
                    self.directory / (name + ".uncommitted-" + uuid.uuid4().hex)
                )
            staging.rename(target)
            previous = self.index["layers"][-1] if self.index["layers"] else None
            updated = {**self.index, "layers": [*self.index["layers"], record]}
            _sync_json(self.index_path, updated)
            self.index = updated
            if previous:
                (self.directory / previous["directory"] / "streams.pt").unlink(
                    missing_ok=True
                )
        finally:
            if staging.exists():
                shutil.rmtree(staging)
