"""Verify GPTQ factorization on an actual captured Hessian or a synthetic width.

This is a numerical diagnostic, not full-model accuracy or release acceptance.
Saved Hessians must already include the calibration damping/dead-column repair.
"""

import argparse
import hashlib
import json
from pathlib import Path
import time

import torch

from flagos_compressor.quantizers.gptq import _inverse_hessian_factor


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--hessian", type=Path)
    parser.add_argument("--size", type=int, default=2048)
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type == "npu":
        import torch_npu  # noqa: F401
    accelerator = getattr(torch, device.type, None)
    if args.hessian:
        matrix = torch.load(args.hessian, map_location="cpu", weights_only=True)
        source = {"file": str(args.hessian),
                  "sha256": hashlib.sha256(args.hessian.read_bytes()).hexdigest()}
    else:
        generator = torch.Generator().manual_seed(42)
        inputs = torch.randn(args.size, 64, generator=generator)
        matrix = inputs @ inputs.T / 64
        matrix.diagonal().add_(0.01 * matrix.diagonal().mean())
        source = {"synthetic": True, "rank_before_damping": 64, "seed": 42}
    matrix_device = matrix.to(device)
    if device.type != "cpu":
        accelerator.synchronize(device)
    started = time.monotonic()
    factor = _inverse_hessian_factor(matrix_device)
    if device.type != "cpu":
        accelerator.synchronize(device)
    elapsed = time.monotonic() - started
    assert factor.device == matrix_device.device
    actual, reference = factor.cpu().double(), matrix.double()
    size = reference.shape[0]
    columns = torch.linspace(0, size - 1, min(8, size)).long()
    expected_identity = torch.zeros(size, len(columns), dtype=torch.float64)
    expected_identity[columns, torch.arange(len(columns))] = 1
    residual = reference @ (actual.T @ actual[:, columns]) - expected_identity
    report = {
        "scope": "factorization diagnostic, not release acceptance",
        "source": source, "shape": list(matrix.shape), "device": str(device),
        "factorization_seconds": elapsed,
        "finite": bool(actual.isfinite().all()),
        "positive_diagonal": bool((actual.diagonal() > 0).all()),
        "strict_lower_nonzero": int(torch.count_nonzero(actual.tril(-1))),
        "sampled_inverse_residual_max": float(residual.abs().max()),
    }
    if size <= 5120:
        inverse = torch.linalg.solve(reference, torch.eye(size, dtype=torch.float64))
        expected = torch.linalg.cholesky(inverse).T
        report["relative_factor_error"] = float((actual - expected).norm() / expected.norm())
        report["relative_inverse_error"] = float((actual.T @ actual - inverse).norm() / inverse.norm())
    report["passed"] = (
        report["finite"] and report["positive_diagonal"]
        and report["strict_lower_nonzero"] == 0
        and report["sampled_inverse_residual_max"] < 0.005
        and report.get("relative_factor_error", 0) < 0.0005
        and report.get("relative_inverse_error", 0) < 0.0005
    )
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)
    if not report["passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
