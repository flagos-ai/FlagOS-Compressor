import pytest
import torch

import flagos_compressor.quantizers.gptq as gptq_module
from flagos_compressor.quantizers.gptq import (
    GPTQQuantizer, _blocked_cholesky, _blocked_triangular_inverse,
    _inverse_hessian_factor, cholesky_lower,
)


@pytest.mark.skipif(
    not torch.cuda.is_available() or not torch.version.hip,
    reason="requires a HIP accelerator",
)
def test_triton_cholesky_partial_tile(monkeypatch):
    monkeypatch.delenv("FLAGOS_COMPRESSOR_CHOLESKY_IMPL", raising=False)
    matrix = torch.eye(33, device="cuda")
    matrix[0, -1] = matrix[-1, 0] = 0.5
    factor = cholesky_lower(matrix)
    torch.testing.assert_close(factor @ factor.T, matrix)


@pytest.mark.skipif(
    not torch.cuda.is_available() or not torch.version.hip,
    reason="requires a HIP accelerator",
)
def test_triton_cholesky_multiple_tiles_and_tail(monkeypatch):
    monkeypatch.setenv("FLAGOS_COMPRESSOR_CHOLESKY_IMPL", "triton")
    generator = torch.Generator(device="cuda").manual_seed(97)
    inputs = torch.randn(97, 128, generator=generator, device="cuda")
    matrix = inputs @ inputs.T / inputs.shape[1]
    matrix.diagonal().add_(0.01 * matrix.diagonal().mean())
    original = matrix.clone()

    factor = cholesky_lower(matrix)

    residual = (factor @ factor.T - matrix).norm() / matrix.norm()
    assert residual.item() < 1e-4
    assert torch.count_nonzero(factor.triu(1)) == 0
    assert torch.all(factor.diagonal() > 0)
    torch.testing.assert_close(matrix, original, rtol=0, atol=0)


def test_unknown_cholesky_implementation(monkeypatch):
    monkeypatch.setenv("FLAGOS_COMPRESSOR_CHOLESKY_IMPL", "typo")
    with pytest.raises(ValueError, match="Unknown Cholesky implementation"):
        _inverse_hessian_factor(torch.eye(2))
@pytest.mark.parametrize("size,block_size", [(17, 8), (64, 16), (65, 16)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_blocked_cholesky_matches_independent_factor(size, block_size, dtype):
    generator = torch.Generator().manual_seed(42)
    inputs = torch.randn(size, 16, generator=generator, dtype=dtype)
    matrix = inputs @ inputs.T / 16
    matrix.diagonal().add_(0.01 * matrix.diagonal().mean())
    original = matrix.clone()

    actual = _blocked_cholesky(matrix, block_size)
    expected = torch.linalg.cholesky(matrix.double())

    tolerance = 5e-5 if dtype == torch.float32 else 1e-11
    assert (actual.double() - expected).norm() / expected.norm() < tolerance
    assert (actual @ actual.T - matrix).norm() / matrix.norm() < tolerance
    assert torch.count_nonzero(actual.triu(1)) == 0
    torch.testing.assert_close(matrix, original, rtol=0, atol=0)


def test_blocked_cholesky_rejects_non_positive_later_block():
    with pytest.raises(torch.linalg.LinAlgError):
        _blocked_cholesky(torch.diag(torch.tensor([1., 1., 1., -1.])), 2)


@pytest.mark.parametrize("size,block_size", [(17, 8), (64, 16), (65, 16)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_blocked_inverse_factor_matches_independent_inverse(size, block_size, dtype):
    generator = torch.Generator().manual_seed(42)
    inputs = torch.randn(size, 16, generator=generator, dtype=dtype)
    matrix = inputs @ inputs.T / 16
    matrix.diagonal().add_(0.01 * matrix.diagonal().mean())
    upper = _blocked_cholesky(matrix.flip((-2, -1)), block_size).flip((-2, -1))
    original = upper.clone()

    factor = _blocked_triangular_inverse(upper, block_size)
    inverse = torch.linalg.solve(matrix.double(), torch.eye(size, dtype=torch.float64))
    expected = torch.linalg.cholesky(inverse).T

    tolerance = 5e-5 if dtype == torch.float32 else 1e-11
    assert (factor.double() - expected).norm() / expected.norm() < tolerance
    assert (factor.double().T @ factor.double() - inverse).norm() / inverse.norm() < tolerance
    assert torch.count_nonzero(factor.tril(-1)) == 0
    torch.testing.assert_close(upper, original, rtol=0, atol=0)


@pytest.mark.parametrize("size", [513, 2048])
def test_npu_large_hessian_factor_matches_cpu_oracle(size):
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("NPU unavailable")
    generator = torch.Generator().manual_seed(42)
    inputs = torch.randn(size, 64, generator=generator)
    hessian = inputs @ inputs.T / 64
    hessian.diagonal().add_(0.01 * hessian.diagonal().mean())
    actual = _inverse_hessian_factor(hessian.to("npu"))
    assert actual.device.type == "npu"
    inverse = torch.linalg.solve(hessian.double(), torch.eye(size, dtype=torch.float64))
    expected = torch.linalg.cholesky(inverse).T
    actual = actual.cpu().double()
    assert (actual - expected).norm() / expected.norm() < 5e-4
    assert (actual.T @ actual - inverse).norm() / inverse.norm() < 5e-4


@pytest.mark.parametrize("size,samples", [(17, 34), (64, 16), (129, 258)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_reverse_factor_matches_inverse_and_preserves_column_order(size, samples, dtype):
    generator = torch.Generator().manual_seed(42)
    inputs = torch.randn(size, samples, generator=generator, dtype=dtype)
    hessian = inputs @ inputs.T / samples
    hessian.diagonal().add_(0.01 * hessian.diagonal().mean())
    original = hessian.clone()

    factor = _inverse_hessian_factor(hessian)

    # Independent double-precision inverse, including rank-deficient inputs
    # made positive definite by GPTQ's usual damping.
    inverse = torch.linalg.solve(
        hessian.double(), torch.eye(size, dtype=torch.float64)
    )
    expected = torch.linalg.cholesky(inverse).T
    tolerance = 5e-5 if dtype == torch.float32 else 1e-11
    assert ((factor.double() - expected).norm() / expected.norm()) < tolerance
    assert ((factor.double().T @ factor.double() - inverse).norm() / inverse.norm()) < tolerance
    assert torch.count_nonzero(factor.tril(-1)) == 0
    assert torch.all(factor.diagonal() > 0)
    torch.testing.assert_close(hessian, original, rtol=0, atol=0)


def test_reverse_factor_does_not_call_explicit_inverse(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Explicit inverse must not be used")

    monkeypatch.setattr(torch, "cholesky_inverse", forbidden)
    monkeypatch.setattr(torch, "cholesky_solve", forbidden)
    monkeypatch.setattr(torch.linalg, "inv", forbidden)
    hessian = torch.tensor([[4.0, 1.0], [1.0, 3.0]])

    factor = _inverse_hessian_factor(hessian)

    torch.testing.assert_close(
        factor.T @ factor @ hessian, torch.eye(2), rtol=1e-5, atol=1e-6
    )


def test_non_positive_hessian_keeps_actionable_error():
    with pytest.raises(RuntimeError, match="increase damp_percent"):
        _inverse_hessian_factor(torch.diag(torch.tensor([1.0, -1.0])))


def _legacy_factor(hessian):
    factor = torch.linalg.cholesky(hessian)
    return torch.linalg.cholesky(torch.cholesky_inverse(factor), upper=True)


@pytest.fixture(params=["cpu", "cuda", "npu"])
def device(request):
    if request.param == "npu":
        pytest.importorskip("torch_npu")
    if request.param != "cpu" and not getattr(torch, request.param).is_available():
        pytest.skip(f"{request.param} is unavailable")
    return request.param


@pytest.mark.parametrize("bits,desc_act,static_groups", [(4, False, False), (4, True, True), (8, True, False)])
def test_gptq_matches_legacy_without_cholesky_inverse(monkeypatch, device, bits, desc_act, static_groups):
    generator = torch.Generator().manual_seed(7)
    weight = torch.randn(8, 16, generator=generator)
    inputs = torch.randn(2, 32, 16, generator=generator)
    inputs[..., 3] = 0  # Exercise dead-column repair before damping.
    options = dict(group_size=8, block_size=8, desc_act=desc_act, static_groups=static_groups)
    # Compare the factorization change on the same device: existing CPU/NPU
    # numerical differences are independent of the inverse implementation.
    with monkeypatch.context() as baseline_patch:
        baseline_patch.setattr(
            gptq_module,
            "_inverse_hessian_factor",
            _legacy_factor,
        )
        baseline = GPTQQuantizer(weight.to(device), bits=bits)
        baseline.add_batch(inputs.to(device))
        expected = baseline.quantize(**options)

    def forbidden(*args, **kwargs):
        raise AssertionError("GPTQ must not call cholesky_inverse")

    monkeypatch.setattr(torch, "cholesky_inverse", forbidden)
    quantizer = GPTQQuantizer(weight.to(device), bits=bits)
    quantizer.add_batch(inputs.to(device))
    actual = quantizer.quantize(**options)

    assert actual.weight.device.type == device
    torch.testing.assert_close(actual.weight.cpu(), expected.weight.cpu(), rtol=2e-5, atol=2e-6)
    torch.testing.assert_close(actual.scales.cpu(), expected.scales.cpu(), rtol=2e-5, atol=2e-6)
    torch.testing.assert_close(actual.zeros.cpu(), expected.zeros.cpu(), rtol=0, atol=0)
    torch.testing.assert_close(actual.g_idx.cpu(), expected.g_idx.cpu(), rtol=0, atol=0)


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf")])
def test_nonfinite_triangular_solution_is_rejected(monkeypatch, bad_value):
    monkeypatch.setattr(torch.linalg, "solve_triangular",
                        lambda a, b, **kwargs: torch.full_like(b, bad_value))
    with pytest.raises(RuntimeError, match="increase damp_percent"):
        _inverse_hessian_factor(torch.eye(2))


@pytest.mark.parametrize("operation", ["cholesky", "solve_triangular"])
def test_device_errors_keep_the_original_diagnostic(monkeypatch, operation):
    error = RuntimeError("test backend does not implement this operation")

    def unsupported(*args, **kwargs):
        raise error

    monkeypatch.setattr(torch.linalg, operation, unsupported)
    with pytest.raises(RuntimeError) as raised:
        _inverse_hessian_factor(torch.eye(2))
    assert raised.value is error


@pytest.mark.parametrize("module,operation,stage,error", [
    (torch.linalg, "cholesky", "Cholesky", torch.linalg.LinAlgError("INVALID ADDRESS ACCESS")),
    (torch.linalg, "solve_triangular", "triangular solve", RuntimeError("KERNEL VMFault")),
    (torch, "isfinite", "finite check", RuntimeError("kernel vmfault")),
])
def test_memory_faults_are_identified(monkeypatch, module, operation, stage, error):
    def unsupported(*args, **kwargs):
        raise error

    monkeypatch.setenv("FLAGOS_COMPRESSOR_CHOLESKY_IMPL", "blocked")
    monkeypatch.setattr(module, operation, unsupported)
    with pytest.raises(RuntimeError, match="Device memory fault") as raised:
        _inverse_hessian_factor(torch.eye(2))
    assert raised.value.__cause__ is error
    diagnostic = str(raised.value)
    assert f"({stage})" in diagnostic
    assert "device=cpu, shape=(2, 2), dtype=torch.float32, implementation=blocked" in diagnostic
    assert str(error) in diagnostic
