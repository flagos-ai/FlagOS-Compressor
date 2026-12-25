import pytest
import torch

from flagos_compressor.formats.int4_pack import pack_uint4b8_int32, unpack_uint4b8_int32
from flagos_compressor.quantizers.per_channel import quantize_per_channel_int4


def test_weight_only_has_one_scale_per_output_and_packs_signed_endpoints():
    weight = torch.tensor(
        [[-8, -5, -2, -1, 0, 1, 4, 7], [0] * 8], dtype=torch.float32, requires_grad=True
    )
    codes, scale = quantize_per_channel_int4(weight)
    assert codes.dtype == torch.int8
    assert scale.dtype == torch.bfloat16 and scale.shape == (2, 1)
    assert (scale > 0).all() and not scale.requires_grad
    assert torch.equal(codes.float() * scale.float(), weight)
    assert torch.equal(unpack_uint4b8_int32(pack_uint4b8_int32(codes)), codes)


def test_sweeps_improve_correlated_channels_without_regressing_other_rows():
    rng = torch.Generator().manual_seed(42)
    weight = torch.randn(16, 17, generator=rng)
    x = torch.randn(48, 17, generator=rng)
    x[:, 1::2] = x[:, :1].clone()
    initial, scale = quantize_per_channel_int4(weight, x, sweeps=0)
    refined, new_scale = quantize_per_channel_int4(weight, x, block_size=3)
    assert torch.equal(new_scale, scale)
    assert torch.equal(initial, (weight / scale).round().clamp(-8, 7).to(torch.int8))

    # Independently reconstruct the dynamic A8 second moment and the solver's
    # BF16 matrix product. A partial last block must also be considered.
    step = x.abs().amax(1, keepdim=True) / 127
    xq = (x / step).round().clamp(-127, 127) * step
    gram = (xq.T / len(x)) @ xq
    gram.diagonal().add_(gram.diagonal().mean() * (1.4 * 96 / (96 + len(x)) + 0.01))

    def loss(codes):
        error = codes.float() * scale.float() - weight
        return ((error.bfloat16() @ gram.bfloat16()).float() * error).sum(-1)

    before, after = loss(initial), loss(refined)
    assert (after <= before + 1e-6).all()
    assert (after < before - 1e-4).any()


def test_expert_batch_matches_unpadded_rows_and_preserves_prior():
    rng = torch.Generator().manual_seed(17)
    w = torch.randn(2, 11, 16, generator=rng).bfloat16()
    x = torch.randn(2, 16, 16, generator=rng).bfloat16()
    x[0, 7:] = 0
    x[1] = 0
    pool = torch.randn(2, 64, 16, generator=rng)
    prior = pool.mT @ pool / 64
    original = prior.clone()
    q, s = quantize_per_channel_int4(w, x, shared_gram=prior)
    assert (q.shape, s.shape) == (w.shape, (2, 11, 1))
    for i, length in enumerate((7, 1)):
        qi, si = quantize_per_channel_int4(w[i], x[i, :length], shared_gram=prior[i])
        assert torch.equal(q[i], qi) and torch.equal(s[i], si)
    assert torch.equal(prior, original)
    # An expert with no active tokens uses the entire shared prior.
    cold = quantize_per_channel_int4(w, x, shared_gram=prior[1], local_weight=0)
    assert torch.equal(q[1], cold[0][1]) and torch.equal(s[1], cold[1][1])


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"inputs": torch.ones(2, 9)}, "input width"),
        ({"inputs": torch.ones(2, 3, 8)}, "batch"),
        ({"inputs": torch.full((3, 8), torch.nan)}, "NaN"),
        ({"shared_gram": torch.eye(8)}, "requires calibration"),
        ({"inputs": torch.ones(2, 8), "shared_gram": torch.eye(4)}, "shared_gram"),
        ({"damping": float("inf")}, "damping"),
        ({"local_weight": 1.1}, "local_weight"),
        ({"sweeps": -1}, "sweeps"),
        ({"block_size": 0}, "block_size"),
    ],
)
def test_invalid_calibration_settings(kwargs, message):
    with pytest.raises(ValueError, match=message):
        quantize_per_channel_int4(torch.ones(5, 8), **kwargs)


@pytest.mark.parametrize(
    "w",
    [
        torch.empty(0, 4),
        torch.ones(4),
        torch.ones(4, 5).int(),
        torch.full((1, 8), torch.inf),
    ],
)
def test_invalid_weight(w):
    with pytest.raises(ValueError):
        quantize_per_channel_int4(w)
