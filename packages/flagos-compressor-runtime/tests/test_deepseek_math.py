"""Dense independent oracles for paged long-context and mixed-request math."""

import pytest
import torch

from flagos_compressor_runtime.deepseek_math import (
    paged_rows, rank_compressed, rotate_tail, sparse_attention,
)


@pytest.fixture(params=["cpu", "npu"], autouse=True)
def math_device(request):
    if request.param == "npu":
        pytest.importorskip("torch_npu")
        if not torch.npu.is_available():
            pytest.skip("No NPU")
    with torch.device(request.param):
        yield


def paged(dense, block_size):
    requests, length, width = dense.shape
    blocks = (length + block_size - 1) // block_size
    table = (torch.randperm(requests * blocks) + 1).reshape(requests, blocks)
    cache = torch.full((requests * blocks + 1, block_size, width), 77, dtype=dense.dtype)
    for request in range(requests):
        positions = torch.arange(length)
        cache[table[request, positions // block_size], positions % block_size] = dense[request]
    return cache, table


def test_indexer_selects_ranked_candidates_beyond_512_with_causal_mask():
    torch.manual_seed(31)
    keys = torch.randn(2, 1024, 8).bfloat16()
    cache, table = paged(keys, 16)
    positions = torch.tensor([0, 3, 127, 128, 2047, 2051, 4095])
    requests = torch.tensor([0, 1, 0, 1, 0, 1, 0])
    q = torch.randn(len(positions), 4, 8).bfloat16()
    weights = torch.randn(len(positions), 4).bfloat16()
    actual = rank_compressed(q, weights, positions, requests, cache, table, 16, 1024, 512, tile=2)
    for row, (position, request) in enumerate(zip(positions.tolist(), requests.tolist())):
        count = (position + 1) // 4
        scores = torch.einsum('hd,nd->hn', q[row].float(), keys[request].float()).relu()
        scores = (scores * weights[row].float()[:, None]).sum(0) / (8 * 4) ** 0.5
        scores[count:] = -torch.inf
        expected = scores.topk(512).indices
        expected[expected >= count] = -1
        assert set(actual[row].tolist()) == set(expected.tolist())
    assert (actual[-1] >= 512).any()
    assert (actual[0] == -1).all()


@pytest.mark.parametrize('ratio', [1, 4, 128])
@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_paged_attention_matches_dense_history_and_sink_across_requests(ratio, dtype):
    torch.manual_seed(45)
    length, heads, width = 512, 3, 8
    positions = torch.tensor([0, 3, 127, 128, 255, 256, 511])
    requests = torch.tensor([1, 0, 1, 0, 1, 0, 1])
    dense = torch.randn(2, length, width).to(dtype)
    cache, table = paged(dense, 32)
    q = torch.randn(len(positions), heads, width).to(dtype)
    sink = torch.tensor([-0.5, 0.2, 0.9])
    kwargs = {}
    if ratio > 1:
        compressed = torch.randn(2, length // ratio, width).to(dtype)
        compressed_cache, compressed_table = paged(compressed, 4)
        # Include future and -1 entries: neither can contribute to attention.
        candidates = torch.stack([torch.randperm(length // ratio)[:min(8, length // ratio)] for _ in positions])
        candidates[:, -1] = -1
        kwargs = dict(compressed_cache=compressed_cache, compressed_blocks=compressed_table,
                      compressed_block_size=4, compress_ratio=ratio, candidates=candidates)
    actual = sparse_attention(q, positions, requests, swa_cache=cache, swa_blocks=table,
        swa_block_size=32, window_size=128, sink=sink, scale=width**-0.5, tile=2, **kwargs)
    for row, (position, request) in enumerate(zip(positions.tolist(), requests.tolist())):
        history = dense[request, max(0, position - 127):position + 1]
        if ratio > 1:
            selected = candidates[row]
            selected = selected[(selected >= 0) & (selected < (position + 1) // ratio)]
            history = torch.cat((compressed[request, selected], history))
        scores = (q[row].float() @ history.float().T) / width**0.5
        probabilities = torch.cat((scores, sink[:, None]), dim=1).softmax(-1)[:, :-1]
        expected = (probabilities @ history.float()).to(dtype)
        torch.testing.assert_close(actual[row], expected, atol=2e-3 if dtype==torch.bfloat16 else 1e-6,
                                   rtol=0.01 if dtype==torch.bfloat16 else 1e-5)


def test_partial_rope_preserves_unrotated_channels():
    torch.manual_seed(8)
    values = torch.randn(3, 2, 8).bfloat16()
    angles = torch.randn(10, 2)
    cache = torch.cat((angles.cos(), angles.sin()), dim=-1)
    positions = torch.tensor([0, 4, 9])
    result = rotate_tail(values, positions, cache, 4)
    torch.testing.assert_close(result[..., :4], values[..., :4], rtol=0, atol=0)
    pairs = torch.view_as_complex(values[..., 4:].float().reshape(3, 2, 2, 2))
    expected = torch.view_as_real(pairs * torch.polar(torch.ones_like(angles[positions]), angles[positions])[:, None]).flatten(-2)
    torch.testing.assert_close(result[..., 4:], expected.bfloat16())


def test_missing_page_is_reported_even_when_placeholder_contains_values():
    cache = torch.ones(1, 4, 8)
    rows, present = paged_rows(cache, torch.tensor([[-1]]), torch.tensor([0]), torch.tensor([[2]]), 4)
    assert rows.sum() == 8
    assert not present.any()
