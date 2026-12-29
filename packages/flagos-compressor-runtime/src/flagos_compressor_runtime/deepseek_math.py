"""Bounded eager BF16 attention math for the external DeepSeek-V4 adapter.

Queries are tiled to avoid materializing a sequence-by-candidates-by-head-dim
history tensor for the whole prefill. Weight projections remain owned by FL.
"""

import torch


def rotate_tail(values, positions, cos_sin_cache, rope_dim):
    cos, sin = cos_sin_cache[positions].float().chunk(2, dim=-1)
    while cos.ndim < values.ndim:
        cos, sin = cos.unsqueeze(-2), sin.unsqueeze(-2)
    tail = values[..., -rope_dim:].float()
    even, odd = tail[..., ::2], tail[..., 1::2]
    rotated = torch.stack((even * cos - odd * sin, odd * cos + even * sin), dim=-1).flatten(-2)
    return torch.cat((values[..., :-rope_dim], rotated.to(values.dtype)), dim=-1)


def paged_rows(cache, block_table, requests, logical_rows, block_size):
    pages = block_table[requests[:, None], logical_rows // block_size].long()
    return cache[pages.clamp_min(0), logical_rows % block_size], pages >= 0


def rank_compressed(q, weights, positions, requests, cache, block_table,
                    block_size, candidate_count, topk, tile=32):
    """BF16 indexer keys, FP32 scores, causal top-k with invalid -1 slots."""
    topk = min(topk, candidate_count)
    result = torch.empty((len(q), topk), dtype=torch.long, device=q.device)
    candidates = torch.arange(candidate_count, device=q.device)[None, :]
    for start in range(0, len(q), tile):
        end = min(start + tile, len(q))
        rows = candidates.expand(end - start, -1)
        keys, present = paged_rows(cache, block_table, requests[start:end], rows, block_size)
        valid = present & (rows < (positions[start:end, None] + 1) // 4)
        scores = (q[start:end].float() @ keys.float().transpose(-1, -2)).relu()
        scores *= q.shape[-1] ** -0.5
        scores = (scores * (weights[start:end].float() * q.shape[-2] ** -0.5)[..., None]).sum(-2)
        scores.masked_fill_(~valid, -torch.inf)
        selected = scores.topk(topk, dim=-1).indices
        result[start:end] = selected.masked_fill(~valid.gather(1, selected), -1)
    return result


def sparse_attention(q, positions, requests, *, swa_cache, swa_blocks,
                     swa_block_size, window_size, sink, scale,
                     compressed_cache=None, compressed_blocks=None,
                     compressed_block_size=None, compress_ratio=1,
                     candidates=None, tile=32):
    """Paged SWA + selected compressed keys with the learned attention sink."""
    output = torch.empty_like(q)
    offsets = torch.arange(window_size - 1, -1, -1, device=q.device)
    for start in range(0, len(q), tile):
        end = min(start + tile, len(q))
        local_positions, local_requests = positions[start:end], requests[start:end]
        history_positions = local_positions[:, None] - offsets[None, :]
        history, present = paged_rows(swa_cache, swa_blocks, local_requests,
                                     history_positions.clamp_min(0), swa_block_size)
        valid = present & (history_positions >= 0)
        if compressed_cache is not None:
            selected = candidates[start:end]
            compressed, present = paged_rows(compressed_cache, compressed_blocks,
                local_requests, selected.clamp_min(0), compressed_block_size)
            compressed_valid = (present & (selected >= 0)
                                & (selected < (local_positions[:, None] + 1) // compress_ratio))
            history = torch.cat((compressed, history), dim=1)
            valid = torch.cat((compressed_valid, valid), dim=1)
        scores = (q[start:end].float() @ history.float().transpose(-1, -2)) * scale
        scores.masked_fill_(~valid[:, None, :], -torch.inf)
        local_sink = sink.float()[None, :, None]
        maximum = torch.maximum(scores.amax(-1, keepdim=True), local_sink)
        probabilities = torch.exp(scores - maximum) * valid[:, None, :]
        denominator = probabilities.sum(-1, keepdim=True) + torch.exp(local_sink - maximum)
        output[start:end] = ((probabilities @ history.float()) / denominator).to(q.dtype)
    return output
