"""Exercise the locked allocator and FL block operations, including aliases."""

import pytest
import torch

pytest.importorskip("vllm")
pytest.importorskip("vllm_fl")

from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    KVCacheGroupSpec,
    KVCacheTensor,
    MLAAttentionSpec,
    SlidingWindowMLASpec,
)
from vllm.v1.kv_cache_layout import KVCacheLayout
from vllm_fl.kv_cache.ascend.hybrid import copy_block_planes, zero_block_planes

from flagos_compressor_runtime.deepseek_cache import allocate_mla_cache
from flagos_compressor_runtime.deepseek_specs import CompressorStateSpec


@pytest.mark.parametrize("ratios", [[0, 4, 128], [0, 0] + [4, 128] * 20 + [4]])
def test_repeated_deepseek_layers_keep_each_compressor_layout(ratios):
    from vllm.v1.core.kv_cache_utils import (
        _get_kv_cache_groups_uniform_page_size,
        unify_kv_cache_spec_page_size,
    )

    specs = {}
    for index, ratio in enumerate(ratios):
        prefix = f"model.layers.{index}.attn"
        specs[prefix + ".swa"] = SlidingWindowMLASpec(
            block_size=256,
            num_kv_heads=1,
            head_size=512,
            dtype=torch.bfloat16,
            sliding_window=4096,
            model_version="deepseek_v4",
            alignment=512,
        )
        if ratio == 0:
            continue
        specs[prefix] = MLAAttentionSpec(
            block_size=256,
            num_kv_heads=1,
            head_size=512,
            dtype=torch.bfloat16,
            tokens_per_state=ratio,
            model_version="deepseek_v4",
            alignment=512,
        )
        specs[prefix + ".state"] = CompressorStateSpec(
            block_size=4 if ratio == 4 else 8,
            num_kv_heads=1,
            head_size=2048 if ratio == 4 else 1024,
            dtype=torch.float32,
            sliding_window=4096,
            alignment=512,
        )
        if ratio == 4:
            specs[prefix + ".indexer"] = MLAAttentionSpec(
                block_size=256,
                num_kv_heads=1,
                head_size=128,
                dtype=torch.bfloat16,
                tokens_per_state=4,
                alignment=512,
            )
            specs[prefix + ".indexer.state"] = CompressorStateSpec(
                block_size=4,
                num_kv_heads=1,
                head_size=512,
                dtype=torch.float32,
                sliding_window=4096,
                alignment=512,
            )
    unified = unify_kv_cache_spec_page_size(specs)
    groups = _get_kv_cache_groups_uniform_page_size(unified)
    seen = set()
    for group in groups:
        for name in group.layer_names:
            assert name not in seen
            seen.add(name)
            planned = group.kv_cache_spec
            for field in (
                "head_size",
                "dtype",
                "block_size",
                "tokens_per_state",
                "page_size_bytes",
                "sliding_window",
            ):
                assert getattr(planned, field, None) == getattr(
                    unified[name], field, None
                ), (name, field)
    assert seen == set(specs)
    blocks = len(groups) + 1
    page = groups[0].kv_cache_spec.page_size_bytes
    size = max(len(group.layer_names) for group in groups) * blocks * page
    config = KVCacheConfig(
        num_blocks=blocks,
        kv_cache_tensors=[
            KVCacheTensor(
                size=size,
                layers=group.layer_names,
                layer_stride=blocks * page,
                block_stride=page,
            )
            for group in groups
        ],
        kv_cache_groups=groups,
    )
    views, _ = allocate_mla_cache(config, torch.device("cpu"), KVCacheLayout.LBNHC)
    for group_id, group in enumerate(groups, 1):
        for name in group.layer_names:
            assert views[name].shape[-1] == specs[name].head_size
            views[name][group_id].fill_(group_id)
    for group_id, group in enumerate(groups, 1):
        for name in group.layer_names:
            assert torch.all(views[name][group_id] == group_id)


@pytest.mark.parametrize("device", ["cpu", "npu"])
@pytest.mark.parametrize(
    "ratio,state", [(1, False), (4, False), (128, False), (1, True)]
)
def test_compressed_and_state_cache_preserves_shared_block_ownership(
    device, ratio, state
):
    if device == "npu":
        pytest.importorskip("torch_npu")
        if not torch.npu.is_available():
            pytest.skip("No NPU")
    dtype = torch.float32 if state else torch.bfloat16
    kwargs = dict(
        block_size=4 if state else 256,
        num_kv_heads=1,
        head_size=24,
        dtype=dtype,
        tokens_per_state=ratio,
        alignment=512,
    )
    spec = (
        SlidingWindowMLASpec(**kwargs, sliding_window=4096)
        if state
        else MLAAttentionSpec(**kwargs)
    )
    page = spec.page_size_bytes
    blocks = 5
    # Two groups alias one allocation. The second group reuses exactly the
    # same layer ranges; no duplicate copy may overwrite a swap's sources.
    config = KVCacheConfig(
        num_blocks=blocks,
        kv_cache_tensors=[
            KVCacheTensor(
                size=2 * blocks * page,
                layers=["a", "b"],
                layer_stride=blocks * page,
                block_stride=page,
            ),
            KVCacheTensor(
                size=2 * blocks * page,
                layers=["a_alias", "b_alias"],
                layer_stride=blocks * page,
                block_stride=page,
            ),
        ],
        kv_cache_groups=[
            KVCacheGroupSpec(layer_names=["a", "b"], kv_cache_spec=spec),
            KVCacheGroupSpec(layer_names=["a_alias", "b_alias"], kv_cache_spec=spec),
        ],
    )
    views, planes = allocate_mla_cache(
        config, torch.device(device), KVCacheLayout.LBNHC
    )
    assert len(planes) == 2
    assert views["a"].data_ptr() == views["a_alias"].data_ptr()
    assert (
        views["a"].untyped_storage().data_ptr()
        == views["b"].untyped_storage().data_ptr()
    )
    assert views["a"].shape == (blocks, 1, spec.block_size // ratio, 24)
    for i, name in enumerate(("a", "b")):
        for block in range(blocks):
            views[name][block].fill_(1 + i * 10 + block)
    before = {name: views[name].clone() for name in ("a", "b")}
    copy_block_planes(planes, [(1, 3), (3, 1)])
    for name in before:
        torch.testing.assert_close(views[name][1], before[name][3], rtol=0, atol=0)
        torch.testing.assert_close(views[name][3], before[name][1], rtol=0, atol=0)
        torch.testing.assert_close(views[name][2], before[name][2], rtol=0, atol=0)
    zero_block_planes(planes, [2])
    for name in before:
        assert views[name][2].count_nonzero().item() == 0
        torch.testing.assert_close(views[name][0], before[name][0], rtol=0, atol=0)
        torch.testing.assert_close(views[name][4], before[name][4], rtol=0, atol=0)
