"""Collect ERNIE 5.5 routed inputs during a caller-controlled BF16 prefill.

Use inside the model worker that sees the full latent vectors and router scores
(typically rank 0). Run representative calibration prompts in eager mode, with
evaluation examples excluded. The caller owns the model, tokenizer and prompts.

    from pathlib import Path
    from capture import capture_routed_inputs

    with capture_routed_inputs(model, Path("calibration")):
        for batch in calibration_batches:
            run_prefill(batch)

The default limit keeps about 13 GiB of CPU tensors for all 42 MoE layers.
The output directory must be new. Pass it to quantize.py with --calibration.
"""

from __future__ import annotations

import hashlib
import re
from contextlib import ExitStack, contextmanager
from pathlib import Path

import torch
from safetensors.torch import save_file


class _Reservoir:
    """Keep the highest random priorities independently of routing decisions."""

    def __init__(self, name: str, capacity: int):
        self.capacity = capacity
        seed = int(hashlib.sha256(name.encode()).hexdigest()[:12], 16)
        self.rng = torch.Generator(device="cpu").manual_seed(seed)
        self.rows = None
        self.keys = torch.empty(0, dtype=torch.float64, device="cpu")

    @torch.no_grad()
    def collect(self, module, args, kwargs):
        x = kwargs.get("hidden_states", args[0] if args else None)
        scores = kwargs.get("router_logits", args[1] if len(args) > 1 else None)
        if (
            x is None
            or scores is None
            or x.ndim < 2
            or x.shape[:-1] != scores.shape[:-1]
        ):
            raise ValueError("Expected aligned hidden states and router scores")
        if not x.numel():
            return
        rows = torch.cat([x.float(), scores.float()], dim=-1).flatten(0, -2)
        keys = torch.rand(
            len(rows), dtype=torch.float64, device="cpu", generator=self.rng
        )
        priorities, keep = torch.topk(keys, min(self.capacity, len(rows)), sorted=False)
        selected = rows[keep.to(rows.device)].cpu()
        if not torch.isfinite(selected).all():
            raise ValueError("Non-finite calibration rows")
        if self.rows is None:
            self.rows, self.keys = selected, priorities
            return
        keys = torch.cat([self.keys, priorities])
        self.keys, keep = torch.topk(keys, min(self.capacity, len(keys)))
        self.rows = torch.cat([self.rows, selected])[keep]


@contextmanager
def capture_routed_inputs(
    model: torch.nn.Module, output: Path, *, capacity: int = 32768
):
    """Sample rows before expert dispatch, preserving the pre-bias router scores."""
    if not 0 < capacity <= 32768:
        raise ValueError("capacity must be between 1 and 32768")
    if output.exists():
        raise FileExistsError(output)
    banks = {}
    with ExitStack() as stack:
        for name, module in model.named_modules():
            if re.fullmatch(r"model\.layers\.\d+\.ffn\.experts", name):
                key = name.removesuffix(".experts") + ".routed_inputs_and_scores"
                bank = banks[key] = _Reservoir(key, capacity)
                hook = module.register_forward_pre_hook(bank.collect, with_kwargs=True)
                stack.callback(hook.remove)
        if not banks:
            raise ValueError("No ERNIE routed expert modules found")
        yield

    if any(bank.rows is None for bank in banks.values()):
        raise ValueError("Some routed experts received no prefill inputs")
    output.mkdir(parents=True)
    for key, bank in banks.items():
        order = bank.keys.argsort(descending=True)
        save_file({"inputs": bank.rows[order]}, output / f"{key}.safetensors")
