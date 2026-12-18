"""Preserve DeepSeek V4.1's residual streams and per-layer Engram lookups."""

from contextlib import ExitStack, contextmanager

import torch
from torch import nn


ENGRAM_ROWS = "_flagos_v41_engram_rows"


def is_v41_decoder(module: nn.Module) -> bool:
    cls = type(module)
    return cls.__name__ == "DeepseekV41DecoderLayer" and cls.__module__.startswith(
        "transformers.models.deepseek_v41."
    )


def _norm_output_dtype(_module, args, kwargs, output):
    hidden = args[0] if args else kwargs["hidden_states"]
    return output.to(hidden.dtype)


def preserve_norm_activation_dtype(model: nn.Module) -> None:
    """Keep FP32 RMSNorm weights while feeding A16 projections their input dtype."""
    for module in model.modules():
        cls = type(module)
        if (
            cls.__name__ == "DeepseekV41RMSNorm"
            and cls.__module__.startswith("transformers.models.deepseek_v41.")
            and module.weight.dtype == torch.float32
        ):
            # The final multiplication by the FP32 parameter promotes the
            # activation, which otherwise fails at the next BF16 projection.
            module.register_forward_hook(_norm_output_dtype, with_kwargs=True)


@contextmanager
def capture_engram_rows(model: nn.Module, first_layer: nn.Module):
    """Collect the rows gathered before the first decoder call, once per sample."""
    if not is_v41_decoder(first_layer):
        yield None
        return

    backbones = [
        module
        for module in model.modules()
        if type(module).__name__ == "DeepseekV41TextModel"
    ]
    if len(backbones) != 1:
        raise ValueError("Expected a single DeepSeek V4.1 text backbone")
    tables = backbones[0].engram_tables
    rows = {}

    def take_rows():
        if len(rows) != len(tables):
            raise RuntimeError(
                "Missing DeepSeek V4.1 Engram lookups. Disable asynchronous "
                "Engram prefetch for sequential calibration."
            )
        captured = rows.copy()
        rows.clear()
        return captured

    with ExitStack() as stack:
        for key, table in tables.items():

            def record(_table, _args, output, index=int(key)):
                rows[index] = output.detach().cpu()

            stack.enter_context(table.register_forward_hook(record))
        yield take_rows


def next_layer_sample(layer, output, args, kwargs, shared):
    """Only the completed pass publishes new shared attention state."""
    if not isinstance(output, tuple) or len(output) != 2 or len(args) != 4:
        raise RuntimeError("Unexpected DeepSeek V4.1 decoder input or output")
    hidden, pre_mix = output
    next_rows = kwargs[ENGRAM_ROWS].get(layer.layer_idx + 1)
    next_args = (hidden.detach().cpu(), pre_mix.detach().cpu(), next_rows, args[3])
    return next_args, {**kwargs, "shared": shared}
