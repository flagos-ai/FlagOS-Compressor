"""Calibrate the wholly BF16 random fixture using its stored norm dtype.

Transformers 5.19 promotes norms to FP32 on load and its DeepSeek forward then
passes FP32 activations to BF16 Linear. This fixture-only wrapper restores the
actual stored BF16 parameters. It must never cast production mixed-dtype models.
"""

from pathlib import Path
import torch
from safetensors import safe_open
from flagos_compressor.calibration import modeling
from flagos_compressor.cli.main import main


original_load = modeling.load_transformers_model


def load_fixture(path, **kwargs):
    model, tokenizer = original_load(path, **kwargs)
    assert model.config.hidden_size == 256 and model.config.vocab_size == 128
    assert model.config.num_hidden_layers == 3
    assert sum(p.numel() for p in model.parameters()) < 100_000_000
    for file in Path(path).glob("*.safetensors"):
        with safe_open(file, framework="pt", device="cpu") as checkpoint:
            for name in checkpoint.keys():
                tensor = checkpoint.get_tensor(name)
                if tensor.is_floating_point():
                    assert tensor.dtype == torch.bfloat16, name
    model.bfloat16()
    return model, tokenizer


if __name__ == "__main__":
    modeling.load_transformers_model = load_fixture
    main()
