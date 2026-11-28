from __future__ import annotations

from pathlib import Path

import torch
from safetensors.torch import load_file

from lite_paged_infer.model.config import ModelConfig
from lite_paged_infer.model.llama import DecoderCausalLM


def load_hf_state_dict(model_dir: str | Path) -> dict[str, torch.Tensor]:
    """Load all .safetensors shard files from a HuggingFace local directory."""
    model_path = Path(model_dir)
    safetensor_files = sorted(model_path.glob("*.safetensors"))
    if not safetensor_files:
        raise FileNotFoundError(f"No .safetensors files found in {model_path}")
    state_dict: dict[str, torch.Tensor] = {}
    for file in safetensor_files:
        state_dict.update(load_file(str(file), device="cpu"))
    return state_dict


def load_hf_weights(
    model_dir: str | Path,
    device: torch.device | str = "cuda",
    dtype: torch.dtype = torch.float16,
) -> DecoderCausalLM:
    """Instantiate DecoderCausalLM from a HuggingFace Llama/Qwen2 directory."""
    model_path = Path(model_dir)
    config = ModelConfig.from_hf_json(model_path / "config.json")
    model = DecoderCausalLM(config)
    state_dict = load_hf_state_dict(model_path)

    if config.tie_word_embeddings and "lm_head.weight" not in state_dict:
        state_dict["lm_head.weight"] = state_dict["model.embed_tokens.weight"]

    missing, unexpected = model.load_state_dict(state_dict, strict=True)
    if missing or unexpected:
        raise RuntimeError(f"State dict mismatch: missing={missing}, unexpected={unexpected}")

    if config.tie_word_embeddings:
        model.lm_head.weight = model.model.embed_tokens.weight
    return model.to(device=device, dtype=dtype).eval()
