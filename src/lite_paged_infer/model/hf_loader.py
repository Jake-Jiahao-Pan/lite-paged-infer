from __future__ import annotations

from pathlib import Path

import torch
from safetensors.torch import safe_open

from lite_paged_infer.model.config import ModelConfig
from lite_paged_infer.model.layers import RotaryEmbedding
from lite_paged_infer.model.llama import DecoderCausalLM


def load_hf_state_dict(
    model_dir: str | Path,
    device: torch.device | str = "cpu",
    dtype: torch.dtype | None = None,
) -> dict[str, torch.Tensor]:
    """Load all .safetensors shard files from a HuggingFace local directory."""
    model_path = Path(model_dir)
    safetensor_files = sorted(model_path.glob("*.safetensors"))
    if not safetensor_files:
        raise FileNotFoundError(f"No .safetensors files found in {model_path}")
    state_dict: dict[str, torch.Tensor] = {}
    target_device = torch.device(device)
    for file in safetensor_files:
        # Read lazily via host mmap first so BF16->FP16 cast never doubles GPU allocation on WSL/WDDM.
        with safe_open(str(file), framework="pt", device="cpu") as handle:
            for key in handle.keys():
                tensor = handle.get_tensor(key)
                if (
                    dtype is not None
                    and tensor.dtype != dtype
                    and target_device.type == "cuda"
                    and tensor.ndim >= 2
                    and tensor.shape[0] > 16384
                ):
                    dst = torch.empty(tensor.shape, device=target_device, dtype=dtype)
                    for r0 in range(0, tensor.shape[0], 16384):
                        r1 = min(r0 + 16384, tensor.shape[0])
                        dst[r0:r1].copy_(tensor[r0:r1].to(dtype=dtype))
                    tensor = dst
                elif dtype is not None and tensor.dtype != dtype:
                    tensor = tensor.to(dtype=dtype).to(device=target_device)
                elif tensor.device != target_device:
                    tensor = tensor.to(device=target_device)
                state_dict[key] = tensor
    return state_dict


def load_hf_weights(
    model_dir: str | Path,
    device: torch.device | str = "cuda",
    dtype: torch.dtype = torch.float16,
) -> DecoderCausalLM:
    """Instantiate DecoderCausalLM on meta device and assign weights directly to target device."""
    model_path = Path(model_dir)
    config = ModelConfig.from_hf_json(model_path / "config.json")
    target_device = torch.device(device)
    with torch.device("meta"):
        model = DecoderCausalLM(config)

    state_dict = load_hf_state_dict(model_path, device=target_device, dtype=dtype)

    if config.tie_word_embeddings and "lm_head.weight" not in state_dict:
        state_dict["lm_head.weight"] = state_dict["model.embed_tokens.weight"]

    missing, unexpected = model.load_state_dict(state_dict, strict=True, assign=True)
    if missing or unexpected:
        raise RuntimeError(f"State dict mismatch: missing={missing}, unexpected={unexpected}")

    assert config.head_dim is not None
    model.model.rotary_emb = RotaryEmbedding(
        head_dim=config.head_dim,
        max_position_embeddings=config.max_position_embeddings,
        base=config.rope_theta,
    ).to(device=target_device)

    if config.tie_word_embeddings:
        model.lm_head.weight = model.model.embed_tokens.weight
    return model.eval()
