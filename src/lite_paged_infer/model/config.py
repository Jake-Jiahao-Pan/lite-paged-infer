from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class ModelConfig:
    """Configuration for Llama / Qwen2-style Decoder-only Transformers."""

    vocab_size: int = 32000
    hidden_size: int = 512
    intermediate_size: int = 1408
    num_hidden_layers: int = 8
    num_attention_heads: int = 8
    num_key_value_heads: int = 2
    max_position_embeddings: int = 4096
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    tie_word_embeddings: bool = True
    attention_bias: bool = False
    bos_token_id: int = 1
    eos_token_id: int = 2
    head_dim: int | None = None

    def __post_init__(self) -> None:
        if self.head_dim is None:
            if self.hidden_size % self.num_attention_heads != 0:
                raise ValueError(
                    f"hidden_size ({self.hidden_size}) must be divisible by "
                    f"num_attention_heads ({self.num_attention_heads})"
                )
            self.head_dim = self.hidden_size // self.num_attention_heads
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError(
                f"num_attention_heads ({self.num_attention_heads}) must be divisible by "
                f"num_key_value_heads ({self.num_key_value_heads})"
            )

    @property
    def num_kv_groups(self) -> int:
        return self.num_attention_heads // self.num_key_value_heads

    @classmethod
    def tiny_test(cls) -> "ModelConfig":
        """Fast synthetic config for unit tests and correctness parity."""
        return cls(
            vocab_size=1024,
            hidden_size=128,
            intermediate_size=384,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=512,
            rms_norm_eps=1e-6,
            rope_theta=10000.0,
            tie_word_embeddings=True,
            attention_bias=False,
        )

    @classmethod
    def qwen2_5_0_5b(cls) -> "ModelConfig":
        """Architecture matching Qwen2.5-0.5B (fits comfortably on 8GB GPUs)."""
        return cls(
            vocab_size=151936,
            hidden_size=896,
            intermediate_size=4864,
            num_hidden_layers=24,
            num_attention_heads=14,
            num_key_value_heads=2,
            max_position_embeddings=32768,
            rms_norm_eps=1e-6,
            rope_theta=1000000.0,
            tie_word_embeddings=True,
            attention_bias=True,
            bos_token_id=151643,
            eos_token_id=151645,
        )

    @classmethod
    def qwen2_5_1_5b(cls) -> "ModelConfig":
        """Architecture matching Qwen2.5-1.5B (fits on 8GB GPUs in fp16)."""
        return cls(
            vocab_size=151936,
            hidden_size=1536,
            intermediate_size=8960,
            num_hidden_layers=28,
            num_attention_heads=12,
            num_key_value_heads=2,
            max_position_embeddings=32768,
            rms_norm_eps=1e-6,
            rope_theta=1000000.0,
            tie_word_embeddings=True,
            attention_bias=True,
            bos_token_id=151643,
            eos_token_id=151645,
        )

    @classmethod
    def from_hf_json(cls, config_path: str | Path) -> "ModelConfig":
        """Load ModelConfig from a HuggingFace config.json file."""
        data: dict[str, Any] = json.loads(Path(config_path).read_text(encoding="utf-8"))
        model_type = data.get("model_type", "llama")
        default_attn_bias = model_type in {"qwen2", "qwen3"}
        eos = data.get("eos_token_id", 2)
        if isinstance(eos, list):
            eos = int(eos[0])
        return cls(
            vocab_size=int(data["vocab_size"]),
            hidden_size=int(data["hidden_size"]),
            intermediate_size=int(data["intermediate_size"]),
            num_hidden_layers=int(data["num_hidden_layers"]),
            num_attention_heads=int(data["num_attention_heads"]),
            num_key_value_heads=int(data.get("num_key_value_heads", data["num_attention_heads"])),
            max_position_embeddings=int(data.get("max_position_embeddings", 4096)),
            rms_norm_eps=float(data.get("rms_norm_eps", 1e-6)),
            rope_theta=float(data.get("rope_theta", 10000.0)),
            tie_word_embeddings=bool(data.get("tie_word_embeddings", False)),
            attention_bias=bool(data.get("attention_bias", default_attn_bias)),
            bos_token_id=int(data.get("bos_token_id", 1) or 1),
            eos_token_id=int(eos),
            head_dim=data.get("head_dim"),
        )
