from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
import torch.nn.functional as F

from lite_paged_infer.model.config import ModelConfig

if TYPE_CHECKING:
    from lite_paged_infer.kv_cache.cache_pool import (
        PagedBatchMetadata,
        PagedKVCachePool,
        StaticKVCachePool,
    )


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (Llama / Qwen2 style)."""

    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x: torch.Tensor, use_triton: bool = False) -> torch.Tensor:
        if use_triton:
            from lite_paged_infer.kernels.triton_rmsnorm import triton_rms_norm

            return triton_rms_norm(x, self.weight, self.eps)
        input_dtype = x.dtype
        x_fp32 = x.to(torch.float32)
        variance = x_fp32.pow(2).mean(dim=-1, keepdim=True)
        normed = x_fp32 * torch.rsqrt(variance + self.eps)
        return (self.weight * normed.to(self.weight.dtype)).to(input_dtype)


class RotaryEmbedding(nn.Module):
    """Precomputed Rotary Position Embeddings supporting arbitrary position_ids."""

    def __init__(
        self,
        head_dim: int,
        max_position_embeddings: int = 4096,
        base: float = 10000.0,
    ) -> None:
        super().__init__()
        self.head_dim = head_dim
        self.max_position_embeddings = max_position_embeddings
        self.base = base

        inv_freq = 1.0 / (
            base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._build_cache(max_position_embeddings, device=inv_freq.device)

    def _build_cache(self, seq_len: int, device: torch.device) -> None:
        t = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq.to(device))
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)
        self.max_seq_len_cached = seq_len

    def get_cos_sin(
        self, position_ids: torch.Tensor, max_pos_hint: int | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (cos, sin) indexed by arbitrary integer position_ids."""
        if max_pos_hint is not None:
            max_pos = max_pos_hint + 1
        elif self.cos_cached.device == position_ids.device and position_ids.numel() <= self.max_seq_len_cached:
            # Fast path when device already matches and cache covers standard positions;
            # rebuild only if max exceeds cache.
            max_pos = int(position_ids.max().item()) + 1 if position_ids.numel() > 0 else 1
        else:
            max_pos = int(position_ids.max().item()) + 1 if position_ids.numel() > 0 else 1
        if max_pos > self.max_seq_len_cached or self.cos_cached.device != position_ids.device:
            new_limit = max(max_pos, self.max_seq_len_cached)
            self._build_cache(new_limit, device=position_ids.device)
        return self.cos_cached[position_ids], self.sin_cached[position_ids]


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply RoPE to q and k for either [T, H, D] ragged or [B, S, H, D] dense layouts."""
    cos = cos.unsqueeze(-2).to(q.dtype)
    sin = sin.unsqueeze(-2).to(q.dtype)
    q_embed = (q * cos) + (_rotate_half(q) * sin)
    k_embed = (k * cos) + (_rotate_half(k) * sin)
    return q_embed, k_embed


class SwiGLU(nn.Module):
    """SwiGLU Feed-Forward Network."""

    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class CausalSelfAttention(nn.Module):
    """Grouped-Query Attention supporting dense, static-cache, and paged-cache backends."""

    def __init__(self, config: ModelConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.num_kv_groups = config.num_kv_groups
        assert config.head_dim is not None
        self.head_dim = config.head_dim
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.q_proj = nn.Linear(
            config.hidden_size, self.num_heads * self.head_dim, bias=config.attention_bias
        )
        self.k_proj = nn.Linear(
            config.hidden_size, self.num_kv_heads * self.head_dim, bias=config.attention_bias
        )
        self.v_proj = nn.Linear(
            config.hidden_size, self.num_kv_heads * self.head_dim, bias=config.attention_bias
        )
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, config.hidden_size, bias=False)

    def _project_qkv(
        self,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor,
        rotary_emb: RotaryEmbedding,
        cos_sin: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        lead_shape = hidden_states.shape[:-1]
        q = self.q_proj(hidden_states).view(*lead_shape, self.num_heads, self.head_dim)
        k = self.k_proj(hidden_states).view(*lead_shape, self.num_kv_heads, self.head_dim)
        v = self.v_proj(hidden_states).view(*lead_shape, self.num_kv_heads, self.head_dim)
        cos, sin = cos_sin if cos_sin is not None else rotary_emb.get_cos_sin(position_ids)
        q, k = apply_rotary_emb(q, k, cos, sin)
        return q, k, v

    def _expand_kv(self, x: torch.Tensor) -> torch.Tensor:
        """Expand [B, H_kv, S, D] -> [B, H_q, S, D] for GQA."""
        if self.num_kv_groups == 1:
            return x
        bsz, _, seq_len, dim = x.shape
        x = x[:, :, None, :, :].expand(bsz, self.num_kv_heads, self.num_kv_groups, seq_len, dim)
        return x.reshape(bsz, self.num_heads, seq_len, dim)

    def forward_dense(
        self,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor,
        rotary_emb: RotaryEmbedding,
        attention_mask: torch.Tensor | None = None,
        cos_sin: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Standard dense causal attention on [B, S, hidden_size] (no KV cache)."""
        bsz, seq_len, _ = hidden_states.shape
        q, k, v = self._project_qkv(hidden_states, position_ids, rotary_emb, cos_sin=cos_sin)

        q = q.transpose(1, 2)  # [B, H_q, S, D]
        k = self._expand_kv(k.transpose(1, 2))
        v = self._expand_kv(v.transpose(1, 2))

        if attention_mask is None:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=self.scale)
        else:
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=attention_mask, scale=self.scale)

        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, self.num_heads * self.head_dim)
        return self.o_proj(out)

    def forward_static_cache(
        self,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor,
        rotary_emb: RotaryEmbedding,
        static_pool: StaticKVCachePool,
        slot_indices: torch.Tensor,
        write_start: int,
        kv_valid_mask: torch.Tensor,
        cos_sin: tuple[torch.Tensor, torch.Tensor] | None = None,
        precomputed_attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Static pre-allocated KV cache attention for [B, S_q, hidden_size]."""
        bsz, q_len, _ = hidden_states.shape
        q, k, v = self._project_qkv(hidden_states, position_ids, rotary_emb, cos_sin=cos_sin)

        static_pool.write_step(self.layer_idx, slot_indices, write_start, k, v)
        total_kv_len = write_start + q_len
        k_full, v_full = static_pool.read_prefix(self.layer_idx, slot_indices, total_kv_len)

        q_t = q.transpose(1, 2)  # [B, H_q, S_q, D]
        k_t = self._expand_kv(k_full.transpose(1, 2))  # [B, H_q, S_kv, D]
        v_t = self._expand_kv(v_full.transpose(1, 2))

        if precomputed_attn_mask is not None:
            safe_mask = precomputed_attn_mask
        else:
            valid_kv = kv_valid_mask[:, :total_kv_len]
            if q_len == 1:
                attn_mask = valid_kv[:, None, None, :]
            else:
                q_pos = torch.arange(write_start, total_kv_len, device=hidden_states.device)[:, None]
                k_pos = torch.arange(total_kv_len, device=hidden_states.device)[None, :]
                causal = k_pos <= q_pos
                attn_mask = valid_kv[:, None, None, :] & causal[None, None, :, :]
            has_valid_key = attn_mask.any(dim=-1, keepdim=True)
            safe_mask = torch.where(has_valid_key, attn_mask, torch.ones_like(attn_mask))

        out = F.scaled_dot_product_attention(q_t, k_t, v_t, attn_mask=safe_mask, scale=self.scale)
        out = out.transpose(1, 2).contiguous().view(bsz, q_len, self.num_heads * self.head_dim)
        return self.o_proj(out)

    def forward_paged(
        self,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor,
        rotary_emb: RotaryEmbedding,
        paged_pool: PagedKVCachePool,
        batch_meta: PagedBatchMetadata,
        cos_sin: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_triton: bool = False,
        use_flash_decoding: bool = True,
    ) -> torch.Tensor:
        """Varlen ragged attention over non-contiguous physical KV blocks."""
        from lite_paged_infer.kv_cache.cache_pool import paged_attention_varlen

        q, k, v = self._project_qkv(hidden_states, position_ids, rotary_emb, cos_sin=cos_sin)
        paged_pool.write_tokens(self.layer_idx, k, v, batch_meta.slot_mapping)
        k_scales = paged_pool.k_scales[self.layer_idx] if paged_pool.k_scales is not None else None
        v_scales = paged_pool.v_scales[self.layer_idx] if paged_pool.v_scales is not None else None
        attn_out = paged_attention_varlen(
            q=q,
            k_cache=paged_pool.k_cache[self.layer_idx],
            v_cache=paged_pool.v_cache[self.layer_idx],
            batch_meta=batch_meta,
            scale=self.scale,
            use_triton=use_triton,
            k_scales=k_scales,
            v_scales=v_scales,
            use_flash_decoding=use_flash_decoding,
        )
        attn_out = attn_out.reshape(hidden_states.shape[0], self.num_heads * self.head_dim)
        return self.o_proj(attn_out)
