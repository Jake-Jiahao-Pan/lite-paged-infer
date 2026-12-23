from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
import torch.nn.functional as F

from lite_paged_infer.kernels import (
    TRITON_AVAILABLE,
    quantize_weight_int4_asym_coalesced,
    quantize_weight_int8_per_channel,
    triton_fp16_fused_gate_up_silu,
    triton_fp16_linear_add_rmsnorm,
    triton_fp16_linear_evict,
    triton_fused_add_rms_norm_inplace,
    triton_fused_qkv_rope_and_kv_write,
    triton_rms_norm,
    triton_silu_and_mul,
    triton_w4a16_fused_gate_up_silu,
    triton_w4a16_linear,
    triton_w4a16_linear_add_rmsnorm,
    triton_w8a16_fused_gate_up_silu,
    triton_w8a16_linear,
    triton_w8a16_linear_add_rmsnorm,
)
from lite_paged_infer.kv_cache.cache_pool import get_hadamard_matrix, paged_attention_varlen
from lite_paged_infer.model.config import ModelConfig


def _linear_op(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None = None,
    w8: torch.Tensor | None = None,
    w8_s: torch.Tensor | None = None,
) -> torch.Tensor:
    if w8 is not None and w8_s is not None and w8.device == x.device:
        return triton_w8a16_linear(x, w8, w8_s, bias=bias)
    assert weight is not None
    return F.linear(x, weight, bias)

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
        if use_triton and TRITON_AVAILABLE and x.is_cuda:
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
        self._cos_typed: torch.Tensor | None = None
        self._sin_typed: torch.Tensor | None = None
        self._typed_dtype: torch.dtype | None = None
        self._typed_device: torch.device | None = None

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
        self._cos_typed = None
        self._sin_typed = None
        self._typed_dtype = None
        self._typed_device = None

    def get_cos_sin(
        self,
        position_ids: torch.Tensor,
        max_pos_hint: int | None = None,
        dtype: torch.dtype | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (cos, sin) indexed by arbitrary integer position_ids."""
        if max_pos_hint is not None:
            max_pos = max_pos_hint + 1
        elif self.cos_cached.device == position_ids.device and position_ids.numel() <= self.max_seq_len_cached:
            max_pos = int(position_ids.max().item()) + 1 if position_ids.numel() > 0 else 1
        else:
            max_pos = int(position_ids.max().item()) + 1 if position_ids.numel() > 0 else 1
        if max_pos > self.max_seq_len_cached or self.cos_cached.device != position_ids.device:
            new_limit = max(max_pos, self.max_seq_len_cached)
            self._build_cache(new_limit, device=position_ids.device)
        if dtype is None or dtype == self.cos_cached.dtype:
            return self.cos_cached[position_ids], self.sin_cached[position_ids]
        if (
            self._cos_typed is None
            or self._typed_dtype != dtype
            or self._typed_device != position_ids.device
        ):
            self._cos_typed = self.cos_cached.to(dtype=dtype)
            self._sin_typed = self.sin_cached.to(dtype=dtype)
            self._typed_dtype = dtype
            self._typed_device = position_ids.device
        assert self._cos_typed is not None and self._sin_typed is not None
        return self._cos_typed[position_ids], self._sin_typed[position_ids]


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
    if cos.dtype != q.dtype:
        cos = cos.to(q.dtype)
    if sin.dtype != q.dtype:
        sin = sin.to(q.dtype)
    cos = cos.unsqueeze(-2)
    sin = sin.unsqueeze(-2)
    q_embed = (q * cos) + (_rotate_half(q) * sin)
    k_embed = (k * cos) + (_rotate_half(k) * sin)
    return q_embed, k_embed


class SwiGLU(nn.Module):
    """SwiGLU Feed-Forward Network supporting packed FP16, fused W8A16, and AWQ W4A16."""

    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)
        self._gate_up_weight: torch.Tensor | None = None
        self._gate_up_w8: torch.Tensor | None = None
        self._gate_up_s: torch.Tensor | None = None
        self._down_w8: torch.Tensor | None = None
        self._down_s: torch.Tensor | None = None
        self._gate_up_w4: torch.Tensor | None = None
        self._gate_up_w4_s: torch.Tensor | None = None
        self._gate_up_w4_m: torch.Tensor | None = None
        self._gate_up_w4_gs: int = 32
        self._gate_up_w4_tk: int = 128
        self._down_w4: torch.Tensor | None = None
        self._down_w4_s: torch.Tensor | None = None
        self._down_w4_m: torch.Tensor | None = None
        self._down_w4_gs: int = 32
        self._down_w4_tk: int = 128
        self.register_load_state_dict_post_hook(self._invalidate_fused_weights)

    @staticmethod
    def _invalidate_fused_weights(module: "SwiGLU", _incompatible: object) -> None:
        module._gate_up_weight = None
        module._gate_up_w8 = None
        module._gate_up_s = None
        module._down_w8 = None
        module._down_s = None
        module._gate_up_w4 = None
        module._gate_up_w4_s = None
        module._gate_up_w4_m = None
        module._down_w4 = None
        module._down_w4_s = None
        module._down_w4_m = None

    def pack_fused_weights(self) -> None:
        if self._gate_up_w8 is not None or self._gate_up_w4 is not None:
            return
        w_g = self.gate_proj.weight.data
        w_u = self.up_proj.weight.data
        if (
            self._gate_up_weight is not None
            and self._gate_up_weight.device == w_g.device
            and self._gate_up_weight.dtype == w_g.dtype
        ):
            return
        inter = w_g.shape[0]
        fused = torch.cat([w_g, w_u], dim=0).contiguous()
        self._gate_up_weight = fused
        # Share storage cleanly so fused single-GEMM inference adds zero duplicate weight VRAM
        # while keeping state_dict() keys/shapes untouched.
        self.gate_proj.weight.data = fused[:inter]
        self.up_proj.weight.data = fused[inter:]

    def quantize_weights_int8(self) -> None:
        """Convert Gate+Up and Down linear weights in-place to per-channel W8A16."""
        if self._gate_up_w8 is not None:
            return
        self.pack_fused_weights()
        assert self._gate_up_weight is not None
        assert self.down_proj.weight is not None
        self._gate_up_w8, self._gate_up_s = quantize_weight_int8_per_channel(self._gate_up_weight)
        self._down_w8, self._down_s = quantize_weight_int8_per_channel(self.down_proj.weight.data)
        self._gate_up_weight = None
        self.gate_proj.register_parameter("weight", None)
        self.up_proj.register_parameter("weight", None)
        self.down_proj.register_parameter("weight", None)

    def quantize_weights_int4_awq(
        self,
        s_mlp: torch.Tensor | None = None,
        s_down: torch.Tensor | None = None,
        group_size: int = 32,
    ) -> None:
        """Apply foldable AWQ scales (if given) and pack MLP weights into coalesced W4A16."""
        if self._gate_up_w4 is not None:
            return
        w_g = (
            self.gate_proj.weight.data.to(torch.float32)
            if self.gate_proj.weight is not None
            else self._gate_up_weight[: self.gate_proj.out_features].to(torch.float32)
        )
        w_u = (
            self.up_proj.weight.data.to(torch.float32)
            if self.up_proj.weight is not None
            else self._gate_up_weight[self.gate_proj.out_features :].to(torch.float32)
        )
        assert self.down_proj.weight is not None
        w_d = self.down_proj.weight.data.to(torch.float32)
        orig_dtype = self.down_proj.weight.dtype

        if s_mlp is not None:
            w_g = w_g * s_mlp[None, :]
            w_u = w_u * s_mlp[None, :]
        if s_down is not None:
            w_u = w_u / s_down[:, None]
            w_d = w_d * s_down[None, :]

        gu_fused = torch.cat([w_g, w_u], dim=0).to(dtype=orig_dtype).contiguous()
        w_d_typed = w_d.to(dtype=orig_dtype).contiguous()

        (
            self._gate_up_w4,
            self._gate_up_w4_s,
            self._gate_up_w4_m,
            self._gate_up_w4_tk,
        ) = quantize_weight_int4_asym_coalesced(gu_fused, group_size=group_size)
        self._gate_up_w4_gs = group_size

        (
            self._down_w4,
            self._down_w4_s,
            self._down_w4_m,
            self._down_w4_tk,
        ) = quantize_weight_int4_asym_coalesced(w_d_typed, group_size=group_size)
        self._down_w4_gs = group_size

        self._gate_up_weight = None
        self._gate_up_w8 = None
        self._gate_up_s = None
        self._down_w8 = None
        self._down_s = None
        self.gate_proj.register_parameter("weight", None)
        self.up_proj.register_parameter("weight", None)
        self.down_proj.register_parameter("weight", None)

    def forward(self, x: torch.Tensor, use_triton: bool = False) -> torch.Tensor:
        if self._gate_up_w4 is not None:
            assert (
                self._gate_up_w4_s is not None
                and self._gate_up_w4_m is not None
                and self._down_w4 is not None
                and self._down_w4_s is not None
                and self._down_w4_m is not None
            )
            act = triton_w4a16_fused_gate_up_silu(
                x,
                self._gate_up_w4,
                self._gate_up_w4_s,
                self._gate_up_w4_m,
                group_size=self._gate_up_w4_gs,
                tile_k=self._gate_up_w4_tk,
            )
            return triton_w4a16_linear(
                act,
                self._down_w4,
                self._down_w4_s,
                self._down_w4_m,
                group_size=self._down_w4_gs,
                tile_k=self._down_w4_tk,
            )
        if self._gate_up_w8 is not None:
            assert self._gate_up_s is not None and self._down_w8 is not None and self._down_s is not None
            if use_triton and TRITON_AVAILABLE and x.is_cuda:
                act = triton_w8a16_fused_gate_up_silu(x, self._gate_up_w8, self._gate_up_s)
            else:
                gu = triton_w8a16_linear(x, self._gate_up_w8, self._gate_up_s)
                gate, up = gu.chunk(2, dim=-1)
                act = F.silu(gate) * up
            return triton_w8a16_linear(act, self._down_w8, self._down_s)
        if (
            self._gate_up_weight is not None
            and self._gate_up_weight.device == x.device
            and self._gate_up_weight.dtype == x.dtype
        ):
            if use_triton and TRITON_AVAILABLE and x.is_cuda:
                act = triton_fp16_fused_gate_up_silu(x, self._gate_up_weight)
            else:
                gu = F.linear(x, self._gate_up_weight)
                gate, up = gu.chunk(2, dim=-1)
                act = F.silu(gate) * up
            return self.down_proj(act)
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))

    def forward_with_add_norm(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float,
        use_triton: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run SwiGLU with fused down_proj Split-K + in-place residual add + RMSNorm."""
        if self._gate_up_w4 is not None:
            assert (
                self._gate_up_w4_s is not None
                and self._gate_up_w4_m is not None
                and self._down_w4 is not None
                and self._down_w4_s is not None
                and self._down_w4_m is not None
            )
            act = triton_w4a16_fused_gate_up_silu(
                x,
                self._gate_up_w4,
                self._gate_up_w4_s,
                self._gate_up_w4_m,
                group_size=self._gate_up_w4_gs,
                tile_k=self._gate_up_w4_tk,
            )
            return triton_w4a16_linear_add_rmsnorm(
                act,
                self._down_w4,
                self._down_w4_s,
                self._down_w4_m,
                residual,
                norm_weight,
                eps=eps,
                group_size=self._down_w4_gs,
                tile_k=self._down_w4_tk,
            )
        if self._gate_up_w8 is not None:
            assert (
                self._gate_up_s is not None
                and self._down_w8 is not None
                and self._down_s is not None
            )
            if use_triton and TRITON_AVAILABLE and x.is_cuda:
                act = triton_w8a16_fused_gate_up_silu(x, self._gate_up_w8, self._gate_up_s)
            else:
                gu = triton_w8a16_linear(x, self._gate_up_w8, self._gate_up_s)
                gate, up = gu.chunk(2, dim=-1)
                act = F.silu(gate) * up
            return triton_w8a16_linear_add_rmsnorm(
                act, self._down_w8, self._down_s, residual, norm_weight, eps=eps
            )
        if (
            self._gate_up_weight is not None
            and self._gate_up_weight.device == x.device
            and self._gate_up_weight.dtype == x.dtype
            and self.down_proj.weight is not None
        ):
            if use_triton and TRITON_AVAILABLE and x.is_cuda:
                act = triton_fp16_fused_gate_up_silu(x, self._gate_up_weight)
                return triton_fp16_linear_add_rmsnorm(
                    act, self.down_proj.weight, residual, norm_weight, eps=eps
                )
        mlp_out = self.forward(x, use_triton=use_triton)
        return triton_fused_add_rms_norm_inplace(mlp_out, residual, norm_weight, eps)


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
        self.q_dim = self.num_heads * self.head_dim
        self.kv_dim = self.num_kv_heads * self.head_dim
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.q_proj = nn.Linear(
            config.hidden_size, self.q_dim, bias=config.attention_bias
        )
        self.k_proj = nn.Linear(
            config.hidden_size, self.kv_dim, bias=config.attention_bias
        )
        self.v_proj = nn.Linear(
            config.hidden_size, self.kv_dim, bias=config.attention_bias
        )
        self.o_proj = nn.Linear(self.q_dim, config.hidden_size, bias=False)
        self._qkv_weight: torch.Tensor | None = None
        self._qkv_bias: torch.Tensor | None = None
        self._qkv_w8: torch.Tensor | None = None
        self._qkv_s: torch.Tensor | None = None
        self._o_w8: torch.Tensor | None = None
        self._o_s: torch.Tensor | None = None
        self._o_weight_had: torch.Tensor | None = None
        self._o_w8_had: torch.Tensor | None = None
        self._o_s_had: torch.Tensor | None = None
        self.register_load_state_dict_post_hook(self._invalidate_fused_weights)

    @staticmethod
    def _invalidate_fused_weights(module: "CausalSelfAttention", _incompatible: object) -> None:
        module._qkv_weight = None
        module._qkv_bias = None
        module._qkv_w8 = None
        module._qkv_s = None
        module._o_w8 = None
        module._o_s = None
        module._o_weight_had = None
        module._o_w8_had = None
        module._o_s_had = None

    def pack_fused_weights(self) -> None:
        if self._qkv_w8 is not None:
            return
        w_q = self.q_proj.weight.data
        if (
            self._qkv_weight is not None
            and self._qkv_weight.device == w_q.device
            and self._qkv_weight.dtype == w_q.dtype
        ):
            return
        fused_w = torch.cat(
            [w_q, self.k_proj.weight.data, self.v_proj.weight.data], dim=0
        ).contiguous()
        self._qkv_weight = fused_w
        self.q_proj.weight.data = fused_w[: self.q_dim]
        self.k_proj.weight.data = fused_w[self.q_dim : self.q_dim + self.kv_dim]
        self.v_proj.weight.data = fused_w[self.q_dim + self.kv_dim :]

        if self.q_proj.bias is not None:
            assert self.k_proj.bias is not None and self.v_proj.bias is not None
            fused_b = torch.cat(
                [self.q_proj.bias.data, self.k_proj.bias.data, self.v_proj.bias.data], dim=0
            ).contiguous()
            self._qkv_bias = fused_b
            self.q_proj.bias.data = fused_b[: self.q_dim]
            self.k_proj.bias.data = fused_b[self.q_dim : self.q_dim + self.kv_dim]
            self.v_proj.bias.data = fused_b[self.q_dim + self.kv_dim :]
        else:
            self._qkv_bias = None

    def prepare_hadamard_o_proj(self, enable: bool) -> None:
        """Pre-fold Walsh-Hadamard rotation H_D into o_proj so INT8-Had skips runtime V^T H."""
        if not enable:
            self._o_weight_had = None
            self._o_w8_had = None
            self._o_s_had = None
            return
        if self._o_w8_had is not None or self._o_weight_had is not None:
            return
        if self.o_proj.weight is not None:
            w_o = self.o_proj.weight.data
        elif self._o_w8 is not None and self._o_s is not None:
            w_o = self._o_w8.to(dtype=self._o_s.dtype) * self._o_s[:, None]
        else:
            return
        h_mat = get_hadamard_matrix(self.head_dim, w_o.device, w_o.dtype)
        w_had = torch.matmul(w_o.view(-1, self.num_heads, self.head_dim), h_mat).reshape(w_o.shape).contiguous()
        if self._o_w8 is not None:
            self._o_w8_had, self._o_s_had = quantize_weight_int8_per_channel(w_had)
            self._o_weight_had = None
        else:
            self._o_weight_had = w_had

    def quantize_weights_int8(self) -> None:
        """Convert QKV and O_proj linear weights in-place to per-channel W8A16."""
        if self._qkv_w8 is not None:
            return
        self.pack_fused_weights()
        assert self._qkv_weight is not None
        assert self.o_proj.weight is not None
        self._qkv_w8, self._qkv_s = quantize_weight_int8_per_channel(self._qkv_weight)
        self._o_w8, self._o_s = quantize_weight_int8_per_channel(self.o_proj.weight.data)
        if self._o_weight_had is not None:
            self._o_w8_had, self._o_s_had = quantize_weight_int8_per_channel(self._o_weight_had)
            self._o_weight_had = None
        self._qkv_weight = None
        self.q_proj.register_parameter("weight", None)
        self.k_proj.register_parameter("weight", None)
        self.v_proj.register_parameter("weight", None)
        self.o_proj.register_parameter("weight", None)

    def _has_had_folded_o(self) -> bool:
        return self._o_w8_had is not None or self._o_weight_had is not None

    def project_o(self, attn_out: torch.Tensor, use_had_folded: bool = False) -> torch.Tensor:
        x = attn_out.reshape(attn_out.shape[0], self.q_dim)
        if use_had_folded and self._has_had_folded_o():
            return _linear_op(x, self._o_weight_had, None, self._o_w8_had, self._o_s_had)
        return _linear_op(x, self.o_proj.weight, None, self._o_w8, self._o_s)

    def project_o_with_add_norm(
        self,
        attn_out: torch.Tensor,
        residual: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float,
        use_had_folded: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run o_proj with fused Split-K + in-place residual add + RMSNorm."""
        x = attn_out.reshape(attn_out.shape[0], self.q_dim)
        if use_had_folded and self._has_had_folded_o():
            w_fp, w8, w8_s = self._o_weight_had, self._o_w8_had, self._o_s_had
        else:
            w_fp, w8, w8_s = self.o_proj.weight, self._o_w8, self._o_s
        if w8 is not None and w8_s is not None and w8.device == x.device:
            return triton_w8a16_linear_add_rmsnorm(x, w8, w8_s, residual, norm_weight, eps=eps)
        assert w_fp is not None
        return triton_fp16_linear_add_rmsnorm(x, w_fp, residual, norm_weight, eps=eps)

    def _project_qkv(
        self,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor,
        rotary_emb: RotaryEmbedding,
        cos_sin: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        lead_shape = hidden_states.shape[:-1]
        if self._qkv_w8 is not None or (
            self._qkv_weight is not None
            and self._qkv_weight.device == hidden_states.device
            and self._qkv_weight.dtype == hidden_states.dtype
        ):
            qkv = _linear_op(hidden_states, self._qkv_weight, self._qkv_bias, self._qkv_w8, self._qkv_s)
            q_flat, k_flat, v_flat = qkv.split([self.q_dim, self.kv_dim, self.kv_dim], dim=-1)
            q = q_flat.view(*lead_shape, self.num_heads, self.head_dim)
            k = k_flat.view(*lead_shape, self.num_kv_heads, self.head_dim)
            v = v_flat.view(*lead_shape, self.num_kv_heads, self.head_dim)
        else:
            q = self.q_proj(hidden_states).view(*lead_shape, self.num_heads, self.head_dim)
            k = self.k_proj(hidden_states).view(*lead_shape, self.num_kv_heads, self.head_dim)
            v = self.v_proj(hidden_states).view(*lead_shape, self.num_kv_heads, self.head_dim)
        cos, sin = (
            cos_sin
            if cos_sin is not None
            else rotary_emb.get_cos_sin(position_ids, dtype=hidden_states.dtype)
        )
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
        return _linear_op(out, self.o_proj.weight, None, self._o_w8, self._o_s)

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
        return _linear_op(out, self.o_proj.weight, None, self._o_w8, self._o_s)

    def can_triton_fused_qkv(self, hidden_states: torch.Tensor, paged_pool: PagedKVCachePool) -> bool:
        has_qkv = self._qkv_w8 is not None or (
            self._qkv_weight is not None
            and self._qkv_weight.device == hidden_states.device
            and self._qkv_weight.dtype == hidden_states.dtype
        )
        if not (has_qkv and TRITON_AVAILABLE and hidden_states.is_cuda):
            return False
        if paged_pool.kv_quant != "int8_had":
            return True
        return (
            hidden_states.dtype in (torch.float16, torch.bfloat16)
            and self.head_dim >= 32
            and paged_pool.num_scale_groups > 1
            and self._has_had_folded_o()
        )

    def project_qkv_rope_write_triton(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        paged_pool: PagedKVCachePool,
        slot_mapping: torch.Tensor,
        out_q: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run single-GEMM QKV projection + fused Triton RoPE, optional Hadamard & KV scatter."""
        qkv = _linear_op(hidden_states, self._qkv_weight, self._qkv_bias, self._qkv_w8, self._qkv_s)
        k_scales = paged_pool.k_scales[self.layer_idx] if paged_pool.k_scales is not None else None
        v_scales = paged_pool.v_scales[self.layer_idx] if paged_pool.v_scales is not None else None
        had_mat = (
            get_hadamard_matrix(self.head_dim, qkv.device, qkv.dtype)
            if paged_pool.kv_quant == "int8_had"
            else None
        )
        return triton_fused_qkv_rope_and_kv_write(
            qkv=qkv,
            cos=cos,
            sin=sin,
            slot_mapping=slot_mapping,
            k_cache=paged_pool.k_cache[self.layer_idx],
            v_cache=paged_pool.v_cache[self.layer_idx],
            num_q_heads=self.num_heads,
            num_kv_heads=self.num_kv_heads,
            head_dim=self.head_dim,
            k_scales=k_scales,
            v_scales=v_scales,
            hadamard_mat=had_mat,
            group_size=paged_pool.quant_group_size,
            out_q=out_q,
        )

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
        add_norm: tuple[torch.Tensor, torch.Tensor, float] | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Varlen ragged attention over non-contiguous physical KV blocks."""
        is_had = paged_pool.kv_quant == "int8_had"
        k_scales = paged_pool.k_scales[self.layer_idx] if paged_pool.k_scales is not None else None
        v_scales = paged_pool.v_scales[self.layer_idx] if paged_pool.v_scales is not None else None

        used_fused_had = False
        if use_triton and self.can_triton_fused_qkv(hidden_states, paged_pool):
            cos, sin = (
                cos_sin
                if cos_sin is not None
                else rotary_emb.get_cos_sin(position_ids, dtype=hidden_states.dtype)
            )
            q = self.project_qkv_rope_write_triton(
                hidden_states=hidden_states,
                cos=cos,
                sin=sin,
                paged_pool=paged_pool,
                slot_mapping=batch_meta.slot_mapping,
            )
            used_fused_had = is_had
        else:
            q, k, v = self._project_qkv(hidden_states, position_ids, rotary_emb, cos_sin=cos_sin)
            if is_had:
                h_mat = get_hadamard_matrix(self.head_dim, q.device, q.dtype)
                q = q @ h_mat
                k = k @ h_mat
                v = v @ h_mat
            paged_pool.write_tokens(self.layer_idx, k, v, batch_meta.slot_mapping)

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
        if not used_fused_had and is_had:
            h_mat = get_hadamard_matrix(self.head_dim, attn_out.device, attn_out.dtype)
            attn_out = attn_out @ h_mat
        if add_norm is not None:
            residual, norm_w, eps = add_norm
            return self.project_o_with_add_norm(
                attn_out, residual, norm_w, eps, use_had_folded=used_fused_had
            )
        return self.project_o(attn_out, use_had_folded=used_fused_had)
