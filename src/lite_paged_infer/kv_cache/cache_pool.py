from __future__ import annotations

from dataclasses import dataclass
import math

import torch
import torch.nn.functional as F

from lite_paged_infer.kernels import (
    TRITON_AVAILABLE,
    triton_paged_decode_attention,
    triton_paged_prefill_attention,
)
from lite_paged_infer.model.config import ModelConfig


_HADAMARD_CACHE: dict[tuple[int, str, torch.dtype], torch.Tensor] = {}


def get_hadamard_matrix(
    head_dim: int, device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    """Build or fetch cached normalized Walsh-Hadamard matrix H (H @ H.T = I) for head_dim."""
    key = (head_dim, str(device), dtype)
    cached = _HADAMARD_CACHE.get(key)
    if cached is not None:
        return cached
    if head_dim <= 0 or (head_dim & (head_dim - 1)) != 0:
        mat = torch.eye(head_dim, device=device, dtype=dtype)
        _HADAMARD_CACHE[key] = mat
        return mat
    h = torch.tensor([[1.0]], device=device, dtype=torch.float32)
    while h.shape[0] < head_dim:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    mat = (h / math.sqrt(head_dim)).to(dtype=dtype).contiguous()
    _HADAMARD_CACHE[key] = mat
    return mat


def quantize_kv_int8(
    x: torch.Tensor,
    scale_dtype: torch.dtype = torch.float16,
    group_size: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-token-per-head or group-wise INT8 quantization for KV [..., H_kv, D]."""
    x_f32 = x.to(torch.float32)
    if group_size is None or group_size >= x.shape[-1]:
        max_abs = x_f32.abs().amax(dim=-1, keepdim=True)
        scales = (max_abs / 127.0).clamp_min(1e-8)
        q = torch.clamp(torch.round(x_f32 / scales), -127.0, 127.0).to(torch.int8)
        return q, scales.squeeze(-1).to(scale_dtype)

    head_dim = x.shape[-1]
    if head_dim % group_size != 0:
        raise ValueError(f"head_dim={head_dim} must be divisible by group_size={group_size}")
    num_groups = head_dim // group_size
    x_g = x_f32.view(*x.shape[:-1], num_groups, group_size)
    max_abs = x_g.abs().amax(dim=-1, keepdim=True)
    scales = (max_abs / 127.0).clamp_min(1e-8)
    q = torch.clamp(torch.round(x_g / scales), -127.0, 127.0).to(torch.int8).view(x.shape)
    return q, scales.squeeze(-1).to(scale_dtype)


def dequantize_kv_int8(
    q: torch.Tensor, scales: torch.Tensor, out_dtype: torch.dtype
) -> torch.Tensor:
    """Dequantize INT8 KV tensor [..., H_kv, D] from per-head or group-wise scales."""
    if scales.ndim == q.ndim - 1:
        return (q.to(torch.float32) * scales.to(torch.float32).unsqueeze(-1)).to(out_dtype)
    num_groups = scales.shape[-1]
    group_size = q.shape[-1] // num_groups
    q_g = q.to(torch.float32).view(*q.shape[:-1], num_groups, group_size)
    return (q_g * scales.to(torch.float32).unsqueeze(-1)).view(q.shape).to(out_dtype)


@dataclass
class PagedBatchMetadata:
    """Tensor metadata describing one mixed prefill + decode step in PagedLLMEngine."""

    slot_mapping: torch.Tensor          # [total_tokens], int64
    sample_indices: torch.Tensor        # [num_sampled_seqs], int64
    prefill_q_lens: list[int]
    prefill_kv_lens: list[int]
    prefill_block_tables: torch.Tensor  # [num_prefill, max_prefill_blocks], int64
    decode_block_tables: torch.Tensor   # [num_decode, max_decode_blocks], int64
    decode_context_lens: torch.Tensor   # [num_decode], int64
    decode_invalid_mask: torch.Tensor | None = None  # [num_decode, max_kv_len], bool
    prefill_masks: list[torch.Tensor | None] | None = None
    prefill_q_starts_t: torch.Tensor | None = None
    prefill_q_lens_t: torch.Tensor | None = None
    prefill_kv_lens_t: torch.Tensor | None = None
    max_prefill_q_len: int = 0
    max_pos_hint: int | None = None
    all_decode_sampled: bool = False
    total_prefill_tokens: int = -1

    @property
    def num_prefill(self) -> int:
        return len(self.prefill_q_lens)

    @property
    def num_decode(self) -> int:
        return int(self.decode_context_lens.numel())

    def ensure_prefill_tensors(self) -> None:
        """Build step-level GPU prefill shape descriptors once per forward pass."""
        if self.num_prefill > 0 and self.prefill_q_lens_t is None:
            device = self.slot_mapping.device
            starts: list[int] = []
            acc = 0
            for q_len in self.prefill_q_lens:
                starts.append(acc)
                acc += q_len
            self.prefill_q_starts_t = torch.tensor(starts, dtype=torch.long, device=device)
            self.prefill_q_lens_t = torch.tensor(
                self.prefill_q_lens, dtype=torch.long, device=device
            )
            self.prefill_kv_lens_t = torch.tensor(
                self.prefill_kv_lens, dtype=torch.long, device=device
            )
            self.max_prefill_q_len = max(self.prefill_q_lens)

    def ensure_attention_masks(self, block_size: int) -> None:
        """Build step-level decode and prefill masks once per forward pass (shared across layers)."""
        if self.num_decode > 0 and self.decode_invalid_mask is None:
            max_kv_len = int(self.decode_block_tables.shape[1]) * block_size
            kv_pos = torch.arange(max_kv_len, device=self.decode_context_lens.device)[None, :]
            self.decode_invalid_mask = kv_pos >= self.decode_context_lens[:, None]

        if self.num_prefill > 0 and self.prefill_masks is None:
            masks: list[torch.Tensor | None] = []
            device = self.slot_mapping.device
            for q_len, kv_len in zip(self.prefill_q_lens, self.prefill_kv_lens):
                prefix_len = kv_len - q_len
                if prefix_len == 0:
                    masks.append(None)
                else:
                    q_pos = torch.arange(prefix_len, kv_len, device=device)[:, None]
                    k_pos = torch.arange(kv_len, device=device)[None, :]
                    masks.append((k_pos <= q_pos)[None, None, :, :])
            self.prefill_masks = masks


class PagedKVCachePool:
    """Contiguous GPU physical block pool supporting fp16/fp32 and symmetric INT8 KV storage."""

    def __init__(
        self,
        config: ModelConfig,
        num_blocks: int,
        block_size: int = 16,
        device: torch.device | str = "cuda",
        dtype: torch.dtype = torch.float16,
        kv_quant: str = "none",
        extra_blocks: int = 0,
    ) -> None:
        assert config.head_dim is not None
        if kv_quant not in ("none", "int8", "int8_had"):
            raise ValueError(
                f"Unsupported kv_quant={kv_quant!r}, expected 'none', 'int8', or 'int8_had'"
            )

        self.num_layers = config.num_hidden_layers
        self.num_blocks = num_blocks
        self.extra_blocks = extra_blocks
        self.scratch_block_id = num_blocks if extra_blocks > 0 else None
        self.block_size = block_size
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.device = torch.device(device)
        self.dtype = dtype
        self.kv_quant = kv_quant
        self.quant_group_size = (
            16
            if (kv_quant == "int8_had" and self.head_dim >= 16 and self.head_dim % 16 == 0)
            else self.head_dim
        )
        self.num_scale_groups = self.head_dim // self.quant_group_size

        physical_blocks = num_blocks + extra_blocks
        is_int8 = kv_quant in ("int8", "int8_had")
        storage_dtype = torch.int8 if is_int8 else dtype
        shape = (physical_blocks, block_size, self.num_kv_heads, self.head_dim)
        self.k_cache = [
            torch.zeros(shape, device=self.device, dtype=storage_dtype)
            for _ in range(self.num_layers)
        ]
        self.v_cache = [
            torch.zeros(shape, device=self.device, dtype=storage_dtype)
            for _ in range(self.num_layers)
        ]

        if is_int8:
            if self.num_scale_groups == 1:
                scale_shape: tuple[int, ...] = (physical_blocks, block_size, self.num_kv_heads)
            else:
                scale_shape = (
                    physical_blocks,
                    block_size,
                    self.num_kv_heads,
                    self.num_scale_groups,
                )
            self.k_scales: list[torch.Tensor] | None = [
                torch.ones(scale_shape, device=self.device, dtype=dtype)
                for _ in range(self.num_layers)
            ]
            self.v_scales: list[torch.Tensor] | None = [
                torch.ones(scale_shape, device=self.device, dtype=dtype)
                for _ in range(self.num_layers)
            ]
        else:
            self.k_scales = None
            self.v_scales = None

    def write_tokens(
        self,
        layer_idx: int,
        k: torch.Tensor,
        v: torch.Tensor,
        slot_mapping: torch.Tensor,
    ) -> None:
        """Vectorized GPU scatter write of [total_tokens, H_kv, D] into physical block slots."""
        if slot_mapping.numel() == 0:
            return
        k_flat = self.k_cache[layer_idx].view(-1, self.num_kv_heads, self.head_dim)
        v_flat = self.v_cache[layer_idx].view(-1, self.num_kv_heads, self.head_dim)
        if self.kv_quant in ("int8", "int8_had"):
            assert self.k_scales is not None and self.v_scales is not None
            g_sz = self.quant_group_size if self.num_scale_groups > 1 else None
            k_q, k_s = quantize_kv_int8(k, scale_dtype=self.dtype, group_size=g_sz)
            v_q, v_s = quantize_kv_int8(v, scale_dtype=self.dtype, group_size=g_sz)
            k_flat[slot_mapping] = k_q
            v_flat[slot_mapping] = v_q
            if self.num_scale_groups == 1:
                self.k_scales[layer_idx].view(-1, self.num_kv_heads)[slot_mapping] = k_s
                self.v_scales[layer_idx].view(-1, self.num_kv_heads)[slot_mapping] = v_s
            else:
                self.k_scales[layer_idx].view(-1, self.num_kv_heads, self.num_scale_groups)[
                    slot_mapping
                ] = k_s
                self.v_scales[layer_idx].view(-1, self.num_kv_heads, self.num_scale_groups)[
                    slot_mapping
                ] = v_s
        else:
            k_flat[slot_mapping] = k
            v_flat[slot_mapping] = v

    def allocated_bytes(self) -> int:
        kv_bytes = sum(t.numel() * t.element_size() for t in self.k_cache) + sum(
            t.numel() * t.element_size() for t in self.v_cache
        )
        if self.k_scales is not None and self.v_scales is not None:
            kv_bytes += sum(t.numel() * t.element_size() for t in self.k_scales) + sum(
                t.numel() * t.element_size() for t in self.v_scales
            )
        return kv_bytes


class StaticKVCachePool:
    """Baseline static pre-allocated KV pool: [max_batch_size, max_model_len, H_kv, D]."""

    def __init__(
        self,
        config: ModelConfig,
        max_batch_size: int,
        max_model_len: int,
        device: torch.device | str = "cuda",
        dtype: torch.dtype = torch.float16,
    ) -> None:
        assert config.head_dim is not None
        self.num_layers = config.num_hidden_layers
        self.max_batch_size = max_batch_size
        self.max_model_len = max_model_len
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.device = torch.device(device)
        self.dtype = dtype

        shape = (max_batch_size, max_model_len, self.num_kv_heads, self.head_dim)
        self.k_cache = [
            torch.zeros(shape, device=self.device, dtype=self.dtype)
            for _ in range(self.num_layers)
        ]
        self.v_cache = [
            torch.zeros(shape, device=self.device, dtype=self.dtype)
            for _ in range(self.num_layers)
        ]

    def write_step(
        self,
        layer_idx: int,
        slot_indices: torch.Tensor,
        write_start: int,
        k: torch.Tensor,
        v: torch.Tensor,
    ) -> None:
        seq_len = k.shape[1]
        self.k_cache[layer_idx][slot_indices, write_start : write_start + seq_len] = k
        self.v_cache[layer_idx][slot_indices, write_start : write_start + seq_len] = v

    def read_prefix(
        self,
        layer_idx: int,
        slot_indices: torch.Tensor,
        total_kv_len: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            self.k_cache[layer_idx][slot_indices, :total_kv_len],
            self.v_cache[layer_idx][slot_indices, :total_kv_len],
        )

    def allocated_bytes(self) -> int:
        per_tensor = (
            self.max_batch_size
            * self.max_model_len
            * self.num_kv_heads
            * self.head_dim
            * torch.tensor([], dtype=self.dtype).element_size()
        )
        return 2 * self.num_layers * per_tensor


def _expand_kv_heads(x: torch.Tensor, num_q_heads: int) -> torch.Tensor:
    """Expand [B, H_kv, S, D] -> [B, H_q, S, D] without extra copies when H_kv == H_q."""
    bsz, num_kv_heads, seq_len, dim = x.shape
    if num_kv_heads == num_q_heads:
        return x
    groups = num_q_heads // num_kv_heads
    return x[:, :, None, :, :].expand(bsz, num_kv_heads, groups, seq_len, dim).reshape(
        bsz, num_q_heads, seq_len, dim
    )


def _paged_prefill_attention(
    q_prefill: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    prefill_q_lens: list[int],
    prefill_kv_lens: list[int],
    prefill_block_tables: torch.Tensor,
    prefill_masks: list[torch.Tensor | None] | None,
    scale: float,
    k_scales: torch.Tensor | None = None,
    v_scales: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute causal (and prefix-aware) attention for prefill segments from physical blocks."""
    _, block_size, num_kv_heads, head_dim = k_cache.shape
    num_q_heads = q_prefill.shape[1]
    outputs: list[torch.Tensor] = []

    offset = 0
    for idx, (q_len, kv_len) in enumerate(zip(prefill_q_lens, prefill_kv_lens)):
        q_seq = q_prefill[offset : offset + q_len]  # [q_len, H_q, D]
        offset += q_len

        num_needed_blocks = (kv_len + block_size - 1) // block_size
        blk_ids = prefill_block_tables[idx, :num_needed_blocks]
        k_seq = k_cache[blk_ids].reshape(-1, num_kv_heads, head_dim)[:kv_len]
        v_seq = v_cache[blk_ids].reshape(-1, num_kv_heads, head_dim)[:kv_len]
        if k_scales is not None and v_scales is not None:
            if k_scales.ndim == 3:
                ks_seq = k_scales[blk_ids].reshape(-1, num_kv_heads)[:kv_len]
                vs_seq = v_scales[blk_ids].reshape(-1, num_kv_heads)[:kv_len]
            else:
                ng = k_scales.shape[-1]
                ks_seq = k_scales[blk_ids].reshape(-1, num_kv_heads, ng)[:kv_len]
                vs_seq = v_scales[blk_ids].reshape(-1, num_kv_heads, ng)[:kv_len]
            k_seq = dequantize_kv_int8(k_seq, ks_seq, q_prefill.dtype)
            v_seq = dequantize_kv_int8(v_seq, vs_seq, q_prefill.dtype)

        q_t = q_seq.transpose(0, 1).unsqueeze(0)  # [1, H_q, q_len, D]
        k_t = _expand_kv_heads(k_seq.transpose(0, 1).unsqueeze(0), num_q_heads)
        v_t = _expand_kv_heads(v_seq.transpose(0, 1).unsqueeze(0), num_q_heads)

        prefix_len = kv_len - q_len
        if prefix_len == 0:
            attn = F.scaled_dot_product_attention(q_t, k_t, v_t, is_causal=True, scale=scale)
        else:
            mask = prefill_masks[idx] if prefill_masks is not None else None
            if mask is None:
                q_pos = torch.arange(prefix_len, kv_len, device=q_prefill.device)[:, None]
                k_pos = torch.arange(kv_len, device=q_prefill.device)[None, :]
                mask = (k_pos <= q_pos)[None, None, :, :]
            attn = F.scaled_dot_product_attention(q_t, k_t, v_t, attn_mask=mask, scale=scale)

        outputs.append(attn.squeeze(0).transpose(0, 1).contiguous())

    return torch.cat(outputs, dim=0)


def _paged_decode_attention(
    q_decode: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    decode_block_tables: torch.Tensor,
    decode_context_lens: torch.Tensor,
    decode_invalid_mask: torch.Tensor | None,
    scale: float,
    k_scales: torch.Tensor | None = None,
    v_scales: torch.Tensor | None = None,
) -> torch.Tensor:
    """Vectorized batched decode PagedAttention across all active decode sequences."""
    num_decode, num_q_heads, head_dim = q_decode.shape
    _, block_size, num_kv_heads, _ = k_cache.shape
    num_kv_groups = num_q_heads // num_kv_heads

    max_blocks = decode_block_tables.shape[1]
    max_kv_len = max_blocks * block_size

    k_gathered = k_cache[decode_block_tables].reshape(num_decode, max_kv_len, num_kv_heads, head_dim)
    v_gathered = v_cache[decode_block_tables].reshape(num_decode, max_kv_len, num_kv_heads, head_dim)
    if k_scales is not None and v_scales is not None:
        if k_scales.ndim == 3:
            ks_gathered = k_scales[decode_block_tables].reshape(num_decode, max_kv_len, num_kv_heads)
            vs_gathered = v_scales[decode_block_tables].reshape(num_decode, max_kv_len, num_kv_heads)
        else:
            ng = k_scales.shape[-1]
            ks_gathered = k_scales[decode_block_tables].reshape(num_decode, max_kv_len, num_kv_heads, ng)
            vs_gathered = v_scales[decode_block_tables].reshape(num_decode, max_kv_len, num_kv_heads, ng)
        k_gathered = dequantize_kv_int8(k_gathered, ks_gathered, q_decode.dtype)
        v_gathered = dequantize_kv_int8(v_gathered, vs_gathered, q_decode.dtype)

    # Broadcast GQA heads without duplicating KV memory
    q_g = q_decode.view(num_decode, num_kv_heads, num_kv_groups, 1, head_dim)
    k_g = k_gathered.permute(0, 2, 3, 1).unsqueeze(2)  # [D, H_kv, 1, D_h, max_kv_len]
    scores = torch.matmul(q_g, k_g) * scale             # [D, H_kv, G, 1, max_kv_len]

    if decode_invalid_mask is None:
        kv_pos = torch.arange(max_kv_len, device=q_decode.device)[None, :]
        decode_invalid_mask = kv_pos >= decode_context_lens[:, None]
    scores = scores.masked_fill(decode_invalid_mask[:, None, None, None, :], float("-inf"))

    attn = torch.softmax(scores.to(torch.float32), dim=-1).to(q_decode.dtype)
    v_g = v_gathered.permute(0, 2, 1, 3).unsqueeze(2)  # [D, H_kv, 1, max_kv_len, D_h]
    out = torch.matmul(attn, v_g)                       # [D, H_kv, G, 1, D_h]
    return out.reshape(num_decode, num_q_heads, head_dim)


def paged_attention_varlen(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    batch_meta: PagedBatchMetadata,
    scale: float,
    use_triton: bool = False,
    k_scales: torch.Tensor | None = None,
    v_scales: torch.Tensor | None = None,
    use_flash_decoding: bool = True,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Mixed prefill + decode attention over non-contiguous physical KV blocks."""
    total_prefill_tokens = batch_meta.total_prefill_tokens if batch_meta.total_prefill_tokens >= 0 else sum(batch_meta.prefill_q_lens)
    if out is not None and use_triton and TRITON_AVAILABLE:
        if batch_meta.num_prefill > 0:
            block_size = k_cache.shape[1]
            if block_size >= 16 and (block_size & (block_size - 1) == 0):
                batch_meta.ensure_prefill_tensors()
                assert batch_meta.prefill_q_starts_t is not None
                assert batch_meta.prefill_q_lens_t is not None
                assert batch_meta.prefill_kv_lens_t is not None
                triton_paged_prefill_attention(
                    q_prefill=q[:total_prefill_tokens],
                    k_cache=k_cache,
                    v_cache=v_cache,
                    prefill_q_starts=batch_meta.prefill_q_starts_t,
                    prefill_q_lens=batch_meta.prefill_q_lens_t,
                    prefill_kv_lens=batch_meta.prefill_kv_lens_t,
                    prefill_block_tables=batch_meta.prefill_block_tables,
                    max_q_len=batch_meta.max_prefill_q_len,
                    scale=scale,
                    k_scales=k_scales,
                    v_scales=v_scales,
                    out=out[:total_prefill_tokens],
                )
            else:
                if batch_meta.prefill_masks is None:
                    batch_meta.ensure_attention_masks(block_size)
                out[:total_prefill_tokens].copy_(
                    _paged_prefill_attention(
                        q_prefill=q[:total_prefill_tokens],
                        k_cache=k_cache,
                        v_cache=v_cache,
                        prefill_q_lens=batch_meta.prefill_q_lens,
                        prefill_kv_lens=batch_meta.prefill_kv_lens,
                        prefill_block_tables=batch_meta.prefill_block_tables,
                        prefill_masks=batch_meta.prefill_masks,
                        scale=scale,
                        k_scales=k_scales,
                        v_scales=v_scales,
                    )
                )
        if batch_meta.num_decode > 0:
            triton_paged_decode_attention(
                q_decode=q[total_prefill_tokens:],
                k_cache=k_cache,
                v_cache=v_cache,
                decode_block_tables=batch_meta.decode_block_tables,
                decode_context_lens=batch_meta.decode_context_lens,
                scale=scale,
                k_scales=k_scales,
                v_scales=v_scales,
                use_flash_decoding=use_flash_decoding,
                out=out[total_prefill_tokens:],
            )
        return out

    outputs: list[torch.Tensor] = []

    if batch_meta.num_prefill > 0:
        block_size = k_cache.shape[1]
        if use_triton and TRITON_AVAILABLE and block_size >= 16 and (block_size & (block_size - 1) == 0):
            batch_meta.ensure_prefill_tensors()
            assert batch_meta.prefill_q_starts_t is not None
            assert batch_meta.prefill_q_lens_t is not None
            assert batch_meta.prefill_kv_lens_t is not None
            outputs.append(
                triton_paged_prefill_attention(
                    q_prefill=q[:total_prefill_tokens],
                    k_cache=k_cache,
                    v_cache=v_cache,
                    prefill_q_starts=batch_meta.prefill_q_starts_t,
                    prefill_q_lens=batch_meta.prefill_q_lens_t,
                    prefill_kv_lens=batch_meta.prefill_kv_lens_t,
                    prefill_block_tables=batch_meta.prefill_block_tables,
                    max_q_len=batch_meta.max_prefill_q_len,
                    scale=scale,
                    k_scales=k_scales,
                    v_scales=v_scales,
                )
            )
        else:
            if batch_meta.prefill_masks is None:
                batch_meta.ensure_attention_masks(block_size)
            outputs.append(
                _paged_prefill_attention(
                    q_prefill=q[:total_prefill_tokens],
                    k_cache=k_cache,
                    v_cache=v_cache,
                    prefill_q_lens=batch_meta.prefill_q_lens,
                    prefill_kv_lens=batch_meta.prefill_kv_lens,
                    prefill_block_tables=batch_meta.prefill_block_tables,
                    prefill_masks=batch_meta.prefill_masks,
                    scale=scale,
                    k_scales=k_scales,
                    v_scales=v_scales,
                )
            )

    if batch_meta.num_decode > 0:
        if use_triton and TRITON_AVAILABLE:
            outputs.append(
                triton_paged_decode_attention(
                    q_decode=q[total_prefill_tokens:],
                    k_cache=k_cache,
                    v_cache=v_cache,
                    decode_block_tables=batch_meta.decode_block_tables,
                    decode_context_lens=batch_meta.decode_context_lens,
                    scale=scale,
                    k_scales=k_scales,
                    v_scales=v_scales,
                    use_flash_decoding=use_flash_decoding,
                )
            )
        else:
            if batch_meta.decode_invalid_mask is None:
                batch_meta.ensure_attention_masks(k_cache.shape[1])
            outputs.append(
                _paged_decode_attention(
                    q_decode=q[total_prefill_tokens:],
                    k_cache=k_cache,
                    v_cache=v_cache,
                    decode_block_tables=batch_meta.decode_block_tables,
                    decode_context_lens=batch_meta.decode_context_lens,
                    decode_invalid_mask=batch_meta.decode_invalid_mask,
                    scale=scale,
                    k_scales=k_scales,
                    v_scales=v_scales,
                )
            )

    if len(outputs) == 1:
        return outputs[0]
    return torch.cat(outputs, dim=0)
