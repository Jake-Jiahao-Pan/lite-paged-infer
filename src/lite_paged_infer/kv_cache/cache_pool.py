from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from lite_paged_infer.model.config import ModelConfig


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

    @property
    def num_prefill(self) -> int:
        return len(self.prefill_q_lens)

    @property
    def num_decode(self) -> int:
        return int(self.decode_context_lens.numel())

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
    """Contiguous GPU physical block pool shared across all sequences via BlockTables."""

    def __init__(
        self,
        config: ModelConfig,
        num_blocks: int,
        block_size: int = 16,
        device: torch.device | str = "cuda",
        dtype: torch.dtype = torch.float16,
    ) -> None:
        assert config.head_dim is not None
        self.num_layers = config.num_hidden_layers
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.device = torch.device(device)
        self.dtype = dtype

        shape = (num_blocks, block_size, self.num_kv_heads, self.head_dim)
        self.k_cache = [
            torch.zeros(shape, device=self.device, dtype=self.dtype)
            for _ in range(self.num_layers)
        ]
        self.v_cache = [
            torch.zeros(shape, device=self.device, dtype=self.dtype)
            for _ in range(self.num_layers)
        ]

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
        k_flat[slot_mapping] = k
        v_flat[slot_mapping] = v

    def allocated_bytes(self) -> int:
        per_tensor = (
            self.num_blocks
            * self.block_size
            * self.num_kv_heads
            * self.head_dim
            * torch.tensor([], dtype=self.dtype).element_size()
        )
        return 2 * self.num_layers * per_tensor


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
) -> torch.Tensor:
    """Vectorized batched decode PagedAttention across all active decode sequences."""
    num_decode, num_q_heads, head_dim = q_decode.shape
    _, block_size, num_kv_heads, _ = k_cache.shape
    num_kv_groups = num_q_heads // num_kv_heads

    max_blocks = decode_block_tables.shape[1]
    max_kv_len = max_blocks * block_size

    # Gather [D, max_blocks, block_size, H_kv, D_h] -> [D, max_kv_len, H_kv, D_h]
    k_gathered = k_cache[decode_block_tables].reshape(num_decode, max_kv_len, num_kv_heads, head_dim)
    v_gathered = v_cache[decode_block_tables].reshape(num_decode, max_kv_len, num_kv_heads, head_dim)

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
) -> torch.Tensor:
    """Mixed prefill + decode attention over non-contiguous physical KV blocks."""
    total_prefill_tokens = sum(batch_meta.prefill_q_lens)
    outputs: list[torch.Tensor] = []

    if batch_meta.num_prefill > 0:
        if batch_meta.prefill_masks is None:
            batch_meta.ensure_attention_masks(k_cache.shape[1])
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
            )
        )

    if batch_meta.num_decode > 0:
        if use_triton:
            from lite_paged_infer.kernels.triton_paged_attention import (
                triton_paged_decode_attention,
            )

            outputs.append(
                triton_paged_decode_attention(
                    q_decode=q[total_prefill_tokens:],
                    k_cache=k_cache,
                    v_cache=v_cache,
                    decode_block_tables=batch_meta.decode_block_tables,
                    decode_context_lens=batch_meta.decode_context_lens,
                    scale=scale,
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
                )
            )

    if len(outputs) == 1:
        return outputs[0]
    return torch.cat(outputs, dim=0)
