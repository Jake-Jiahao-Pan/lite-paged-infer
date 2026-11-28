from __future__ import annotations

import torch

from lite_paged_infer.kernels.triton_rmsnorm import TRITON_AVAILABLE

if TRITON_AVAILABLE:
    import triton
    import triton.language as tl

    @triton.jit
    def _paged_decode_attention_kernel(
        q_ptr,              # [num_seqs, num_q_heads, head_dim]
        k_cache_ptr,        # [num_blocks, block_size, num_kv_heads, head_dim]
        v_cache_ptr,        # [num_blocks, block_size, num_kv_heads, head_dim]
        block_tables_ptr,   # [num_seqs, max_num_blocks]
        context_lens_ptr,   # [num_seqs]
        out_ptr,            # [num_seqs, num_q_heads, head_dim]
        stride_qb,
        stride_qh,
        stride_qd,
        stride_kb,
        stride_kt,
        stride_kh,
        stride_kd,
        stride_vb,
        stride_vt,
        stride_vh,
        stride_vd,
        stride_bt_b,
        stride_bt_m,
        stride_ob,
        stride_oh,
        stride_od,
        scale,
        NUM_KV_GROUPS: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        HEAD_DIM_PAD: tl.constexpr,
    ) -> None:
        """Online-softmax block-tiled PagedAttention directly reading non-contiguous KV blocks."""
        seq_idx = tl.program_id(0)
        q_head_idx = tl.program_id(1)
        kv_head_idx = q_head_idx // NUM_KV_GROUPS

        ctx_len = tl.load(context_lens_ptr + seq_idx)
        offs_d = tl.arange(0, HEAD_DIM_PAD)
        d_mask = offs_d < HEAD_DIM
        offs_blk = tl.arange(0, BLOCK_SIZE)

        q_base = q_ptr + seq_idx * stride_qb + q_head_idx * stride_qh
        q = tl.load(q_base + offs_d * stride_qd, mask=d_mask, other=0.0).to(tl.float32)

        m_i = -float("inf")
        l_i = 0.0
        acc = tl.zeros([HEAD_DIM_PAD], dtype=tl.float32)

        num_blocks = tl.cdiv(ctx_len, BLOCK_SIZE)
        for blk_idx in range(0, num_blocks):
            phys_blk = tl.load(
                block_tables_ptr + seq_idx * stride_bt_b + blk_idx * stride_bt_m
            )
            tok_pos = blk_idx * BLOCK_SIZE + offs_blk
            tok_mask = tok_pos < ctx_len
            kv_mask = tok_mask[:, None] & d_mask[None, :]

            k_base = (
                k_cache_ptr
                + phys_blk * stride_kb
                + offs_blk[:, None] * stride_kt
                + kv_head_idx * stride_kh
                + offs_d[None, :] * stride_kd
            )
            k_blk = tl.load(k_base, mask=kv_mask, other=0.0).to(tl.float32)

            qk = tl.sum(q[None, :] * k_blk, axis=1) * scale
            qk = tl.where(tok_mask, qk, -float("inf"))

            m_blk = tl.max(qk, axis=0)
            m_new = tl.maximum(m_i, m_blk)
            alpha = tl.exp(m_i - m_new)
            p = tl.where(tok_mask, tl.exp(qk - m_new), 0.0)
            l_new = alpha * l_i + tl.sum(p, axis=0)

            v_base = (
                v_cache_ptr
                + phys_blk * stride_vb
                + offs_blk[:, None] * stride_vt
                + kv_head_idx * stride_vh
                + offs_d[None, :] * stride_vd
            )
            v_blk = tl.load(v_base, mask=kv_mask, other=0.0).to(tl.float32)

            acc = acc * alpha + tl.sum(p[:, None] * v_blk, axis=0)
            m_i = m_new
            l_i = l_new

        out = tl.where(l_i > 0.0, acc / l_i, 0.0)
        out_base = out_ptr + seq_idx * stride_ob + q_head_idx * stride_oh
        tl.store(out_base + offs_d * stride_od, out, mask=d_mask)


def triton_paged_decode_attention(
    q_decode: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    decode_block_tables: torch.Tensor,
    decode_context_lens: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Compute batched decode PagedAttention via Triton without HBM KV gather copies."""
    if not TRITON_AVAILABLE:
        raise RuntimeError("Triton is not available in this environment")
    if not q_decode.is_cuda:
        raise RuntimeError("triton_paged_decode_attention requires CUDA tensors")

    num_seqs, num_q_heads, head_dim = q_decode.shape
    _, block_size, num_kv_heads, _ = k_cache.shape
    if block_size & (block_size - 1) != 0:
        raise ValueError(f"Triton PagedAttention requires power-of-2 block_size, got {block_size}")
    num_kv_groups = num_q_heads // num_kv_heads
    head_dim_pad = triton.next_power_of_2(head_dim)

    out = torch.empty_like(q_decode)
    if num_seqs == 0:
        return out

    grid = (num_seqs, num_q_heads)
    _paged_decode_attention_kernel[grid](
        q_decode,
        k_cache,
        v_cache,
        decode_block_tables,
        decode_context_lens,
        out,
        q_decode.stride(0),
        q_decode.stride(1),
        q_decode.stride(2),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        k_cache.stride(3),
        v_cache.stride(0),
        v_cache.stride(1),
        v_cache.stride(2),
        v_cache.stride(3),
        decode_block_tables.stride(0),
        decode_block_tables.stride(1),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        scale,
        NUM_KV_GROUPS=num_kv_groups,
        BLOCK_SIZE=block_size,
        HEAD_DIM=head_dim,
        HEAD_DIM_PAD=head_dim_pad,
        num_warps=4,
    )
    return out
