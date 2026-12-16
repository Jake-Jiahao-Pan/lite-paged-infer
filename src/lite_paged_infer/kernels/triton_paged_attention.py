from __future__ import annotations

import torch

from lite_paged_infer.kernels.triton_rmsnorm import TRITON_AVAILABLE

if TRITON_AVAILABLE:
    import triton
    import triton.language as tl

    @triton.jit
    def _paged_prefill_attention_kernel(
        q_ptr,              # [total_prefill_tokens, num_q_heads, head_dim]
        k_cache_ptr,        # [num_blocks, block_size, num_kv_heads, head_dim]
        v_cache_ptr,        # [num_blocks, block_size, num_kv_heads, head_dim]
        k_scales_ptr,       # [num_blocks, block_size, num_kv_heads]
        v_scales_ptr,       # [num_blocks, block_size, num_kv_heads]
        q_starts_ptr,       # [num_prefill_seqs]
        q_lens_ptr,         # [num_prefill_seqs]
        kv_lens_ptr,        # [num_prefill_seqs]
        block_tables_ptr,   # [num_prefill_seqs, max_num_blocks]
        out_ptr,            # [total_prefill_tokens, num_q_heads, head_dim]
        stride_qt,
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
        stride_ksb,
        stride_kst,
        stride_ksh,
        stride_ksg,
        stride_vsb,
        stride_vst,
        stride_vsh,
        stride_vsg,
        stride_bt_b,
        stride_bt_m,
        stride_ot,
        stride_oh,
        stride_od,
        scale,
        NUM_KV_GROUPS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        HEAD_DIM_PAD: tl.constexpr,
        NUM_GROUPS: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        USE_INT8_KV: tl.constexpr,
    ) -> None:
        """Tensor-core (tl.dot) block-tiled FlashAttention prefill directly over paged KV blocks."""
        seq_idx = tl.program_id(0)
        q_head_idx = tl.program_id(1)
        m_tile = tl.program_id(2)
        kv_head_idx = q_head_idx // NUM_KV_GROUPS

        q_start_global = tl.load(q_starts_ptr + seq_idx)
        q_len = tl.load(q_lens_ptr + seq_idx)
        kv_len = tl.load(kv_lens_ptr + seq_idx)
        prefix_len = kv_len - q_len

        m_start = m_tile * BLOCK_M
        if m_start >= q_len:
            return

        offs_m = m_start + tl.arange(0, BLOCK_M)
        m_mask = offs_m < q_len
        q_abs = prefix_len + offs_m

        offs_d = tl.arange(0, HEAD_DIM_PAD)
        d_mask = offs_d < HEAD_DIM
        offs_n = tl.arange(0, BLOCK_N)

        q_base = q_ptr + (q_start_global + offs_m[:, None]) * stride_qt + q_head_idx * stride_qh
        q_tile = tl.load(q_base + offs_d[None, :] * stride_qd, mask=m_mask[:, None] & d_mask[None, :], other=0.0)

        m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, HEAD_DIM_PAD], dtype=tl.float32)

        max_q_abs = prefix_len + tl.minimum(m_start + BLOCK_M, q_len) - 1
        max_kv_needed = tl.minimum(kv_len, max_q_abs + 1)
        num_kv_blocks = tl.cdiv(max_kv_needed, BLOCK_N)

        for blk_idx in range(0, num_kv_blocks):
            phys_blk = tl.load(block_tables_ptr + seq_idx * stride_bt_b + blk_idx * stride_bt_m)
            kv_abs = blk_idx * BLOCK_N + offs_n
            kv_valid = kv_abs < kv_len
            kv_mask = kv_valid[:, None] & d_mask[None, :]

            k_base = (
                k_cache_ptr
                + phys_blk * stride_kb
                + offs_n[:, None] * stride_kt
                + kv_head_idx * stride_kh
                + offs_d[None, :] * stride_kd
            )
            k_blk = tl.load(k_base, mask=kv_mask, other=0.0)
            if USE_INT8_KV:
                if NUM_GROUPS == 1:
                    k_sc = tl.load(
                        k_scales_ptr + phys_blk * stride_ksb + offs_n * stride_kst + kv_head_idx * stride_ksh,
                        mask=kv_valid,
                        other=1.0,
                    ).to(tl.float32)
                    k_blk = (k_blk.to(tl.float32) * k_sc[:, None]).to(q_tile.dtype)
                else:
                    grp_idx = offs_d // GROUP_SIZE
                    k_sc = tl.load(
                        k_scales_ptr
                        + phys_blk * stride_ksb
                        + offs_n[:, None] * stride_kst
                        + kv_head_idx * stride_ksh
                        + grp_idx[None, :] * stride_ksg,
                        mask=kv_mask,
                        other=1.0,
                    ).to(tl.float32)
                    k_blk = (k_blk.to(tl.float32) * k_sc).to(q_tile.dtype)

            qk = tl.dot(q_tile, tl.trans(k_blk)) * scale
            causal_mask = (kv_abs[None, :] <= q_abs[:, None]) & kv_valid[None, :] & m_mask[:, None]
            qk = tl.where(causal_mask, qk, -float("inf"))

            m_blk = tl.max(qk, axis=1)
            m_new = tl.maximum(m_i, m_blk)
            alpha = tl.where(m_new > -float("inf"), tl.exp(m_i - m_new), 0.0)
            p = tl.where(causal_mask, tl.exp(qk - m_new[:, None]), 0.0)
            l_new = alpha * l_i + tl.sum(p, axis=1)

            v_base = (
                v_cache_ptr
                + phys_blk * stride_vb
                + offs_n[:, None] * stride_vt
                + kv_head_idx * stride_vh
                + offs_d[None, :] * stride_vd
            )
            v_blk = tl.load(v_base, mask=kv_mask, other=0.0)
            if USE_INT8_KV:
                if NUM_GROUPS == 1:
                    v_sc = tl.load(
                        v_scales_ptr + phys_blk * stride_vsb + offs_n * stride_vst + kv_head_idx * stride_vsh,
                        mask=kv_valid,
                        other=1.0,
                    ).to(tl.float32)
                    v_blk = (v_blk.to(tl.float32) * v_sc[:, None]).to(q_tile.dtype)
                else:
                    grp_idx = offs_d // GROUP_SIZE
                    v_sc = tl.load(
                        v_scales_ptr
                        + phys_blk * stride_vsb
                        + offs_n[:, None] * stride_vst
                        + kv_head_idx * stride_vsh
                        + grp_idx[None, :] * stride_vsg,
                        mask=kv_mask,
                        other=1.0,
                    ).to(tl.float32)
                    v_blk = (v_blk.to(tl.float32) * v_sc).to(q_tile.dtype)

            acc = acc * alpha[:, None] + tl.dot(p.to(v_blk.dtype), v_blk)
            m_i = m_new
            l_i = l_new

        out = tl.where(l_i[:, None] > 0.0, acc / l_i[:, None], 0.0)
        out_base = out_ptr + (q_start_global + offs_m[:, None]) * stride_ot + q_head_idx * stride_oh
        tl.store(out_base + offs_d[None, :] * stride_od, out, mask=m_mask[:, None] & d_mask[None, :])

    @triton.jit
    def _paged_decode_attention_kernel(
        q_ptr,              # [num_seqs, num_q_heads, head_dim]
        k_cache_ptr,        # [num_blocks, block_size, num_kv_heads, head_dim]
        v_cache_ptr,        # [num_blocks, block_size, num_kv_heads, head_dim]
        k_scales_ptr,       # [num_blocks, block_size, num_kv_heads]
        v_scales_ptr,       # [num_blocks, block_size, num_kv_heads]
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
        stride_ksb,
        stride_kst,
        stride_ksh,
        stride_ksg,
        stride_vsb,
        stride_vst,
        stride_vsh,
        stride_vsg,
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
        NUM_GROUPS: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        USE_INT8_KV: tl.constexpr,
    ) -> None:
        """Single-stage online-softmax PagedAttention for arbitrary block_size / MHA."""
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
            phys_blk = tl.load(block_tables_ptr + seq_idx * stride_bt_b + blk_idx * stride_bt_m)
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
            if USE_INT8_KV:
                if NUM_GROUPS == 1:
                    k_sc = tl.load(
                        k_scales_ptr + phys_blk * stride_ksb + offs_blk * stride_kst + kv_head_idx * stride_ksh,
                        mask=tok_mask,
                        other=1.0,
                    ).to(tl.float32)
                    k_blk = k_blk * k_sc[:, None]
                else:
                    grp_idx = offs_d // GROUP_SIZE
                    k_sc = tl.load(
                        k_scales_ptr
                        + phys_blk * stride_ksb
                        + offs_blk[:, None] * stride_kst
                        + kv_head_idx * stride_ksh
                        + grp_idx[None, :] * stride_ksg,
                        mask=kv_mask,
                        other=1.0,
                    ).to(tl.float32)
                    k_blk = k_blk * k_sc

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
            if USE_INT8_KV:
                if NUM_GROUPS == 1:
                    v_sc = tl.load(
                        v_scales_ptr + phys_blk * stride_vsb + offs_blk * stride_vst + kv_head_idx * stride_vsh,
                        mask=tok_mask,
                        other=1.0,
                    ).to(tl.float32)
                    v_blk = v_blk * v_sc[:, None]
                else:
                    grp_idx = offs_d // GROUP_SIZE
                    v_sc = tl.load(
                        v_scales_ptr
                        + phys_blk * stride_vsb
                        + offs_blk[:, None] * stride_vst
                        + kv_head_idx * stride_vsh
                        + grp_idx[None, :] * stride_vsg,
                        mask=kv_mask,
                        other=1.0,
                    ).to(tl.float32)
                    v_blk = v_blk * v_sc

            acc = acc * alpha + tl.sum(p[:, None] * v_blk, axis=0)
            m_i = m_new
            l_i = l_new

        out = tl.where(l_i > 0.0, acc / l_i, 0.0)
        out_base = out_ptr + seq_idx * stride_ob + q_head_idx * stride_oh
        tl.store(out_base + offs_d * stride_od, out, mask=d_mask)

    @triton.jit
    def _paged_decode_gqa_dot_kernel(
        q_ptr,              # [num_seqs, num_q_heads, head_dim]
        k_cache_ptr,        # [num_blocks, block_size, num_kv_heads, head_dim]
        v_cache_ptr,        # [num_blocks, block_size, num_kv_heads, head_dim]
        k_scales_ptr,       # [num_blocks, block_size, num_kv_heads]
        v_scales_ptr,       # [num_blocks, block_size, num_kv_heads]
        block_tables_ptr,   # [num_seqs, max_num_blocks]
        context_lens_ptr,   # [num_seqs]
        mid_out_ptr,        # [num_seqs, num_q_heads, num_splits, head_dim] (when WRITE_SPLIT=True)
        mid_lse_ptr,        # [num_seqs, num_q_heads, num_splits] (when WRITE_SPLIT=True)
        out_ptr,            # [num_seqs, num_q_heads, head_dim] (when WRITE_SPLIT=False)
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
        stride_ksb,
        stride_kst,
        stride_ksh,
        stride_ksg,
        stride_vsb,
        stride_vst,
        stride_vsh,
        stride_vsg,
        stride_bt_b,
        stride_bt_m,
        stride_mob,
        stride_moh,
        stride_mos,
        stride_mod,
        stride_mlb,
        stride_mlh,
        stride_mls,
        stride_ob,
        stride_oh,
        stride_od,
        scale,
        NUM_SPLITS: tl.constexpr,
        NUM_KV_GROUPS: tl.constexpr,
        BLOCK_G: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        HEAD_DIM_PAD: tl.constexpr,
        NUM_GROUPS: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        USE_INT8_KV: tl.constexpr,
        WRITE_SPLIT: tl.constexpr,
    ) -> None:
        """GQA-grouped Tensor-Core (tl.dot) decode sharing KV HBM loads across all G query heads."""
        seq_idx = tl.program_id(0)
        kv_head_idx = tl.program_id(1)
        split_idx = tl.program_id(2)

        ctx_len = tl.load(context_lens_ptr + seq_idx)
        num_blocks = tl.cdiv(ctx_len, BLOCK_SIZE)
        blocks_per_split = tl.cdiv(num_blocks, NUM_SPLITS)
        blk_start = split_idx * blocks_per_split
        blk_end = tl.minimum(blk_start + blocks_per_split, num_blocks)

        offs_g = tl.arange(0, BLOCK_G)
        g_mask = offs_g < NUM_KV_GROUPS
        q_heads = kv_head_idx * NUM_KV_GROUPS + offs_g
        offs_d = tl.arange(0, HEAD_DIM_PAD)
        d_mask = offs_d < HEAD_DIM

        if WRITE_SPLIT and blk_start >= blk_end:
            mid_base = (
                mid_out_ptr
                + seq_idx * stride_mob
                + q_heads[:, None] * stride_moh
                + split_idx * stride_mos
            )
            tl.store(
                mid_base + offs_d[None, :] * stride_mod,
                tl.zeros([BLOCK_G, HEAD_DIM_PAD], dtype=tl.float32),
                mask=g_mask[:, None] & d_mask[None, :],
            )
            lse_addrs = mid_lse_ptr + seq_idx * stride_mlb + q_heads * stride_mlh + split_idx * stride_mls
            tl.store(lse_addrs, tl.full([BLOCK_G], -float("inf"), dtype=tl.float32), mask=g_mask)
            return

        q_base = q_ptr + seq_idx * stride_qb + q_heads[:, None] * stride_qh
        q_tile = tl.load(q_base + offs_d[None, :] * stride_qd, mask=g_mask[:, None] & d_mask[None, :], other=0.0)

        m_i = tl.full([BLOCK_G], -float("inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_G], dtype=tl.float32)
        acc = tl.zeros([BLOCK_G, HEAD_DIM_PAD], dtype=tl.float32)
        offs_blk = tl.arange(0, BLOCK_SIZE)

        for blk_idx in range(blk_start, blk_end):
            phys_blk = tl.load(block_tables_ptr + seq_idx * stride_bt_b + blk_idx * stride_bt_m)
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
            k_blk = tl.load(k_base, mask=kv_mask, other=0.0)
            if USE_INT8_KV:
                if NUM_GROUPS == 1:
                    k_sc = tl.load(
                        k_scales_ptr + phys_blk * stride_ksb + offs_blk * stride_kst + kv_head_idx * stride_ksh,
                        mask=tok_mask,
                        other=1.0,
                    ).to(tl.float32)
                    k_blk = (k_blk.to(tl.float32) * k_sc[:, None]).to(q_tile.dtype)
                else:
                    grp_idx = offs_d // GROUP_SIZE
                    k_sc = tl.load(
                        k_scales_ptr
                        + phys_blk * stride_ksb
                        + offs_blk[:, None] * stride_kst
                        + kv_head_idx * stride_ksh
                        + grp_idx[None, :] * stride_ksg,
                        mask=kv_mask,
                        other=1.0,
                    ).to(tl.float32)
                    k_blk = (k_blk.to(tl.float32) * k_sc).to(q_tile.dtype)

            qk = tl.dot(q_tile, tl.trans(k_blk)) * scale
            qk = tl.where(tok_mask[None, :] & g_mask[:, None], qk, -float("inf"))

            m_blk = tl.max(qk, axis=1)
            m_new = tl.maximum(m_i, m_blk)
            alpha = tl.where(m_new > -float("inf"), tl.exp(m_i - m_new), 0.0)
            p = tl.where(tok_mask[None, :] & g_mask[:, None], tl.exp(qk - m_new[:, None]), 0.0)
            l_new = alpha * l_i + tl.sum(p, axis=1)

            v_base = (
                v_cache_ptr
                + phys_blk * stride_vb
                + offs_blk[:, None] * stride_vt
                + kv_head_idx * stride_vh
                + offs_d[None, :] * stride_vd
            )
            v_blk = tl.load(v_base, mask=kv_mask, other=0.0)
            if USE_INT8_KV:
                if NUM_GROUPS == 1:
                    v_sc = tl.load(
                        v_scales_ptr + phys_blk * stride_vsb + offs_blk * stride_vst + kv_head_idx * stride_vsh,
                        mask=tok_mask,
                        other=1.0,
                    ).to(tl.float32)
                    v_blk = (v_blk.to(tl.float32) * v_sc[:, None]).to(q_tile.dtype)
                else:
                    grp_idx = offs_d // GROUP_SIZE
                    v_sc = tl.load(
                        v_scales_ptr
                        + phys_blk * stride_vsb
                        + offs_blk[:, None] * stride_vst
                        + kv_head_idx * stride_vsh
                        + grp_idx[None, :] * stride_vsg,
                        mask=kv_mask,
                        other=1.0,
                    ).to(tl.float32)
                    v_blk = (v_blk.to(tl.float32) * v_sc).to(q_tile.dtype)

            acc = acc * alpha[:, None] + tl.dot(p.to(v_blk.dtype), v_blk)
            m_i = m_new
            l_i = l_new

        out_val = tl.where(l_i[:, None] > 0.0, acc / l_i[:, None], 0.0)
        if WRITE_SPLIT:
            mid_base = (
                mid_out_ptr
                + seq_idx * stride_mob
                + q_heads[:, None] * stride_moh
                + split_idx * stride_mos
            )
            tl.store(mid_base + offs_d[None, :] * stride_mod, out_val, mask=g_mask[:, None] & d_mask[None, :])
            lse_val = tl.where(l_i > 0.0, m_i + tl.log(l_i), -float("inf"))
            lse_addrs = mid_lse_ptr + seq_idx * stride_mlb + q_heads * stride_mlh + split_idx * stride_mls
            tl.store(lse_addrs, lse_val, mask=g_mask)
        else:
            out_base = out_ptr + seq_idx * stride_ob + q_heads[:, None] * stride_oh
            tl.store(out_base + offs_d[None, :] * stride_od, out_val, mask=g_mask[:, None] & d_mask[None, :])

    @triton.jit
    def _flash_decode_splitk_stage1(
        q_ptr,
        k_cache_ptr,
        v_cache_ptr,
        k_scales_ptr,
        v_scales_ptr,
        block_tables_ptr,
        context_lens_ptr,
        mid_out_ptr,
        mid_lse_ptr,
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
        stride_ksb,
        stride_kst,
        stride_ksh,
        stride_ksg,
        stride_vsb,
        stride_vst,
        stride_vsh,
        stride_vsg,
        stride_bt_b,
        stride_bt_m,
        stride_mob,
        stride_moh,
        stride_mos,
        stride_mod,
        stride_mlb,
        stride_mlh,
        stride_mls,
        scale,
        NUM_SPLITS: tl.constexpr,
        NUM_KV_GROUPS: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        HEAD_DIM_PAD: tl.constexpr,
        NUM_GROUPS: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        USE_INT8_KV: tl.constexpr,
    ) -> None:
        """Per-head Split-K Stage 1 fallback for MHA (NUM_KV_GROUPS=1) or block_size < 16."""
        seq_idx = tl.program_id(0)
        q_head_idx = tl.program_id(1)
        split_idx = tl.program_id(2)
        kv_head_idx = q_head_idx // NUM_KV_GROUPS

        ctx_len = tl.load(context_lens_ptr + seq_idx)
        num_blocks = tl.cdiv(ctx_len, BLOCK_SIZE)
        blocks_per_split = tl.cdiv(num_blocks, NUM_SPLITS)
        blk_start = split_idx * blocks_per_split
        blk_end = tl.minimum(blk_start + blocks_per_split, num_blocks)

        offs_d = tl.arange(0, HEAD_DIM_PAD)
        d_mask = offs_d < HEAD_DIM
        mid_out_base = mid_out_ptr + seq_idx * stride_mob + q_head_idx * stride_moh + split_idx * stride_mos
        lse_addr = mid_lse_ptr + seq_idx * stride_mlb + q_head_idx * stride_mlh + split_idx * stride_mls

        if blk_start >= blk_end:
            tl.store(mid_out_base + offs_d * stride_mod, tl.zeros([HEAD_DIM_PAD], dtype=tl.float32), mask=d_mask)
            tl.store(lse_addr, -float("inf"))
            return

        offs_blk = tl.arange(0, BLOCK_SIZE)
        q_base = q_ptr + seq_idx * stride_qb + q_head_idx * stride_qh
        q = tl.load(q_base + offs_d * stride_qd, mask=d_mask, other=0.0).to(tl.float32)

        m_i = -float("inf")
        l_i = 0.0
        acc = tl.zeros([HEAD_DIM_PAD], dtype=tl.float32)

        for blk_idx in range(blk_start, blk_end):
            phys_blk = tl.load(block_tables_ptr + seq_idx * stride_bt_b + blk_idx * stride_bt_m)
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
            if USE_INT8_KV:
                if NUM_GROUPS == 1:
                    k_sc = tl.load(
                        k_scales_ptr + phys_blk * stride_ksb + offs_blk * stride_kst + kv_head_idx * stride_ksh,
                        mask=tok_mask,
                        other=1.0,
                    ).to(tl.float32)
                    k_blk = k_blk * k_sc[:, None]
                else:
                    grp_idx = offs_d // GROUP_SIZE
                    k_sc = tl.load(
                        k_scales_ptr
                        + phys_blk * stride_ksb
                        + offs_blk[:, None] * stride_kst
                        + kv_head_idx * stride_ksh
                        + grp_idx[None, :] * stride_ksg,
                        mask=kv_mask,
                        other=1.0,
                    ).to(tl.float32)
                    k_blk = k_blk * k_sc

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
            if USE_INT8_KV:
                if NUM_GROUPS == 1:
                    v_sc = tl.load(
                        v_scales_ptr + phys_blk * stride_vsb + offs_blk * stride_vst + kv_head_idx * stride_vsh,
                        mask=tok_mask,
                        other=1.0,
                    ).to(tl.float32)
                    v_blk = v_blk * v_sc[:, None]
                else:
                    grp_idx = offs_d // GROUP_SIZE
                    v_sc = tl.load(
                        v_scales_ptr
                        + phys_blk * stride_vsb
                        + offs_blk[:, None] * stride_vst
                        + kv_head_idx * stride_vsh
                        + grp_idx[None, :] * stride_vsg,
                        mask=kv_mask,
                        other=1.0,
                    ).to(tl.float32)
                    v_blk = v_blk * v_sc

            acc = acc * alpha + tl.sum(p[:, None] * v_blk, axis=0)
            m_i = m_new
            l_i = l_new

        partial_out = tl.where(l_i > 0.0, acc / l_i, 0.0)
        partial_lse = tl.where(l_i > 0.0, m_i + tl.log(l_i), -float("inf"))
        tl.store(mid_out_base + offs_d * stride_mod, partial_out, mask=d_mask)
        tl.store(lse_addr, partial_lse)

    @triton.jit
    def _flash_decode_splitk_stage2(
        mid_out_ptr,
        mid_lse_ptr,
        out_ptr,
        stride_mob,
        stride_moh,
        stride_mos,
        stride_mod,
        stride_mlb,
        stride_mlh,
        stride_mls,
        stride_ob,
        stride_oh,
        stride_od,
        NUM_SPLITS: tl.constexpr,
        NUM_SPLITS_PAD: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        HEAD_DIM_PAD: tl.constexpr,
    ) -> None:
        """FlashDecoding Stage 2: exact log-sum-exp reduction across KV partitions."""
        seq_idx = tl.program_id(0)
        q_head_idx = tl.program_id(1)

        offs_s = tl.arange(0, NUM_SPLITS_PAD)
        s_mask = offs_s < NUM_SPLITS
        offs_d = tl.arange(0, HEAD_DIM_PAD)
        d_mask = offs_d < HEAD_DIM

        lse_base = mid_lse_ptr + seq_idx * stride_mlb + q_head_idx * stride_mlh
        lse = tl.load(lse_base + offs_s * stride_mls, mask=s_mask, other=-float("inf"))
        max_lse = tl.max(lse, axis=0)

        valid_weight = s_mask & (lse > -float("inf"))
        weights = tl.where(valid_weight, tl.exp(lse - max_lse), 0.0)
        denom = tl.sum(weights, axis=0)

        mid_base = (
            mid_out_ptr
            + seq_idx * stride_mob
            + q_head_idx * stride_moh
            + offs_s[:, None] * stride_mos
            + offs_d[None, :] * stride_mod
        )
        partial = tl.load(mid_base, mask=s_mask[:, None] & d_mask[None, :], other=0.0)
        acc = tl.sum(weights[:, None] * partial, axis=0)
        out = tl.where(denom > 0.0, acc / denom, 0.0)

        out_base = out_ptr + seq_idx * stride_ob + q_head_idx * stride_oh
        tl.store(out_base + offs_d * stride_od, out, mask=d_mask)


def _prev_pow2(n: int) -> int:
    return 1 << (n.bit_length() - 1) if n >= 1 else 1


def choose_flash_decode_splits(
    num_seqs: int,
    num_heads_in_grid: int,
    max_num_blocks: int,
) -> int:
    """Select power-of-2 Split-K partitions balancing SM occupancy with zero mid-run JIT jitter."""
    if num_heads_in_grid <= 0 or num_seqs <= 0:
        return 1
    total_base_ctas = num_seqs * num_heads_in_grid
    if total_base_ctas >= 48 or max_num_blocks < 8:
        return 1
    if total_base_ctas <= 14:
        target_ctas = 128
        raw = min(16, target_ctas // max(1, total_base_ctas), max_num_blocks)
        return max(1, _prev_pow2(int(raw)))
    if total_base_ctas <= 36 and max_num_blocks >= 12:
        return max(1, _prev_pow2(min(4, max_num_blocks // 3)))
    return max(1, _prev_pow2(min(2, max_num_blocks // 4)))


def _resolve_scale_groups(
    use_int8: bool,
    k_scales: torch.Tensor | None,
    v_scales: torch.Tensor | None,
    head_dim: int,
    head_dim_pad: int,
) -> tuple[int, int, int, int]:
    if use_int8 and k_scales is not None and v_scales is not None and k_scales.ndim == 4:
        num_groups = int(k_scales.shape[3])
        return num_groups, head_dim // num_groups, k_scales.stride(3), v_scales.stride(3)
    return 1, head_dim_pad, 0, 0


def triton_paged_prefill_attention(
    q_prefill: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    prefill_q_starts: torch.Tensor,
    prefill_q_lens: torch.Tensor,
    prefill_kv_lens: torch.Tensor,
    prefill_block_tables: torch.Tensor,
    max_q_len: int,
    scale: float,
    k_scales: torch.Tensor | None = None,
    v_scales: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute variable-length paged prefill attention via Tensor Core tl.dot Triton kernel."""
    if not TRITON_AVAILABLE:
        raise RuntimeError("Triton is not available in this environment")
    if not q_prefill.is_cuda:
        raise RuntimeError("triton_paged_prefill_attention requires CUDA tensors")

    num_seqs = int(prefill_q_lens.numel())
    _, num_q_heads, head_dim = q_prefill.shape
    _, block_size, num_kv_heads, _ = k_cache.shape
    if block_size < 16 or (block_size & (block_size - 1) != 0):
        raise ValueError(f"triton_paged_prefill_attention requires power-of-2 block_size >= 16, got {block_size}")

    use_int8 = k_scales is not None and v_scales is not None
    if use_int8 != (k_cache.dtype == torch.int8):
        raise ValueError("k_scales/v_scales must be provided iff KV cache dtype is int8")

    ks_ptr = k_scales if use_int8 else k_cache
    vs_ptr = v_scales if use_int8 else v_cache
    assert ks_ptr is not None and vs_ptr is not None

    if out is None:
        out = torch.empty_like(q_prefill)
    if num_seqs == 0 or q_prefill.shape[0] == 0:
        return out

    block_m = 32
    head_dim_pad = max(16, triton.next_power_of_2(head_dim))
    num_groups, group_size, stride_ksg, stride_vsg = _resolve_scale_groups(
        use_int8, k_scales, v_scales, head_dim, head_dim_pad
    )
    grid = (num_seqs, num_q_heads, triton.cdiv(max_q_len, block_m))
    _paged_prefill_attention_kernel[grid](
        q_prefill,
        k_cache,
        v_cache,
        ks_ptr,
        vs_ptr,
        prefill_q_starts,
        prefill_q_lens,
        prefill_kv_lens,
        prefill_block_tables,
        out,
        q_prefill.stride(0),
        q_prefill.stride(1),
        q_prefill.stride(2),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        k_cache.stride(3),
        v_cache.stride(0),
        v_cache.stride(1),
        v_cache.stride(2),
        v_cache.stride(3),
        ks_ptr.stride(0),
        ks_ptr.stride(1),
        ks_ptr.stride(2),
        stride_ksg,
        vs_ptr.stride(0),
        vs_ptr.stride(1),
        vs_ptr.stride(2),
        stride_vsg,
        prefill_block_tables.stride(0),
        prefill_block_tables.stride(1),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        scale,
        NUM_KV_GROUPS=num_q_heads // num_kv_heads,
        BLOCK_M=block_m,
        BLOCK_N=block_size,
        HEAD_DIM=head_dim,
        HEAD_DIM_PAD=head_dim_pad,
        NUM_GROUPS=num_groups,
        GROUP_SIZE=group_size,
        USE_INT8_KV=use_int8,
        num_warps=4,
    )
    return out


def triton_paged_decode_attention(
    q_decode: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    decode_block_tables: torch.Tensor,
    decode_context_lens: torch.Tensor,
    scale: float,
    k_scales: torch.Tensor | None = None,
    v_scales: torch.Tensor | None = None,
    use_flash_decoding: bool = True,
    num_splits: int | None = None,
    use_gqa_dot: bool = True,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute batched decode PagedAttention via Triton (GQA tl.dot + Split-K FlashDecoding)."""
    if not TRITON_AVAILABLE:
        raise RuntimeError("Triton is not available in this environment")
    if not q_decode.is_cuda:
        raise RuntimeError("triton_paged_decode_attention requires CUDA tensors")

    num_seqs, num_q_heads, head_dim = q_decode.shape
    _, block_size, num_kv_heads, _ = k_cache.shape
    if block_size & (block_size - 1) != 0:
        raise ValueError(f"Triton PagedAttention requires power-of-2 block_size, got {block_size}")

    use_int8 = k_scales is not None and v_scales is not None
    if use_int8 != (k_cache.dtype == torch.int8):
        raise ValueError("k_scales/v_scales must be provided iff KV cache dtype is int8")

    num_kv_groups = num_q_heads // num_kv_heads
    head_dim_pad = max(16, triton.next_power_of_2(head_dim))
    if out is None:
        out = torch.empty_like(q_decode)
    if num_seqs == 0:
        return out

    ks_ptr = k_scales if use_int8 else k_cache
    vs_ptr = v_scales if use_int8 else v_cache
    assert ks_ptr is not None and vs_ptr is not None

    max_blocks = decode_block_tables.shape[1]
    num_groups, group_size, stride_ksg, stride_vsg = _resolve_scale_groups(
        use_int8, k_scales, v_scales, head_dim, head_dim_pad
    )
    can_use_gqa_dot = use_gqa_dot and (num_kv_groups > 1) and (block_size >= 16) and (head_dim >= 16)

    if can_use_gqa_dot:
        block_g = max(16, triton.next_power_of_2(num_kv_groups))
        if num_splits is None:
            splits = choose_flash_decode_splits(num_seqs, num_kv_heads, max_blocks) if use_flash_decoding else 1
        else:
            splits = max(1, int(num_splits))

        write_split = splits > 1
        if write_split:
            mid_out = torch.empty(
                (num_seqs, num_q_heads, splits, head_dim),
                device=q_decode.device,
                dtype=torch.float32,
            )
            mid_lse = torch.empty(
                (num_seqs, num_q_heads, splits),
                device=q_decode.device,
                dtype=torch.float32,
            )
        else:
            mid_out = out
            mid_lse = out

        _paged_decode_gqa_dot_kernel[(num_seqs, num_kv_heads, splits)](
            q_decode,
            k_cache,
            v_cache,
            ks_ptr,
            vs_ptr,
            decode_block_tables,
            decode_context_lens,
            mid_out,
            mid_lse,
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
            ks_ptr.stride(0),
            ks_ptr.stride(1),
            ks_ptr.stride(2),
            stride_ksg,
            vs_ptr.stride(0),
            vs_ptr.stride(1),
            vs_ptr.stride(2),
            stride_vsg,
            decode_block_tables.stride(0),
            decode_block_tables.stride(1),
            mid_out.stride(0),
            mid_out.stride(1),
            mid_out.stride(2) if write_split else 1,
            mid_out.stride(-1),
            mid_lse.stride(0),
            mid_lse.stride(1),
            mid_lse.stride(2) if write_split else 1,
            out.stride(0),
            out.stride(1),
            out.stride(2),
            scale,
            NUM_SPLITS=splits,
            NUM_KV_GROUPS=num_kv_groups,
            BLOCK_G=block_g,
            BLOCK_SIZE=block_size,
            HEAD_DIM=head_dim,
            HEAD_DIM_PAD=head_dim_pad,
            NUM_GROUPS=num_groups,
            GROUP_SIZE=group_size,
            USE_INT8_KV=use_int8,
            WRITE_SPLIT=write_split,
            num_warps=4,
        )
        if write_split:
            splits_pad = triton.next_power_of_2(splits)
            _flash_decode_splitk_stage2[(num_seqs, num_q_heads)](
                mid_out,
                mid_lse,
                out,
                mid_out.stride(0),
                mid_out.stride(1),
                mid_out.stride(2),
                mid_out.stride(3),
                mid_lse.stride(0),
                mid_lse.stride(1),
                mid_lse.stride(2),
                out.stride(0),
                out.stride(1),
                out.stride(2),
                NUM_SPLITS=splits,
                NUM_SPLITS_PAD=splits_pad,
                HEAD_DIM=head_dim,
                HEAD_DIM_PAD=head_dim_pad,
                num_warps=4,
            )
        return out

    # Fallback path for MHA (num_kv_groups == 1) or small block_size (< 16)
    if num_splits is None:
        splits = choose_flash_decode_splits(num_seqs, num_q_heads, max_blocks) if use_flash_decoding else 1
    else:
        splits = max(1, int(num_splits))

    if splits <= 1:
        _paged_decode_attention_kernel[(num_seqs, num_q_heads)](
            q_decode,
            k_cache,
            v_cache,
            ks_ptr,
            vs_ptr,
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
            ks_ptr.stride(0),
            ks_ptr.stride(1),
            ks_ptr.stride(2),
            stride_ksg,
            vs_ptr.stride(0),
            vs_ptr.stride(1),
            vs_ptr.stride(2),
            stride_vsg,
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
            NUM_GROUPS=num_groups,
            GROUP_SIZE=group_size,
            USE_INT8_KV=use_int8,
            num_warps=4,
        )
        return out

    mid_out = torch.empty(
        (num_seqs, num_q_heads, splits, head_dim),
        device=q_decode.device,
        dtype=torch.float32,
    )
    mid_lse = torch.empty(
        (num_seqs, num_q_heads, splits),
        device=q_decode.device,
        dtype=torch.float32,
    )
    splits_pad = triton.next_power_of_2(splits)

    _flash_decode_splitk_stage1[(num_seqs, num_q_heads, splits)](
        q_decode,
        k_cache,
        v_cache,
        ks_ptr,
        vs_ptr,
        decode_block_tables,
        decode_context_lens,
        mid_out,
        mid_lse,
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
        ks_ptr.stride(0),
        ks_ptr.stride(1),
        ks_ptr.stride(2),
        stride_ksg,
        vs_ptr.stride(0),
        vs_ptr.stride(1),
        vs_ptr.stride(2),
        stride_vsg,
        decode_block_tables.stride(0),
        decode_block_tables.stride(1),
        mid_out.stride(0),
        mid_out.stride(1),
        mid_out.stride(2),
        mid_out.stride(3),
        mid_lse.stride(0),
        mid_lse.stride(1),
        mid_lse.stride(2),
        scale,
        NUM_SPLITS=splits,
        NUM_KV_GROUPS=num_kv_groups,
        BLOCK_SIZE=block_size,
        HEAD_DIM=head_dim,
        HEAD_DIM_PAD=head_dim_pad,
        NUM_GROUPS=num_groups,
        GROUP_SIZE=group_size,
        USE_INT8_KV=use_int8,
        num_warps=4,
    )
    _flash_decode_splitk_stage2[(num_seqs, num_q_heads)](
        mid_out,
        mid_lse,
        out,
        mid_out.stride(0),
        mid_out.stride(1),
        mid_out.stride(2),
        mid_out.stride(3),
        mid_lse.stride(0),
        mid_lse.stride(1),
        mid_lse.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        NUM_SPLITS=splits,
        NUM_SPLITS_PAD=splits_pad,
        HEAD_DIM=head_dim,
        HEAD_DIM_PAD=head_dim_pad,
        num_warps=4,
    )
    return out
