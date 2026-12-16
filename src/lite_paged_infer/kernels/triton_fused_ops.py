from __future__ import annotations

import torch

from lite_paged_infer.kernels.triton_rmsnorm import TRITON_AVAILABLE

if TRITON_AVAILABLE:
    import triton
    import triton.language as tl

    @triton.jit
    def _silu_and_mul_kernel(
        gu_ptr,         # [n_rows, 2 * n_cols]
        out_ptr,        # [n_rows, n_cols]
        stride_gu_row,
        stride_out_row,
        n_cols,
        BLOCK_SIZE: tl.constexpr,
    ) -> None:
        """Fused SwiGLU activation: out = silu(gate) * up in one coalesced pass."""
        row_idx = tl.program_id(0)
        col_blk = tl.program_id(1)
        cols = col_blk * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = cols < n_cols

        row_base = gu_ptr + row_idx * stride_gu_row
        gate = tl.load(row_base + cols, mask=mask, other=0.0).to(tl.float32)
        up = tl.load(row_base + n_cols + cols, mask=mask, other=0.0).to(tl.float32)
        act = (gate * tl.sigmoid(gate)) * up
        tl.store(out_ptr + row_idx * stride_out_row + cols, act, mask=mask)

    @triton.jit
    def _fused_qkv_rope_kv_write_kernel(
        qkv_ptr,            # [num_tokens, (H_q + 2*H_kv)*D]
        cos_ptr,            # [num_tokens, D]
        sin_ptr,            # [num_tokens, D]
        slot_mapping_ptr,   # [num_tokens]
        q_out_ptr,          # [num_tokens, H_q, D]
        k_cache_ptr,        # [num_blocks, block_size, H_kv, D]
        v_cache_ptr,        # [num_blocks, block_size, H_kv, D]
        k_scales_ptr,       # [num_blocks, block_size, H_kv]
        v_scales_ptr,       # [num_blocks, block_size, H_kv]
        stride_qkv_t,
        stride_cos_t,
        stride_cos_d,
        stride_sin_t,
        stride_sin_d,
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
        stride_vsb,
        stride_vst,
        stride_vsh,
        NUM_Q_HEADS: tl.constexpr,
        NUM_KV_HEADS: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        HALF_D: tl.constexpr,
        HALF_D_PAD: tl.constexpr,
        CACHE_BLOCK_SIZE: tl.constexpr,
        USE_INT8_KV: tl.constexpr,
    ) -> None:
        """Rotate Q/K with RoPE and scatter K/V straight into paged blocks (optional INT8 quant)."""
        tok_idx = tl.program_id(0)
        head_idx = tl.program_id(1)

        offs_h = tl.arange(0, HALF_D_PAD)
        h_mask = offs_h < HALF_D

        cos_base = cos_ptr + tok_idx * stride_cos_t
        sin_base = sin_ptr + tok_idx * stride_sin_t
        c1 = tl.load(cos_base + offs_h * stride_cos_d, mask=h_mask, other=0.0)
        c2 = tl.load(cos_base + (HALF_D + offs_h) * stride_cos_d, mask=h_mask, other=0.0)
        s1 = tl.load(sin_base + offs_h * stride_sin_d, mask=h_mask, other=0.0)
        s2 = tl.load(sin_base + (HALF_D + offs_h) * stride_sin_d, mask=h_mask, other=0.0)

        qkv_row = qkv_ptr + tok_idx * stride_qkv_t

        if head_idx < NUM_Q_HEADS:
            q_col = head_idx * HEAD_DIM
            q1 = tl.load(qkv_row + q_col + offs_h, mask=h_mask, other=0.0)
            q2 = tl.load(qkv_row + q_col + HALF_D + offs_h, mask=h_mask, other=0.0)
            c1_q = c1.to(q1.dtype)
            c2_q = c2.to(q2.dtype)
            s1_q = s1.to(q1.dtype)
            s2_q = s2.to(q2.dtype)
            q_rot1 = (q1 * c1_q) + ((-q2) * s1_q)
            q_rot2 = (q2 * c2_q) + (q1 * s2_q)

            q_out_base = q_out_ptr + tok_idx * stride_qt + head_idx * stride_qh
            tl.store(q_out_base + offs_h * stride_qd, q_rot1, mask=h_mask)
            tl.store(q_out_base + (HALF_D + offs_h) * stride_qd, q_rot2, mask=h_mask)
            return

        kv_head_idx = head_idx - NUM_Q_HEADS
        slot = tl.load(slot_mapping_ptr + tok_idx)
        blk_id = slot // CACHE_BLOCK_SIZE
        blk_off = slot % CACHE_BLOCK_SIZE

        k_col = (NUM_Q_HEADS + kv_head_idx) * HEAD_DIM
        v_col = (NUM_Q_HEADS + NUM_KV_HEADS + kv_head_idx) * HEAD_DIM

        k1 = tl.load(qkv_row + k_col + offs_h, mask=h_mask, other=0.0)
        k2 = tl.load(qkv_row + k_col + HALF_D + offs_h, mask=h_mask, other=0.0)
        c1_k = c1.to(k1.dtype)
        c2_k = c2.to(k2.dtype)
        s1_k = s1.to(k1.dtype)
        s2_k = s2.to(k2.dtype)
        k_rot1 = (k1 * c1_k) + ((-k2) * s1_k)
        k_rot2 = (k2 * c2_k) + (k1 * s2_k)

        v1 = tl.load(qkv_row + v_col + offs_h, mask=h_mask, other=0.0)
        v2 = tl.load(qkv_row + v_col + HALF_D + offs_h, mask=h_mask, other=0.0)

        k_dst = k_cache_ptr + blk_id * stride_kb + blk_off * stride_kt + kv_head_idx * stride_kh
        v_dst = v_cache_ptr + blk_id * stride_vb + blk_off * stride_vt + kv_head_idx * stride_vh

        if USE_INT8_KV:
            kr1_f = k_rot1.to(tl.float32)
            kr2_f = k_rot2.to(tl.float32)
            k_max = tl.maximum(
                tl.max(tl.where(h_mask, tl.abs(kr1_f), 0.0), axis=0),
                tl.max(tl.where(h_mask, tl.abs(kr2_f), 0.0), axis=0),
            )
            k_sc = tl.maximum(k_max / 127.0, 1e-8)
            k_q1 = tl.extra.cuda.libdevice.rint(kr1_f / k_sc)
            k_q2 = tl.extra.cuda.libdevice.rint(kr2_f / k_sc)
            k_q1 = tl.maximum(tl.minimum(k_q1, 127.0), -127.0).to(tl.int8)
            k_q2 = tl.maximum(tl.minimum(k_q2, 127.0), -127.0).to(tl.int8)
            tl.store(k_dst + offs_h * stride_kd, k_q1, mask=h_mask)
            tl.store(k_dst + (HALF_D + offs_h) * stride_kd, k_q2, mask=h_mask)
            tl.store(
                k_scales_ptr + blk_id * stride_ksb + blk_off * stride_kst + kv_head_idx * stride_ksh,
                k_sc,
            )

            v1_f = v1.to(tl.float32)
            v2_f = v2.to(tl.float32)
            v_max = tl.maximum(
                tl.max(tl.where(h_mask, tl.abs(v1_f), 0.0), axis=0),
                tl.max(tl.where(h_mask, tl.abs(v2_f), 0.0), axis=0),
            )
            v_sc = tl.maximum(v_max / 127.0, 1e-8)
            v_q1 = tl.extra.cuda.libdevice.rint(v1_f / v_sc)
            v_q2 = tl.extra.cuda.libdevice.rint(v2_f / v_sc)
            v_q1 = tl.maximum(tl.minimum(v_q1, 127.0), -127.0).to(tl.int8)
            v_q2 = tl.maximum(tl.minimum(v_q2, 127.0), -127.0).to(tl.int8)
            tl.store(v_dst + offs_h * stride_vd, v_q1, mask=h_mask)
            tl.store(v_dst + (HALF_D + offs_h) * stride_vd, v_q2, mask=h_mask)
            tl.store(
                v_scales_ptr + blk_id * stride_vsb + blk_off * stride_vst + kv_head_idx * stride_vsh,
                v_sc,
            )
        else:
            tl.store(k_dst + offs_h * stride_kd, k_rot1, mask=h_mask)
            tl.store(k_dst + (HALF_D + offs_h) * stride_kd, k_rot2, mask=h_mask)
            tl.store(v_dst + offs_h * stride_vd, v1, mask=h_mask)
            tl.store(v_dst + (HALF_D + offs_h) * stride_vd, v2, mask=h_mask)

    @triton.jit
    def _fused_qkv_rope_had_kv_write_kernel(
        qkv_ptr,
        cos_ptr,
        sin_ptr,
        h_mat_ptr,
        slot_mapping_ptr,
        q_out_ptr,
        k_cache_ptr,
        v_cache_ptr,
        k_scales_ptr,
        v_scales_ptr,
        stride_qkv_t,
        stride_cos_t,
        stride_cos_d,
        stride_sin_t,
        stride_sin_d,
        stride_hr,
        stride_hc,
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
        NUM_Q_HEADS: tl.constexpr,
        NUM_KV_HEADS: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        HALF_D: tl.constexpr,
        BLOCK_Q: tl.constexpr,
        BLOCK_KV2: tl.constexpr,
        HALF_GROUPS: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        CACHE_BLOCK_SIZE: tl.constexpr,
    ) -> None:
        """Fuse QKV RoPE + Walsh-Hadamard rotation + group-wise INT8 KV scatter in 2 CTAs/token."""
        tok_idx = tl.program_id(0)
        kind = tl.program_id(1)

        offs_h = tl.arange(0, HALF_D)
        cos_base = cos_ptr + tok_idx * stride_cos_t
        sin_base = sin_ptr + tok_idx * stride_sin_t
        c1 = tl.load(cos_base + offs_h * stride_cos_d)
        c2 = tl.load(cos_base + (HALF_D + offs_h) * stride_cos_d)
        s1 = tl.load(sin_base + offs_h * stride_sin_d)
        s2 = tl.load(sin_base + (HALF_D + offs_h) * stride_sin_d)

        h11 = tl.load(h_mat_ptr + offs_h[:, None] * stride_hr + offs_h[None, :] * stride_hc)
        h21 = tl.load(h_mat_ptr + (HALF_D + offs_h[:, None]) * stride_hr + offs_h[None, :] * stride_hc)
        h12 = tl.load(h_mat_ptr + offs_h[:, None] * stride_hr + (HALF_D + offs_h[None, :]) * stride_hc)
        h22 = tl.load(
            h_mat_ptr + (HALF_D + offs_h[:, None]) * stride_hr + (HALF_D + offs_h[None, :]) * stride_hc
        )

        qkv_row = qkv_ptr + tok_idx * stride_qkv_t

        if kind == 0:
            offs_m = tl.arange(0, BLOCK_Q)
            m_mask = offs_m < NUM_Q_HEADS
            q_col = offs_m[:, None] * HEAD_DIM
            q1 = tl.load(qkv_row + q_col + offs_h[None, :], mask=m_mask[:, None], other=0.0)
            q2 = tl.load(qkv_row + q_col + HALF_D + offs_h[None, :], mask=m_mask[:, None], other=0.0)
            q_r1 = (q1 * c1[None, :].to(q1.dtype)) + ((-q2) * s1[None, :].to(q1.dtype))
            q_r2 = (q2 * c2[None, :].to(q2.dtype)) + (q1 * s2[None, :].to(q2.dtype))

            qh1 = (tl.dot(q_r1, h11.to(q1.dtype)) + tl.dot(q_r2, h21.to(q1.dtype))).to(q1.dtype)
            qh2 = (tl.dot(q_r1, h12.to(q1.dtype)) + tl.dot(q_r2, h22.to(q1.dtype))).to(q1.dtype)

            q_out_base = q_out_ptr + tok_idx * stride_qt + offs_m[:, None] * stride_qh
            tl.store(q_out_base + offs_h[None, :] * stride_qd, qh1, mask=m_mask[:, None])
            tl.store(
                q_out_base + (HALF_D + offs_h[None, :]) * stride_qd, qh2, mask=m_mask[:, None]
            )
            return

        offs_kv = tl.arange(0, BLOCK_KV2)
        is_k = offs_kv < NUM_KV_HEADS
        is_v = (offs_kv >= NUM_KV_HEADS) & (offs_kv < 2 * NUM_KV_HEADS)
        kv_valid = is_k | is_v
        v_head = offs_kv - NUM_KV_HEADS
        kv_col = tl.where(
            is_k,
            (NUM_Q_HEADS + offs_kv) * HEAD_DIM,
            (NUM_Q_HEADS + NUM_KV_HEADS + v_head) * HEAD_DIM,
        )

        x1 = tl.load(qkv_row + kv_col[:, None] + offs_h[None, :], mask=kv_valid[:, None], other=0.0)
        x2 = tl.load(
            qkv_row + kv_col[:, None] + HALF_D + offs_h[None, :], mask=kv_valid[:, None], other=0.0
        )
        r1 = tl.where(
            is_k[:, None], (x1 * c1[None, :].to(x1.dtype)) + ((-x2) * s1[None, :].to(x1.dtype)), x1
        )
        r2 = tl.where(
            is_k[:, None], (x2 * c2[None, :].to(x2.dtype)) + (x1 * s2[None, :].to(x2.dtype)), x2
        )

        had1 = tl.dot(r1, h11.to(x1.dtype)) + tl.dot(r2, h21.to(x1.dtype))
        had2 = tl.dot(r1, h12.to(x1.dtype)) + tl.dot(r2, h22.to(x1.dtype))

        g1 = tl.reshape(had1, [BLOCK_KV2, HALF_GROUPS, GROUP_SIZE])
        sc1 = tl.maximum(tl.max(tl.abs(g1), axis=2) / 127.0, 1e-8)
        q1 = tl.extra.cuda.libdevice.rint(g1 / sc1[:, :, None])
        q1 = tl.maximum(tl.minimum(q1, 127.0), -127.0).to(tl.int8)
        q1_flat = tl.reshape(q1, [BLOCK_KV2, HALF_D])

        g2 = tl.reshape(had2, [BLOCK_KV2, HALF_GROUPS, GROUP_SIZE])
        sc2 = tl.maximum(tl.max(tl.abs(g2), axis=2) / 127.0, 1e-8)
        q2 = tl.extra.cuda.libdevice.rint(g2 / sc2[:, :, None])
        q2 = tl.maximum(tl.minimum(q2, 127.0), -127.0).to(tl.int8)
        q2_flat = tl.reshape(q2, [BLOCK_KV2, HALF_D])

        slot = tl.load(slot_mapping_ptr + tok_idx)
        blk_id = slot // CACHE_BLOCK_SIZE
        blk_off = slot % CACHE_BLOCK_SIZE

        k_dst = k_cache_ptr + blk_id * stride_kb + blk_off * stride_kt + offs_kv[:, None] * stride_kh
        tl.store(k_dst + offs_h[None, :] * stride_kd, q1_flat, mask=is_k[:, None])
        tl.store(k_dst + (HALF_D + offs_h[None, :]) * stride_kd, q2_flat, mask=is_k[:, None])

        v_dst = v_cache_ptr + blk_id * stride_vb + blk_off * stride_vt + v_head[:, None] * stride_vh
        tl.store(v_dst + offs_h[None, :] * stride_vd, q1_flat, mask=is_v[:, None])
        tl.store(v_dst + (HALF_D + offs_h[None, :]) * stride_vd, q2_flat, mask=is_v[:, None])

        offs_g = tl.arange(0, HALF_GROUPS)
        ks_dst = k_scales_ptr + blk_id * stride_ksb + blk_off * stride_kst + offs_kv[:, None] * stride_ksh
        tl.store(ks_dst + offs_g[None, :] * stride_ksg, sc1, mask=is_k[:, None])
        tl.store(ks_dst + (HALF_GROUPS + offs_g[None, :]) * stride_ksg, sc2, mask=is_k[:, None])

        vs_dst = v_scales_ptr + blk_id * stride_vsb + blk_off * stride_vst + v_head[:, None] * stride_vsh
        tl.store(vs_dst + offs_g[None, :] * stride_vsg, sc1, mask=is_v[:, None])
        tl.store(vs_dst + (HALF_GROUPS + offs_g[None, :]) * stride_vsg, sc2, mask=is_v[:, None])

    @triton.jit
    def _patch_next_input_ids_kernel(
        dst_input_ids_ptr,
        src_tokens_ptr,
        src_row_map_ptr,
        n_items,
        BLOCK_SIZE: tl.constexpr,
    ) -> None:
        """Overwrite continuing request token IDs directly on GPU for zero-sync async decode."""
        offs = tl.arange(0, BLOCK_SIZE)
        mask = offs < n_items
        src_idx = tl.load(src_row_map_ptr + offs, mask=mask, other=-1)
        patch_mask = mask & (src_idx >= 0)
        tok = tl.load(src_tokens_ptr + tl.maximum(src_idx, 0), mask=patch_mask, other=0)
        tl.store(dst_input_ids_ptr + offs, tok, mask=patch_mask)


def triton_silu_and_mul(gate_up: torch.Tensor) -> torch.Tensor:
    """Compute silu(gate) * up on packed [..., 2 * N] input using a coalesced Triton kernel."""
    if not TRITON_AVAILABLE or not gate_up.is_cuda:
        gate, up = gate_up.chunk(2, dim=-1)
        return torch.nn.functional.silu(gate) * up

    n_cols = gate_up.shape[-1] // 2
    out_shape = (*gate_up.shape[:-1], n_cols)
    gu_2d = gate_up.contiguous().view(-1, 2 * n_cols)
    n_rows = gu_2d.shape[0]
    out = torch.empty((n_rows, n_cols), device=gate_up.device, dtype=gate_up.dtype)
    if n_rows > 0:
        block_size = 512 if n_rows <= 8 else 1024
        grid = (n_rows, triton.cdiv(n_cols, block_size))
        _silu_and_mul_kernel[grid](
            gu_2d,
            out,
            gu_2d.stride(0),
            out.stride(0),
            n_cols,
            BLOCK_SIZE=block_size,
            num_warps=4,
        )
    return out.view(*out_shape)


def triton_fused_qkv_rope_and_kv_write(
    qkv: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    slot_mapping: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    k_scales: torch.Tensor | None = None,
    v_scales: torch.Tensor | None = None,
    hadamard_mat: torch.Tensor | None = None,
    group_size: int = 16,
    out_q: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply RoPE to Q & K in packed [T, (H_q+2*H_kv)*D] and scatter K/V into paged blocks."""
    if not TRITON_AVAILABLE or not qkv.is_cuda:
        raise RuntimeError("triton_fused_qkv_rope_and_kv_write requires Triton and CUDA tensors")

    qkv_2d = qkv.contiguous().view(-1, (num_q_heads + 2 * num_kv_heads) * head_dim)
    num_tokens = qkv_2d.shape[0]
    cos_2d = cos.contiguous().view(num_tokens, head_dim)
    sin_2d = sin.contiguous().view(num_tokens, head_dim)
    q_out = (
        out_q
        if out_q is not None
        else torch.empty((num_tokens, num_q_heads, head_dim), device=qkv.device, dtype=qkv.dtype)
    )
    if num_tokens == 0:
        return q_out

    use_int8 = k_scales is not None and v_scales is not None
    ks_ptr = k_scales if use_int8 else k_cache
    vs_ptr = v_scales if use_int8 else v_cache
    assert ks_ptr is not None and vs_ptr is not None

    half_d = head_dim // 2
    half_d_pad = triton.next_power_of_2(half_d)
    cache_block_size = k_cache.shape[1]

    if (
        hadamard_mat is not None
        and use_int8
        and ks_ptr.ndim == 4
        and half_d >= group_size
        and (half_d & (half_d - 1) == 0)
    ):
        block_q = max(16, triton.next_power_of_2(num_q_heads))
        block_kv2 = max(16, triton.next_power_of_2(2 * num_kv_heads))
        half_groups = half_d // group_size
        _fused_qkv_rope_had_kv_write_kernel[(num_tokens, 2)](
            qkv_2d,
            cos_2d,
            sin_2d,
            hadamard_mat,
            slot_mapping,
            q_out,
            k_cache,
            v_cache,
            ks_ptr,
            vs_ptr,
            qkv_2d.stride(0),
            cos_2d.stride(0),
            cos_2d.stride(1),
            sin_2d.stride(0),
            sin_2d.stride(1),
            hadamard_mat.stride(0),
            hadamard_mat.stride(1),
            q_out.stride(0),
            q_out.stride(1),
            q_out.stride(2),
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
            ks_ptr.stride(3),
            vs_ptr.stride(0),
            vs_ptr.stride(1),
            vs_ptr.stride(2),
            vs_ptr.stride(3),
            NUM_Q_HEADS=num_q_heads,
            NUM_KV_HEADS=num_kv_heads,
            HEAD_DIM=head_dim,
            HALF_D=half_d,
            BLOCK_Q=block_q,
            BLOCK_KV2=block_kv2,
            HALF_GROUPS=half_groups,
            GROUP_SIZE=group_size,
            CACHE_BLOCK_SIZE=cache_block_size,
            num_warps=4,
        )
        return q_out

    _fused_qkv_rope_kv_write_kernel[(num_tokens, num_q_heads + num_kv_heads)](
        qkv_2d,
        cos_2d,
        sin_2d,
        slot_mapping,
        q_out,
        k_cache,
        v_cache,
        ks_ptr,
        vs_ptr,
        qkv_2d.stride(0),
        cos_2d.stride(0),
        cos_2d.stride(1),
        sin_2d.stride(0),
        sin_2d.stride(1),
        q_out.stride(0),
        q_out.stride(1),
        q_out.stride(2),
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
        vs_ptr.stride(0),
        vs_ptr.stride(1),
        vs_ptr.stride(2),
        NUM_Q_HEADS=num_q_heads,
        NUM_KV_HEADS=num_kv_heads,
        HEAD_DIM=head_dim,
        HALF_D=half_d,
        HALF_D_PAD=half_d_pad,
        CACHE_BLOCK_SIZE=cache_block_size,
        USE_INT8_KV=use_int8,
        num_warps=2,
    )
    return q_out


def triton_patch_next_input_ids(
    dst_input_ids: torch.Tensor,
    src_tokens: torch.Tensor,
    src_row_map: torch.Tensor,
    num_items: int,
) -> None:
    """Patch continuing request input_ids on GPU from previous step's output_argmax."""
    if num_items <= 0 or not TRITON_AVAILABLE or not dst_input_ids.is_cuda:
        return
    block_size = triton.next_power_of_2(num_items)
    _patch_next_input_ids_kernel[(1,)](
        dst_input_ids,
        src_tokens,
        src_row_map,
        num_items,
        BLOCK_SIZE=block_size,
        num_warps=2 if block_size <= 64 else 4,
    )
