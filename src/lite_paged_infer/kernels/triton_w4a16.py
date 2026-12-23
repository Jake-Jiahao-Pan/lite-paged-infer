from __future__ import annotations

import torch
import torch.nn.functional as F

from lite_paged_infer.kernels.triton_rmsnorm import (
    TRITON_AVAILABLE,
    triton_fused_add_rms_norm_inplace,
)
from lite_paged_infer.kernels.triton_fused_ops import triton_silu_and_mul

if TRITON_AVAILABLE:
    import triton
    import triton.language as tl

    from lite_paged_infer.kernels.triton_w8a16 import (
        _lm_head_argmax_s2_kernel,
        _splitk_s2_add_rmsnorm_kernel,
    )

    @triton.jit
    def _w4a16_bk128_linear_kernel(
        a_ptr,
        w_packed_ptr,
        scales_t_ptr,
        mins_t_ptr,
        bias_ptr,
        c_ptr,
        M,
        N,
        K,
        stride_am,
        stride_ak,
        stride_wn,
        stride_wk2,
        stride_sg,
        stride_sn,
        stride_cm,
        stride_cn,
        HAS_BIAS: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ) -> None:
        """Coalesced BK=128 asymmetric W4A16 GEMM with transposed [G, N] 1D scale/min loads."""
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_hk = tl.arange(0, 64)
        n_mask = offs_n < N
        m_mask = offs_m < M

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for kb in range(0, K // 128):
            k_base = kb * 128
            k2_base = kb * 64
            p = tl.load(
                w_packed_ptr
                + offs_n[:, None] * stride_wn
                + (k2_base + offs_hk[None, :]) * stride_wk2,
                mask=n_mask[:, None],
                other=0,
                eviction_policy="evict_first",
            ).to(tl.int32)
            a_lo = tl.load(
                a_ptr + offs_m[:, None] * stride_am + (k_base + offs_hk[None, :]) * stride_ak,
                mask=m_mask[:, None],
                other=0.0,
            )
            a_hi = tl.load(
                a_ptr + offs_m[:, None] * stride_am + (k_base + 64 + offs_hk[None, :]) * stride_ak,
                mask=m_mask[:, None],
                other=0.0,
            )

            if GROUP_SIZE == 64:
                g0 = kb * 2
                sc_lo = tl.load(
                    scales_t_ptr + g0 * stride_sg + offs_n * stride_sn, mask=n_mask, other=1.0
                ).to(a_lo.dtype)[:, None]
                mn_lo = tl.load(
                    mins_t_ptr + g0 * stride_sg + offs_n * stride_sn, mask=n_mask, other=0.0
                ).to(a_lo.dtype)[:, None]
                sc_hi = tl.load(
                    scales_t_ptr + (g0 + 1) * stride_sg + offs_n * stride_sn,
                    mask=n_mask,
                    other=1.0,
                ).to(a_hi.dtype)[:, None]
                mn_hi = tl.load(
                    mins_t_ptr + (g0 + 1) * stride_sg + offs_n * stride_sn, mask=n_mask, other=0.0
                ).to(a_hi.dtype)[:, None]
            else:
                g0 = kb * 4
                is_first = offs_hk[None, :] < 32
                sc0 = tl.load(
                    scales_t_ptr + (g0 + 0) * stride_sg + offs_n * stride_sn, mask=n_mask, other=1.0
                ).to(a_lo.dtype)[:, None]
                sc1 = tl.load(
                    scales_t_ptr + (g0 + 1) * stride_sg + offs_n * stride_sn, mask=n_mask, other=1.0
                ).to(a_lo.dtype)[:, None]
                sc2 = tl.load(
                    scales_t_ptr + (g0 + 2) * stride_sg + offs_n * stride_sn, mask=n_mask, other=1.0
                ).to(a_hi.dtype)[:, None]
                sc3 = tl.load(
                    scales_t_ptr + (g0 + 3) * stride_sg + offs_n * stride_sn, mask=n_mask, other=1.0
                ).to(a_hi.dtype)[:, None]
                mn0 = tl.load(
                    mins_t_ptr + (g0 + 0) * stride_sg + offs_n * stride_sn, mask=n_mask, other=0.0
                ).to(a_lo.dtype)[:, None]
                mn1 = tl.load(
                    mins_t_ptr + (g0 + 1) * stride_sg + offs_n * stride_sn, mask=n_mask, other=0.0
                ).to(a_lo.dtype)[:, None]
                mn2 = tl.load(
                    mins_t_ptr + (g0 + 2) * stride_sg + offs_n * stride_sn, mask=n_mask, other=0.0
                ).to(a_hi.dtype)[:, None]
                mn3 = tl.load(
                    mins_t_ptr + (g0 + 3) * stride_sg + offs_n * stride_sn, mask=n_mask, other=0.0
                ).to(a_hi.dtype)[:, None]
                sc_lo = tl.where(is_first, sc0, sc1)
                mn_lo = tl.where(is_first, mn0, mn1)
                sc_hi = tl.where(is_first, sc2, sc3)
                mn_hi = tl.where(is_first, mn2, mn3)

            w_lo = (p & 0x0F).to(a_lo.dtype) * sc_lo + mn_lo
            w_hi = ((p >> 4) & 0x0F).to(a_hi.dtype) * sc_hi + mn_hi
            acc += tl.dot(a_lo, tl.trans(w_lo)) + tl.dot(a_hi, tl.trans(w_hi))

        if HAS_BIAS:
            bias = tl.load(bias_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)
            acc = acc + bias[None, :]

        tl.store(
            c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn,
            acc.to(c_ptr.dtype.element_ty),
            mask=m_mask[:, None] & n_mask[None, :],
        )

    @triton.jit
    def _w4a16_bk128_splitk_s1_kernel(
        a_ptr,
        w_packed_ptr,
        scales_t_ptr,
        mins_t_ptr,
        mid_ptr,
        M,
        N,
        K,
        stride_am,
        stride_ak,
        stride_wn,
        stride_wk2,
        stride_sg,
        stride_sn,
        stride_mm,
        stride_ms,
        stride_mn,
        GROUP_SIZE: tl.constexpr,
        SPLIT_K: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ) -> None:
        """Deterministic Split-K=4 Stage 1 for small-N, large-K W4A16 decode projections."""
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        pid_s = tl.program_id(2)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_hk = tl.arange(0, 64)
        n_mask = offs_n < N
        m_mask = offs_m < M

        total_blks = K // 128
        blks_per_split = tl.cdiv(total_blks, SPLIT_K)
        kb_start = pid_s * blks_per_split
        kb_end = tl.minimum(kb_start + blks_per_split, total_blks)

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for kb in range(kb_start, kb_end):
            k_base = kb * 128
            k2_base = kb * 64
            p = tl.load(
                w_packed_ptr
                + offs_n[:, None] * stride_wn
                + (k2_base + offs_hk[None, :]) * stride_wk2,
                mask=n_mask[:, None],
                other=0,
                eviction_policy="evict_first",
            ).to(tl.int32)
            a_lo = tl.load(
                a_ptr + offs_m[:, None] * stride_am + (k_base + offs_hk[None, :]) * stride_ak,
                mask=m_mask[:, None],
                other=0.0,
            )
            a_hi = tl.load(
                a_ptr + offs_m[:, None] * stride_am + (k_base + 64 + offs_hk[None, :]) * stride_ak,
                mask=m_mask[:, None],
                other=0.0,
            )

            if GROUP_SIZE == 64:
                g0 = kb * 2
                sc_lo = tl.load(
                    scales_t_ptr + g0 * stride_sg + offs_n * stride_sn, mask=n_mask, other=1.0
                ).to(a_lo.dtype)[:, None]
                mn_lo = tl.load(
                    mins_t_ptr + g0 * stride_sg + offs_n * stride_sn, mask=n_mask, other=0.0
                ).to(a_lo.dtype)[:, None]
                sc_hi = tl.load(
                    scales_t_ptr + (g0 + 1) * stride_sg + offs_n * stride_sn,
                    mask=n_mask,
                    other=1.0,
                ).to(a_hi.dtype)[:, None]
                mn_hi = tl.load(
                    mins_t_ptr + (g0 + 1) * stride_sg + offs_n * stride_sn, mask=n_mask, other=0.0
                ).to(a_hi.dtype)[:, None]
            else:
                g0 = kb * 4
                is_first = offs_hk[None, :] < 32
                sc0 = tl.load(
                    scales_t_ptr + (g0 + 0) * stride_sg + offs_n * stride_sn, mask=n_mask, other=1.0
                ).to(a_lo.dtype)[:, None]
                sc1 = tl.load(
                    scales_t_ptr + (g0 + 1) * stride_sg + offs_n * stride_sn, mask=n_mask, other=1.0
                ).to(a_lo.dtype)[:, None]
                sc2 = tl.load(
                    scales_t_ptr + (g0 + 2) * stride_sg + offs_n * stride_sn, mask=n_mask, other=1.0
                ).to(a_hi.dtype)[:, None]
                sc3 = tl.load(
                    scales_t_ptr + (g0 + 3) * stride_sg + offs_n * stride_sn, mask=n_mask, other=1.0
                ).to(a_hi.dtype)[:, None]
                mn0 = tl.load(
                    mins_t_ptr + (g0 + 0) * stride_sg + offs_n * stride_sn, mask=n_mask, other=0.0
                ).to(a_lo.dtype)[:, None]
                mn1 = tl.load(
                    mins_t_ptr + (g0 + 1) * stride_sg + offs_n * stride_sn, mask=n_mask, other=0.0
                ).to(a_lo.dtype)[:, None]
                mn2 = tl.load(
                    mins_t_ptr + (g0 + 2) * stride_sg + offs_n * stride_sn, mask=n_mask, other=0.0
                ).to(a_hi.dtype)[:, None]
                mn3 = tl.load(
                    mins_t_ptr + (g0 + 3) * stride_sg + offs_n * stride_sn, mask=n_mask, other=0.0
                ).to(a_hi.dtype)[:, None]
                sc_lo = tl.where(is_first, sc0, sc1)
                mn_lo = tl.where(is_first, mn0, mn1)
                sc_hi = tl.where(is_first, sc2, sc3)
                mn_hi = tl.where(is_first, mn2, mn3)

            w_lo = (p & 0x0F).to(a_lo.dtype) * sc_lo + mn_lo
            w_hi = ((p >> 4) & 0x0F).to(a_hi.dtype) * sc_hi + mn_hi
            acc += tl.dot(a_lo, tl.trans(w_lo)) + tl.dot(a_hi, tl.trans(w_hi))

        tl.store(
            mid_ptr + offs_m[:, None] * stride_mm + pid_s * stride_ms + offs_n[None, :] * stride_mn,
            acc,
            mask=m_mask[:, None] & n_mask[None, :],
        )

    @triton.jit
    def _w4a16_splitk_s2_kernel(
        mid_ptr,
        bias_ptr,
        out_ptr,
        M,
        N,
        stride_mm,
        stride_ms,
        stride_mn,
        stride_om,
        stride_on,
        HAS_BIAS: tl.constexpr,
        SPLIT_K: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ) -> None:
        """Deterministic Split-K Stage 2 reduction + optional bias."""
        m_idx = tl.program_id(0)
        n_blk = tl.program_id(1)
        offs_n = n_blk * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = offs_n < N
        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for s in tl.static_range(SPLIT_K):
            acc += tl.load(
                mid_ptr + m_idx * stride_mm + s * stride_ms + offs_n * stride_mn,
                mask=mask,
                other=0.0,
            )
        if HAS_BIAS:
            acc += tl.load(bias_ptr + offs_n, mask=mask, other=0.0).to(tl.float32)
        tl.store(
            out_ptr + m_idx * stride_om + offs_n * stride_on,
            acc.to(out_ptr.dtype.element_ty),
            mask=mask,
        )

    @triton.jit
    def _w4a16_bk2g_linear_kernel(
        a_ptr,
        w_packed_ptr,
        scales_t_ptr,
        mins_t_ptr,
        bias_ptr,
        c_ptr,
        M,
        N,
        K,
        stride_am,
        stride_ak,
        stride_wn,
        stride_wk2,
        stride_sg,
        stride_sn,
        stride_cm,
        stride_cn,
        HAS_BIAS: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ) -> None:
        """General BLOCK_K = 2 * GROUP_SIZE coalesced W4A16 kernel when K is not a multiple of 128."""
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_g = tl.arange(0, GROUP_SIZE)
        n_mask = offs_n < N
        m_mask = offs_m < M

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for kb in range(0, K // (2 * GROUP_SIZE)):
            k_base = kb * (2 * GROUP_SIZE)
            k2_base = kb * GROUP_SIZE
            g0 = kb * 2
            sc_lo = tl.load(
                scales_t_ptr + g0 * stride_sg + offs_n * stride_sn, mask=n_mask, other=1.0
            ).to(tl.float16)[:, None]
            mn_lo = tl.load(
                mins_t_ptr + g0 * stride_sg + offs_n * stride_sn, mask=n_mask, other=0.0
            ).to(tl.float16)[:, None]
            sc_hi = tl.load(
                scales_t_ptr + (g0 + 1) * stride_sg + offs_n * stride_sn, mask=n_mask, other=1.0
            ).to(tl.float16)[:, None]
            mn_hi = tl.load(
                mins_t_ptr + (g0 + 1) * stride_sg + offs_n * stride_sn, mask=n_mask, other=0.0
            ).to(tl.float16)[:, None]
            p = tl.load(
                w_packed_ptr
                + offs_n[:, None] * stride_wn
                + (k2_base + offs_g[None, :]) * stride_wk2,
                mask=n_mask[:, None],
                other=0,
                eviction_policy="evict_first",
            ).to(tl.int32)
            a_lo = tl.load(
                a_ptr + offs_m[:, None] * stride_am + (k_base + offs_g[None, :]) * stride_ak,
                mask=m_mask[:, None],
                other=0.0,
            )
            a_hi = tl.load(
                a_ptr
                + offs_m[:, None] * stride_am
                + (k_base + GROUP_SIZE + offs_g[None, :]) * stride_ak,
                mask=m_mask[:, None],
                other=0.0,
            )
            w_lo = (p & 0x0F).to(a_lo.dtype) * sc_lo.to(a_lo.dtype) + mn_lo.to(a_lo.dtype)
            w_hi = ((p >> 4) & 0x0F).to(a_hi.dtype) * sc_hi.to(a_hi.dtype) + mn_hi.to(a_hi.dtype)
            acc += tl.dot(a_lo, tl.trans(w_lo)) + tl.dot(a_hi, tl.trans(w_hi))

        if HAS_BIAS:
            bias = tl.load(bias_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)
            acc = acc + bias[None, :]

        tl.store(
            c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn,
            acc.to(c_ptr.dtype.element_ty),
            mask=m_mask[:, None] & n_mask[None, :],
        )

    @triton.jit
    def _w4a16_lm_head_argmax_s1_kernel(
        a_ptr,
        w_packed_ptr,
        scales_t_ptr,
        mins_t_ptr,
        blk_val_ptr,
        blk_idx_ptr,
        M,
        V,
        K,
        stride_am,
        stride_ak,
        stride_wn,
        stride_wk2,
        stride_sg,
        stride_sn,
        stride_bm,
        stride_bn,
        GROUP_SIZE: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ) -> None:
        """Fused W4A16 BK=128 LM-Head projection + per-tile argmax (zero [M, V] HBM write)."""
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_hk = tl.arange(0, 64)
        n_mask = offs_n < V
        m_mask = offs_m < M

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for kb in range(0, K // 128):
            k_base = kb * 128
            k2_base = kb * 64
            p = tl.load(
                w_packed_ptr
                + offs_n[:, None] * stride_wn
                + (k2_base + offs_hk[None, :]) * stride_wk2,
                mask=n_mask[:, None],
                other=0,
                eviction_policy="evict_first",
            ).to(tl.int32)
            a_lo = tl.load(
                a_ptr + offs_m[:, None] * stride_am + (k_base + offs_hk[None, :]) * stride_ak,
                mask=m_mask[:, None],
                other=0.0,
            )
            a_hi = tl.load(
                a_ptr + offs_m[:, None] * stride_am + (k_base + 64 + offs_hk[None, :]) * stride_ak,
                mask=m_mask[:, None],
                other=0.0,
            )
            if GROUP_SIZE == 64:
                g0 = kb * 2
                sc_lo = tl.load(
                    scales_t_ptr + g0 * stride_sg + offs_n * stride_sn, mask=n_mask, other=1.0
                ).to(a_lo.dtype)[:, None]
                mn_lo = tl.load(
                    mins_t_ptr + g0 * stride_sg + offs_n * stride_sn, mask=n_mask, other=0.0
                ).to(a_lo.dtype)[:, None]
                sc_hi = tl.load(
                    scales_t_ptr + (g0 + 1) * stride_sg + offs_n * stride_sn,
                    mask=n_mask,
                    other=1.0,
                ).to(a_hi.dtype)[:, None]
                mn_hi = tl.load(
                    mins_t_ptr + (g0 + 1) * stride_sg + offs_n * stride_sn, mask=n_mask, other=0.0
                ).to(a_hi.dtype)[:, None]
            else:
                g0 = kb * 4
                is_first = offs_hk[None, :] < 32
                sc0 = tl.load(
                    scales_t_ptr + (g0 + 0) * stride_sg + offs_n * stride_sn, mask=n_mask, other=1.0
                ).to(a_lo.dtype)[:, None]
                sc1 = tl.load(
                    scales_t_ptr + (g0 + 1) * stride_sg + offs_n * stride_sn, mask=n_mask, other=1.0
                ).to(a_lo.dtype)[:, None]
                sc2 = tl.load(
                    scales_t_ptr + (g0 + 2) * stride_sg + offs_n * stride_sn, mask=n_mask, other=1.0
                ).to(a_hi.dtype)[:, None]
                sc3 = tl.load(
                    scales_t_ptr + (g0 + 3) * stride_sg + offs_n * stride_sn, mask=n_mask, other=1.0
                ).to(a_hi.dtype)[:, None]
                mn0 = tl.load(
                    mins_t_ptr + (g0 + 0) * stride_sg + offs_n * stride_sn, mask=n_mask, other=0.0
                ).to(a_lo.dtype)[:, None]
                mn1 = tl.load(
                    mins_t_ptr + (g0 + 1) * stride_sg + offs_n * stride_sn, mask=n_mask, other=0.0
                ).to(a_lo.dtype)[:, None]
                mn2 = tl.load(
                    mins_t_ptr + (g0 + 2) * stride_sg + offs_n * stride_sn, mask=n_mask, other=0.0
                ).to(a_hi.dtype)[:, None]
                mn3 = tl.load(
                    mins_t_ptr + (g0 + 3) * stride_sg + offs_n * stride_sn, mask=n_mask, other=0.0
                ).to(a_hi.dtype)[:, None]
                sc_lo = tl.where(is_first, sc0, sc1)
                mn_lo = tl.where(is_first, mn0, mn1)
                sc_hi = tl.where(is_first, sc2, sc3)
                mn_hi = tl.where(is_first, mn2, mn3)

            w_lo = (p & 0x0F).to(a_lo.dtype) * sc_lo + mn_lo
            w_hi = ((p >> 4) & 0x0F).to(a_hi.dtype) * sc_hi + mn_hi
            acc += tl.dot(a_lo, tl.trans(w_lo)) + tl.dot(a_hi, tl.trans(w_hi))

        logits = tl.where(n_mask[None, :], acc, -float("inf"))
        max_v, local_i = tl.max(logits, axis=1, return_indices=True)
        global_i = pid_n * BLOCK_N + local_i
        tl.store(blk_val_ptr + offs_m * stride_bm + pid_n * stride_bn, max_v, mask=m_mask)
        tl.store(
            blk_idx_ptr + offs_m * stride_bm + pid_n * stride_bn,
            global_i.to(tl.int64),
            mask=m_mask,
        )

    @triton.jit
    def _w4a16_embedding_kernel(
        ids_ptr,
        w_packed_ptr,
        scales_t_ptr,
        mins_t_ptr,
        out_ptr,
        stride_wn,
        stride_wk2,
        stride_sg,
        stride_sn,
        stride_om,
        stride_ok,
        GROUP_SIZE: tl.constexpr,
        TILE_K: tl.constexpr,
    ) -> None:
        """CUDA-Graph-safe single-kernel W4A16 tied embedding lookup + dequantization."""
        t_idx = tl.program_id(0)
        tile_idx = tl.program_id(1)
        HALF_K: tl.constexpr = TILE_K // 2
        tok_id = tl.load(ids_ptr + t_idx)
        offs_hk = tl.arange(0, HALF_K)

        p = tl.load(
            w_packed_ptr + tok_id * stride_wn + (tile_idx * HALF_K + offs_hk) * stride_wk2
        ).to(tl.int32)
        col_lo = tile_idx * TILE_K + offs_hk
        col_hi = col_lo + HALF_K
        g_lo = col_lo // GROUP_SIZE
        g_hi = col_hi // GROUP_SIZE

        out_ty = out_ptr.dtype.element_ty
        sc_lo = tl.load(scales_t_ptr + g_lo * stride_sg + tok_id * stride_sn).to(out_ty)
        mn_lo = tl.load(mins_t_ptr + g_lo * stride_sg + tok_id * stride_sn).to(out_ty)
        sc_hi = tl.load(scales_t_ptr + g_hi * stride_sg + tok_id * stride_sn).to(out_ty)
        mn_hi = tl.load(mins_t_ptr + g_hi * stride_sg + tok_id * stride_sn).to(out_ty)

        w_lo = (p & 0x0F).to(out_ty) * sc_lo + mn_lo
        w_hi = ((p >> 4) & 0x0F).to(out_ty) * sc_hi + mn_hi
        tl.store(out_ptr + t_idx * stride_om + col_lo * stride_ok, w_lo)
        tl.store(out_ptr + t_idx * stride_om + col_hi * stride_ok, w_hi)

    @triton.jit
    def _w4a16_bk128_fused_gate_up_silu_kernel(
        a_ptr,
        w_packed_ptr,
        scales_t_ptr,
        mins_t_ptr,
        out_ptr,
        M,
        I,
        K,
        stride_am,
        stride_ak,
        stride_wn,
        stride_wk2,
        stride_sg,
        stride_sn,
        stride_om,
        stride_oi,
        GROUP_SIZE: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ) -> None:
        """Fused W4A16 BK=128 Gate+Up projection + SiLU(gate)*up in a single pass."""
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_hk = tl.arange(0, 64)
        m_mask = offs_m < M
        n_mask = offs_n < I
        offs_u = I + offs_n

        acc_g = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        acc_u = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for kb in range(0, K // 128):
            k_base = kb * 128
            k2_base = kb * 64
            a_lo = tl.load(
                a_ptr + offs_m[:, None] * stride_am + (k_base + offs_hk[None, :]) * stride_ak,
                mask=m_mask[:, None],
                other=0.0,
            )
            a_hi = tl.load(
                a_ptr + offs_m[:, None] * stride_am + (k_base + 64 + offs_hk[None, :]) * stride_ak,
                mask=m_mask[:, None],
                other=0.0,
            )
            pg = tl.load(
                w_packed_ptr
                + offs_n[:, None] * stride_wn
                + (k2_base + offs_hk[None, :]) * stride_wk2,
                mask=n_mask[:, None],
                other=0,
                eviction_policy="evict_first",
            ).to(tl.int32)
            if GROUP_SIZE == 64:
                g0 = kb * 2
                sc_lo = tl.load(
                    scales_t_ptr + g0 * stride_sg + offs_n * stride_sn, mask=n_mask, other=1.0
                ).to(a_lo.dtype)[:, None]
                mn_lo = tl.load(
                    mins_t_ptr + g0 * stride_sg + offs_n * stride_sn, mask=n_mask, other=0.0
                ).to(a_lo.dtype)[:, None]
                sc_hi = tl.load(
                    scales_t_ptr + (g0 + 1) * stride_sg + offs_n * stride_sn,
                    mask=n_mask,
                    other=1.0,
                ).to(a_hi.dtype)[:, None]
                mn_hi = tl.load(
                    mins_t_ptr + (g0 + 1) * stride_sg + offs_n * stride_sn, mask=n_mask, other=0.0
                ).to(a_hi.dtype)[:, None]
            else:
                g0 = kb * 4
                is_first = offs_hk[None, :] < 32
                sc0 = tl.load(
                    scales_t_ptr + (g0 + 0) * stride_sg + offs_n * stride_sn, mask=n_mask, other=1.0
                ).to(a_lo.dtype)[:, None]
                sc1 = tl.load(
                    scales_t_ptr + (g0 + 1) * stride_sg + offs_n * stride_sn, mask=n_mask, other=1.0
                ).to(a_lo.dtype)[:, None]
                sc2 = tl.load(
                    scales_t_ptr + (g0 + 2) * stride_sg + offs_n * stride_sn, mask=n_mask, other=1.0
                ).to(a_hi.dtype)[:, None]
                sc3 = tl.load(
                    scales_t_ptr + (g0 + 3) * stride_sg + offs_n * stride_sn, mask=n_mask, other=1.0
                ).to(a_hi.dtype)[:, None]
                mn0 = tl.load(
                    mins_t_ptr + (g0 + 0) * stride_sg + offs_n * stride_sn, mask=n_mask, other=0.0
                ).to(a_lo.dtype)[:, None]
                mn1 = tl.load(
                    mins_t_ptr + (g0 + 1) * stride_sg + offs_n * stride_sn, mask=n_mask, other=0.0
                ).to(a_lo.dtype)[:, None]
                mn2 = tl.load(
                    mins_t_ptr + (g0 + 2) * stride_sg + offs_n * stride_sn, mask=n_mask, other=0.0
                ).to(a_hi.dtype)[:, None]
                mn3 = tl.load(
                    mins_t_ptr + (g0 + 3) * stride_sg + offs_n * stride_sn, mask=n_mask, other=0.0
                ).to(a_hi.dtype)[:, None]
                sc_lo = tl.where(is_first, sc0, sc1)
                mn_lo = tl.where(is_first, mn0, mn1)
                sc_hi = tl.where(is_first, sc2, sc3)
                mn_hi = tl.where(is_first, mn2, mn3)

            wg_lo = (pg & 0x0F).to(a_lo.dtype) * sc_lo + mn_lo
            wg_hi = ((pg >> 4) & 0x0F).to(a_hi.dtype) * sc_hi + mn_hi
            acc_g += tl.dot(a_lo, tl.trans(wg_lo)) + tl.dot(a_hi, tl.trans(wg_hi))

            pu = tl.load(
                w_packed_ptr
                + offs_u[:, None] * stride_wn
                + (k2_base + offs_hk[None, :]) * stride_wk2,
                mask=n_mask[:, None],
                other=0,
                eviction_policy="evict_first",
            ).to(tl.int32)
            if GROUP_SIZE == 64:
                g0 = kb * 2
                sc_lo = tl.load(
                    scales_t_ptr + g0 * stride_sg + offs_u * stride_sn, mask=n_mask, other=1.0
                ).to(a_lo.dtype)[:, None]
                mn_lo = tl.load(
                    mins_t_ptr + g0 * stride_sg + offs_u * stride_sn, mask=n_mask, other=0.0
                ).to(a_lo.dtype)[:, None]
                sc_hi = tl.load(
                    scales_t_ptr + (g0 + 1) * stride_sg + offs_u * stride_sn,
                    mask=n_mask,
                    other=1.0,
                ).to(a_hi.dtype)[:, None]
                mn_hi = tl.load(
                    mins_t_ptr + (g0 + 1) * stride_sg + offs_u * stride_sn, mask=n_mask, other=0.0
                ).to(a_hi.dtype)[:, None]
            else:
                g0 = kb * 4
                is_first = offs_hk[None, :] < 32
                sc0 = tl.load(
                    scales_t_ptr + (g0 + 0) * stride_sg + offs_u * stride_sn, mask=n_mask, other=1.0
                ).to(a_lo.dtype)[:, None]
                sc1 = tl.load(
                    scales_t_ptr + (g0 + 1) * stride_sg + offs_u * stride_sn, mask=n_mask, other=1.0
                ).to(a_lo.dtype)[:, None]
                sc2 = tl.load(
                    scales_t_ptr + (g0 + 2) * stride_sg + offs_u * stride_sn, mask=n_mask, other=1.0
                ).to(a_hi.dtype)[:, None]
                sc3 = tl.load(
                    scales_t_ptr + (g0 + 3) * stride_sg + offs_u * stride_sn, mask=n_mask, other=1.0
                ).to(a_hi.dtype)[:, None]
                mn0 = tl.load(
                    mins_t_ptr + (g0 + 0) * stride_sg + offs_u * stride_sn, mask=n_mask, other=0.0
                ).to(a_lo.dtype)[:, None]
                mn1 = tl.load(
                    mins_t_ptr + (g0 + 1) * stride_sg + offs_u * stride_sn, mask=n_mask, other=0.0
                ).to(a_lo.dtype)[:, None]
                mn2 = tl.load(
                    mins_t_ptr + (g0 + 2) * stride_sg + offs_u * stride_sn, mask=n_mask, other=0.0
                ).to(a_hi.dtype)[:, None]
                mn3 = tl.load(
                    mins_t_ptr + (g0 + 3) * stride_sg + offs_u * stride_sn, mask=n_mask, other=0.0
                ).to(a_hi.dtype)[:, None]
                sc_lo = tl.where(is_first, sc0, sc1)
                mn_lo = tl.where(is_first, mn0, mn1)
                sc_hi = tl.where(is_first, sc2, sc3)
                mn_hi = tl.where(is_first, mn2, mn3)

            wu_lo = (pu & 0x0F).to(a_lo.dtype) * sc_lo + mn_lo
            wu_hi = ((pu >> 4) & 0x0F).to(a_hi.dtype) * sc_hi + mn_hi
            acc_u += tl.dot(a_lo, tl.trans(wu_lo)) + tl.dot(a_hi, tl.trans(wu_hi))

        act = (acc_g * tl.sigmoid(acc_g)) * acc_u
        tl.store(
            out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_oi,
            act.to(out_ptr.dtype.element_ty),
            mask=m_mask[:, None] & n_mask[None, :],
        )


def quantize_weight_int4_asym_coalesced(
    weight: torch.Tensor,
    group_size: int = 32,
    tile_k: int = 128,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Pack [N, K] into split-half coalesced uint8 nibbles + transposed [G, N] (scales, mins)."""
    n_out, k_in = weight.shape
    eff_tile_k = tile_k
    while eff_tile_k > 2 * group_size and k_in % eff_tile_k != 0:
        eff_tile_k //= 2
    if k_in % eff_tile_k != 0 or eff_tile_k % (2 * group_size) != 0:
        raise ValueError(
            f"Weight K={k_in} must be divisible by 2*group_size={2 * group_size}"
        )

    num_groups = k_in // group_size
    packed = torch.empty((n_out, k_in // 2), device=weight.device, dtype=torch.uint8)
    scales_n = torch.empty((n_out, num_groups), device=weight.device, dtype=weight.dtype)
    mins_n = torch.empty((n_out, num_groups), device=weight.device, dtype=weight.dtype)

    # Chunk large matrices (e.g. 152K-vocab tied embed/lm_head) to avoid temporary fp32 VRAM spikes.
    chunk_rows = 16384
    for r0 in range(0, n_out, chunk_rows):
        r1 = min(r0 + chunk_rows, n_out)
        w_g = weight[r0:r1].detach().to(torch.float32).view(r1 - r0, num_groups, group_size)
        w_min = w_g.amin(dim=-1, keepdim=True)
        w_max = w_g.amax(dim=-1, keepdim=True)
        sc = ((w_max - w_min) / 15.0).clamp_min(1e-8)
        q = torch.clamp(torch.round((w_g - w_min) / sc), 0, 15).to(torch.int32)
        q = q.view(r1 - r0, k_in // eff_tile_k, 2, eff_tile_k // 2)
        packed[r0:r1] = (q[:, :, 0, :] | (q[:, :, 1, :] << 4)).to(torch.uint8).reshape(r1 - r0, k_in // 2)
        scales_n[r0:r1] = sc.squeeze(-1).to(dtype=weight.dtype)
        mins_n[r0:r1] = w_min.squeeze(-1).to(dtype=weight.dtype)

    # Store transposed [G, N] contiguous so every Triton CTA reads 1D cache-line scales/mins.
    return packed.contiguous(), scales_n.t().contiguous(), mins_n.t().contiguous(), eff_tile_k


def dequantize_weight_int4_asym_coalesced(
    packed: torch.Tensor,
    scales_t: torch.Tensor,
    mins_t: torch.Tensor,
    group_size: int = 32,
    tile_k: int = 128,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Reference CPU/GPU dequantizer for split-half coalesced W4A16 weights with [G, N] scales."""
    n_out, k_half = packed.shape
    k_in = k_half * 2
    dtype = out_dtype if out_dtype is not None else scales_t.dtype
    p = packed.to(torch.int32).view(n_out, k_in // tile_k, tile_k // 2)
    q = torch.stack([p & 0x0F, (p >> 4) & 0x0F], dim=2).reshape(n_out, k_in // group_size, group_size)
    sc = scales_t.t().to(dtype).unsqueeze(-1)
    mn = mins_t.t().to(dtype).unsqueeze(-1)
    return (q.to(dtype) * sc + mn).view(n_out, k_in)


def triton_w4a16_embedding(
    input_ids: torch.Tensor,
    w_packed: torch.Tensor,
    scales_t: torch.Tensor,
    mins_t: torch.Tensor,
    group_size: int = 32,
    tile_k: int = 128,
) -> torch.Tensor:
    """Dequantizing embedding lookup for tied W4A16 [V, K//2] weights."""
    k_in = w_packed.shape[1] * 2
    out_shape = (*input_ids.shape, k_in)
    flat_ids = input_ids.contiguous().view(-1)
    num_tokens = flat_ids.shape[0]
    dtype = scales_t.dtype
    if num_tokens == 0:
        return torch.empty(out_shape, device=w_packed.device, dtype=dtype)

    can_use_triton = (
        TRITON_AVAILABLE
        and flat_ids.is_cuda
        and w_packed.is_cuda
        and k_in % tile_k == 0
        and tile_k >= 32
        and (tile_k & (tile_k - 1) == 0)
    )
    if not can_use_triton:
        p = w_packed[flat_ids].to(torch.int32).view(num_tokens, k_in // tile_k, tile_k // 2)
        q = torch.stack([p & 0x0F, (p >> 4) & 0x0F], dim=2).reshape(
            num_tokens, k_in // group_size, group_size
        )
        sc = scales_t[:, flat_ids].t().to(dtype).unsqueeze(-1)
        mn = mins_t[:, flat_ids].t().to(dtype).unsqueeze(-1)
        return (q.to(dtype) * sc + mn).view(*out_shape)

    out = torch.empty((num_tokens, k_in), device=w_packed.device, dtype=dtype)
    _w4a16_embedding_kernel[(num_tokens, k_in // tile_k)](
        flat_ids,
        w_packed,
        scales_t,
        mins_t,
        out,
        w_packed.stride(0),
        w_packed.stride(1),
        scales_t.stride(0),
        scales_t.stride(1),
        out.stride(0),
        out.stride(1),
        GROUP_SIZE=group_size,
        TILE_K=tile_k,
        num_warps=2,
    )
    return out.view(*out_shape)


def triton_w4a16_linear(
    x: torch.Tensor,
    w_packed: torch.Tensor,
    scales_t: torch.Tensor,
    mins_t: torch.Tensor,
    group_size: int = 32,
    tile_k: int = 128,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute x @ dequant(w_packed, scales_t, mins_t).T + bias via coalesced W4A16 Triton."""
    n_out, k_half = w_packed.shape
    k_in = k_half * 2
    out_shape = (*x.shape[:-1], n_out)
    x_2d = x.contiguous().view(-1, k_in)
    m_rows = x_2d.shape[0]
    if m_rows == 0:
        return torch.empty(out_shape, device=x.device, dtype=x.dtype)

    can_bk128 = (
        TRITON_AVAILABLE
        and x.is_cuda
        and w_packed.is_cuda
        and x.dtype in (torch.float16, torch.bfloat16)
        and tile_k == 128
        and group_size in (32, 64)
        and k_in % 128 == 0
    )
    can_bk2g = (
        TRITON_AVAILABLE
        and x.is_cuda
        and w_packed.is_cuda
        and x.dtype in (torch.float16, torch.bfloat16)
        and tile_k == 2 * group_size
        and group_size >= 16
        and (group_size & (group_size - 1) == 0)
        and k_in % tile_k == 0
    )
    if not (can_bk128 or can_bk2g):
        w_deq = dequantize_weight_int4_asym_coalesced(
            w_packed, scales_t, mins_t, group_size=group_size, tile_k=tile_k, out_dtype=x.dtype
        )
        return F.linear(x_2d, w_deq, bias).view(*out_shape)

    out = torch.empty((m_rows, n_out), device=x.device, dtype=x.dtype)
    bias_ptr = bias if bias is not None else out

    # Use deterministic Split-K=4 on small-N, large-K decode projections (e.g. down_proj)
    # to saturate all SMs on consumer GPUs (cuts 24-layer W4 MLP by ~25%).
    if can_bk128 and m_rows <= 32 and n_out <= 1280 and k_in >= 2048:
        split_k = 4
        block_m = 16
        block_n = 32
        mid = torch.empty((m_rows, split_k, n_out), device=x.device, dtype=torch.float32)
        _w4a16_bk128_splitk_s1_kernel[(triton.cdiv(m_rows, block_m), triton.cdiv(n_out, block_n), split_k)](
            x_2d,
            w_packed,
            scales_t,
            mins_t,
            mid,
            m_rows,
            n_out,
            k_in,
            x_2d.stride(0),
            x_2d.stride(1),
            w_packed.stride(0),
            w_packed.stride(1),
            scales_t.stride(0),
            scales_t.stride(1),
            mid.stride(0),
            mid.stride(1),
            mid.stride(2),
            GROUP_SIZE=group_size,
            SPLIT_K=split_k,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            num_warps=4,
            num_stages=3,
        )
        _w4a16_splitk_s2_kernel[(m_rows, triton.cdiv(n_out, 128))](
            mid,
            bias_ptr,
            out,
            m_rows,
            n_out,
            mid.stride(0),
            mid.stride(1),
            mid.stride(2),
            out.stride(0),
            out.stride(1),
            HAS_BIAS=(bias is not None),
            SPLIT_K=split_k,
            BLOCK_N=128,
            num_warps=4,
        )
        return out.view(*out_shape)

    if m_rows <= 16:
        block_m = 16
        block_n = 32 if n_out <= 1280 else 64
    else:
        block_m = 32
        block_n = 64 if n_out >= 64 else 32

    grid = (triton.cdiv(m_rows, block_m), triton.cdiv(n_out, block_n))
    if can_bk128:
        _w4a16_bk128_linear_kernel[grid](
            x_2d,
            w_packed,
            scales_t,
            mins_t,
            bias_ptr,
            out,
            m_rows,
            n_out,
            k_in,
            x_2d.stride(0),
            x_2d.stride(1),
            w_packed.stride(0),
            w_packed.stride(1),
            scales_t.stride(0),
            scales_t.stride(1),
            out.stride(0),
            out.stride(1),
            HAS_BIAS=(bias is not None),
            GROUP_SIZE=group_size,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            num_warps=4,
            num_stages=3,
        )
    else:
        _w4a16_bk2g_linear_kernel[grid](
            x_2d,
            w_packed,
            scales_t,
            mins_t,
            bias_ptr,
            out,
            m_rows,
            n_out,
            k_in,
            x_2d.stride(0),
            x_2d.stride(1),
            w_packed.stride(0),
            w_packed.stride(1),
            scales_t.stride(0),
            scales_t.stride(1),
            out.stride(0),
            out.stride(1),
            HAS_BIAS=(bias is not None),
            GROUP_SIZE=group_size,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            num_warps=4,
            num_stages=3,
        )
    return out.view(*out_shape)


def triton_w4a16_lm_head_argmax(
    x: torch.Tensor,
    w_packed: torch.Tensor,
    scales_t: torch.Tensor,
    mins_t: torch.Tensor,
    group_size: int = 32,
    tile_k: int = 128,
) -> torch.Tensor:
    """Compute greedy argmax(x @ dequant(W4_lm).T) without materializing [M, V] logits."""
    x_2d = x.contiguous().view(-1, x.shape[-1])
    m_rows, k_in = x_2d.shape
    vocab_size = w_packed.shape[0]
    if m_rows == 0:
        return torch.empty((0,), device=x.device, dtype=torch.long)

    can_use_triton = (
        TRITON_AVAILABLE
        and x.is_cuda
        and w_packed.is_cuda
        and x.dtype in (torch.float16, torch.bfloat16)
        and tile_k == 128
        and group_size in (32, 64)
        and k_in % 128 == 0
        and vocab_size >= 64
    )
    if not can_use_triton:
        logits = triton_w4a16_linear(
            x_2d, w_packed, scales_t, mins_t, group_size=group_size, tile_k=tile_k
        )
        return torch.argmax(logits, dim=-1)

    block_m = 16 if m_rows <= 16 else 32
    block_n = 64
    num_n_blocks = triton.cdiv(vocab_size, block_n)
    blk_val = torch.empty((m_rows, num_n_blocks), device=x.device, dtype=torch.float32)
    blk_idx = torch.empty((m_rows, num_n_blocks), device=x.device, dtype=torch.int64)
    out_tok = torch.empty((m_rows,), device=x.device, dtype=torch.int64)

    _w4a16_lm_head_argmax_s1_kernel[(triton.cdiv(m_rows, block_m), num_n_blocks)](
        x_2d,
        w_packed,
        scales_t,
        mins_t,
        blk_val,
        blk_idx,
        m_rows,
        vocab_size,
        k_in,
        x_2d.stride(0),
        x_2d.stride(1),
        w_packed.stride(0),
        w_packed.stride(1),
        scales_t.stride(0),
        scales_t.stride(1),
        blk_val.stride(0),
        blk_val.stride(1),
        GROUP_SIZE=group_size,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        num_warps=4,
        num_stages=3,
    )
    _lm_head_argmax_s2_kernel[(m_rows,)](
        blk_val,
        blk_idx,
        out_tok,
        num_n_blocks,
        blk_val.stride(0),
        blk_val.stride(1),
        BLOCK_B=256,
        num_warps=4,
    )
    return out_tok


def triton_w4a16_fused_gate_up_silu(
    x: torch.Tensor,
    w_packed: torch.Tensor,
    scales_t: torch.Tensor,
    mins_t: torch.Tensor,
    group_size: int = 32,
    tile_k: int = 128,
) -> torch.Tensor:
    """Compute silu(x @ W_gate_4bit.T) * (x @ W_up_4bit.T) via fused W4A16 Triton kernel."""
    inter = w_packed.shape[0] // 2
    k_in = w_packed.shape[1] * 2
    out_shape = (*x.shape[:-1], inter)
    x_2d = x.contiguous().view(-1, k_in)
    m_rows = x_2d.shape[0]
    if m_rows == 0:
        return torch.empty(out_shape, device=x.device, dtype=x.dtype)

    can_fused = (
        TRITON_AVAILABLE
        and x.is_cuda
        and w_packed.is_cuda
        and x.dtype in (torch.float16, torch.bfloat16)
        and tile_k == 128
        and group_size in (32, 64)
        and k_in % 128 == 0
        and 0 < m_rows <= 32
        and inter >= 64
    )
    if can_fused:
        out = torch.empty((m_rows, inter), device=x.device, dtype=x.dtype)
        block_m = 16
        block_n = 32
        _w4a16_bk128_fused_gate_up_silu_kernel[
            (triton.cdiv(m_rows, block_m), triton.cdiv(inter, block_n))
        ](
            x_2d,
            w_packed,
            scales_t,
            mins_t,
            out,
            m_rows,
            inter,
            k_in,
            x_2d.stride(0),
            x_2d.stride(1),
            w_packed.stride(0),
            w_packed.stride(1),
            scales_t.stride(0),
            scales_t.stride(1),
            out.stride(0),
            out.stride(1),
            GROUP_SIZE=group_size,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            num_warps=4,
            num_stages=2,
        )
        return out.view(*out_shape)

    gu = triton_w4a16_linear(
        x, w_packed, scales_t, mins_t, group_size=group_size, tile_k=tile_k
    )
    if TRITON_AVAILABLE and gu.is_cuda:
        return triton_silu_and_mul(gu)
    gate, up = gu.chunk(2, dim=-1)
    return F.silu(gate) * up


def triton_w4a16_linear_add_rmsnorm(
    x: torch.Tensor,
    w_packed: torch.Tensor,
    scales_t: torch.Tensor,
    mins_t: torch.Tensor,
    residual: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float = 1e-6,
    group_size: int = 32,
    tile_k: int = 128,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused W4A16 Split-K=4 GEMM + in-place residual add + RMSNorm (zero [M, N] HBM round-trip)."""
    n_out, k_half = w_packed.shape
    k_in = k_half * 2
    x_2d = x.contiguous().view(-1, k_in)
    m_rows = x_2d.shape[0]
    can_splitk_fused = (
        TRITON_AVAILABLE
        and x.is_cuda
        and w_packed.is_cuda
        and residual.is_cuda
        and residual.is_contiguous()
        and x.dtype in (torch.float16, torch.bfloat16)
        and tile_k == 128
        and group_size in (32, 64)
        and k_in % 128 == 0
        and 0 < m_rows <= 32
        and 0 < n_out <= 1280
        and k_in >= 2048
    )
    if not can_splitk_fused:
        proj = triton_w4a16_linear(
            x, w_packed, scales_t, mins_t, group_size=group_size, tile_k=tile_k
        )
        return triton_fused_add_rms_norm_inplace(proj, residual, norm_weight, eps)

    split_k = 4
    block_m = 16
    block_n = 32
    res_2d = residual.view(m_rows, n_out)
    mid = torch.empty((m_rows, split_k, n_out), device=x.device, dtype=torch.float32)
    norm_out = torch.empty((m_rows, n_out), device=x.device, dtype=residual.dtype)
    _w4a16_bk128_splitk_s1_kernel[(triton.cdiv(m_rows, block_m), triton.cdiv(n_out, block_n), split_k)](
        x_2d,
        w_packed,
        scales_t,
        mins_t,
        mid,
        m_rows,
        n_out,
        k_in,
        x_2d.stride(0),
        x_2d.stride(1),
        w_packed.stride(0),
        w_packed.stride(1),
        scales_t.stride(0),
        scales_t.stride(1),
        mid.stride(0),
        mid.stride(1),
        mid.stride(2),
        GROUP_SIZE=group_size,
        SPLIT_K=split_k,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        num_warps=4,
        num_stages=3,
    )
    norm_bn = triton.next_power_of_2(n_out)
    norm_warps = 4 if norm_bn <= 1024 else 8
    _splitk_s2_add_rmsnorm_kernel[(m_rows,)](
        mid,
        norm_weight,
        res_2d,
        norm_weight,
        norm_out,
        n_out,
        eps,
        mid.stride(0),
        mid.stride(1),
        mid.stride(2),
        res_2d.stride(0),
        res_2d.stride(1),
        norm_out.stride(0),
        norm_out.stride(1),
        USE_SCALE=False,
        SPLIT_K=split_k,
        BLOCK_N=norm_bn,
        num_warps=norm_warps,
    )
    return norm_out.view_as(residual), residual
