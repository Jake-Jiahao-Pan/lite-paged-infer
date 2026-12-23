from __future__ import annotations

import torch
import torch.nn.functional as F

from lite_paged_infer.kernels.triton_rmsnorm import (
    TRITON_AVAILABLE,
    triton_fused_add_rms_norm_inplace,
)

if TRITON_AVAILABLE:
    import triton
    import triton.language as tl

    @triton.jit
    def _w8a16_linear_kernel(
        a_ptr,
        b_q_ptr,
        b_s_ptr,
        bias_ptr,
        c_ptr,
        M,
        N,
        K,
        stride_am,
        stride_ak,
        stride_bn,
        stride_bk,
        stride_cm,
        stride_cn,
        HAS_BIAS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ) -> None:
        """Fused per-channel INT8 weight dequantization + Tensor Core tl.dot GEMM."""
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

        for k0 in range(0, K, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            a_mask = (offs_m[:, None] < M) & (offs_k[None, :] < K)
            b_mask = (offs_n[:, None] < N) & (offs_k[None, :] < K)
            a = tl.load(
                a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak,
                mask=a_mask,
                other=0.0,
            )
            b_q = tl.load(
                b_q_ptr + offs_n[:, None] * stride_bn + offs_k[None, :] * stride_bk,
                mask=b_mask,
                other=0,
                eviction_policy="evict_first",
            )
            acc += tl.dot(a, tl.trans(b_q.to(a.dtype)))

        scales = tl.load(b_s_ptr + offs_n, mask=offs_n < N, other=1.0).to(tl.float32)
        out = acc * scales[None, :]
        if HAS_BIAS:
            bias = tl.load(bias_ptr + offs_n, mask=offs_n < N, other=0.0).to(tl.float32)
            out = out + bias[None, :]

        c_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
        tl.store(
            c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn,
            out.to(c_ptr.dtype.element_ty),
            mask=c_mask,
        )

    @triton.jit
    def _w8a16_fused_gate_up_silu_kernel(
        a_ptr,
        w_q_ptr,
        w_s_ptr,
        out_ptr,
        M,
        I,
        K,
        stride_am,
        stride_ak,
        stride_wn,
        stride_wk,
        stride_om,
        stride_oi,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ) -> None:
        """Fused W8A16 Gate+Up projection + SiLU(gate)*up epilogue in a single kernel pass."""
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = offs_n < I

        acc_g = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        acc_u = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

        for k0 in range(0, K, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            a_mask = (offs_m[:, None] < M) & (offs_k[None, :] < K)
            b_mask = n_mask[:, None] & (offs_k[None, :] < K)
            a = tl.load(
                a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak,
                mask=a_mask,
                other=0.0,
            )
            wg = tl.load(
                w_q_ptr + offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk,
                mask=b_mask,
                other=0,
                eviction_policy="evict_first",
            )
            wu = tl.load(
                w_q_ptr + (I + offs_n[:, None]) * stride_wn + offs_k[None, :] * stride_wk,
                mask=b_mask,
                other=0,
                eviction_policy="evict_first",
            )
            acc_g += tl.dot(a, tl.trans(wg.to(a.dtype)))
            acc_u += tl.dot(a, tl.trans(wu.to(a.dtype)))

        sg = tl.load(w_s_ptr + offs_n, mask=n_mask, other=1.0).to(tl.float32)
        su = tl.load(w_s_ptr + I + offs_n, mask=n_mask, other=1.0).to(tl.float32)
        gate = acc_g * sg[None, :]
        up = acc_u * su[None, :]
        act = (gate * tl.sigmoid(gate)) * up

        c_mask = (offs_m[:, None] < M) & n_mask[None, :]
        tl.store(
            out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_oi,
            act.to(out_ptr.dtype.element_ty),
            mask=c_mask,
        )

    @triton.jit
    def _lm_head_argmax_s1_kernel(
        a_ptr,
        w_ptr,
        w_s_ptr,
        blk_val_ptr,
        blk_idx_ptr,
        M,
        V,
        K,
        stride_am,
        stride_ak,
        stride_wn,
        stride_wk,
        stride_bm,
        stride_bn,
        USE_INT8_W: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ) -> None:
        """Fused FP16 or W8A16 LM-Head projection + per-tile argmax (avoids [M, V] HBM write)."""
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = offs_n < V
        m_mask = offs_m < M

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k0 in range(0, K, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            a_mask = m_mask[:, None] & (offs_k[None, :] < K)
            b_mask = n_mask[:, None] & (offs_k[None, :] < K)
            a = tl.load(
                a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak,
                mask=a_mask,
                other=0.0,
            )
            w_tile = tl.load(
                w_ptr + offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk,
                mask=b_mask,
                other=0,
                eviction_policy="evict_first",
            )
            if USE_INT8_W:
                acc += tl.dot(a, tl.trans(w_tile.to(a.dtype)))
            else:
                acc += tl.dot(a, tl.trans(w_tile))

        if USE_INT8_W:
            sc = tl.load(w_s_ptr + offs_n, mask=n_mask, other=1.0).to(tl.float32)
            logits = tl.where(n_mask[None, :], acc * sc[None, :], -float("inf"))
        else:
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
    def _lm_head_argmax_s2_kernel(
        blk_val_ptr,
        blk_idx_ptr,
        out_tok_ptr,
        num_blocks,
        stride_bm,
        stride_bn,
        BLOCK_B: tl.constexpr,
    ) -> None:
        """Stage 2 exact reduction across vocab-tile argmax candidates."""
        m_idx = tl.program_id(0)
        best_v = -float("inf")
        best_i = tl.zeros((), dtype=tl.int64)
        for b0 in range(0, num_blocks, BLOCK_B):
            offs_b = b0 + tl.arange(0, BLOCK_B)
            mask = offs_b < num_blocks
            vals = tl.load(
                blk_val_ptr + m_idx * stride_bm + offs_b * stride_bn,
                mask=mask,
                other=-float("inf"),
            )
            cur_v, loc = tl.max(vals, axis=0, return_indices=True)
            cur_i = tl.load(blk_idx_ptr + m_idx * stride_bm + (b0 + loc) * stride_bn)
            is_better = cur_v > best_v
            best_v = tl.where(is_better, cur_v, best_v)
            best_i = tl.where(is_better, cur_i, best_i)
        tl.store(out_tok_ptr + m_idx, best_i)

    @triton.jit
    def _splitk_s2_add_rmsnorm_kernel(
        mid_ptr,
        scale_ptr,
        res_ptr,
        norm_w_ptr,
        out_norm_ptr,
        N,
        eps,
        stride_mm,
        stride_ms,
        stride_mn,
        stride_rm,
        stride_rn,
        stride_om,
        stride_on,
        USE_SCALE: tl.constexpr,
        SPLIT_K: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ) -> None:
        """Fused Split-K Stage-2 reduction + optional scale + in-place residual add + RMSNorm."""
        m_idx = tl.program_id(0)
        offs_n = tl.arange(0, BLOCK_N)
        mask = offs_n < N
        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for s in tl.static_range(SPLIT_K):
            acc += tl.load(
                mid_ptr + m_idx * stride_mm + s * stride_ms + offs_n * stride_mn,
                mask=mask,
                other=0.0,
            )
        if USE_SCALE:
            sc = tl.load(scale_ptr + offs_n, mask=mask, other=1.0).to(tl.float32)
            acc = acc * sc
        res = tl.load(
            res_ptr + m_idx * stride_rm + offs_n * stride_rn, mask=mask, other=0.0
        ).to(tl.float32)
        new_res = res + acc
        tl.store(
            res_ptr + m_idx * stride_rm + offs_n * stride_rn,
            new_res.to(res_ptr.dtype.element_ty),
            mask=mask,
        )
        var = tl.sum(new_res * new_res, axis=0) / N
        rstd = tl.rsqrt(var + eps)
        wn = tl.load(norm_w_ptr + offs_n, mask=mask, other=1.0).to(tl.float32)
        normed = (new_res * rstd) * wn
        tl.store(
            out_norm_ptr + m_idx * stride_om + offs_n * stride_on,
            normed.to(out_norm_ptr.dtype.element_ty),
            mask=mask,
        )

    @triton.jit
    def _w8a16_splitk_s1_kernel(
        a_ptr,
        b_q_ptr,
        mid_ptr,
        M,
        N,
        K,
        stride_am,
        stride_ak,
        stride_bn,
        stride_bk,
        stride_mm,
        stride_ms,
        stride_mn,
        SPLIT_K: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ) -> None:
        """Deterministic Split-K Stage 1 for small-N W8A16 decode projections."""
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        pid_s = tl.program_id(2)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        m_mask = offs_m < M
        n_mask = offs_n < N
        total_k_blks = tl.cdiv(K, BLOCK_K)
        blks_per_split = tl.cdiv(total_k_blks, SPLIT_K)
        kb0 = pid_s * blks_per_split
        kb1 = tl.minimum(kb0 + blks_per_split, total_k_blks)

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for kb in range(kb0, kb1):
            offs_k = kb * BLOCK_K + tl.arange(0, BLOCK_K)
            k_mask = offs_k < K
            a = tl.load(
                a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak,
                mask=m_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
            b_q = tl.load(
                b_q_ptr + offs_n[:, None] * stride_bn + offs_k[None, :] * stride_bk,
                mask=n_mask[:, None] & k_mask[None, :],
                other=0,
                eviction_policy="evict_first",
            )
            acc += tl.dot(a, tl.trans(b_q.to(a.dtype)))

        tl.store(
            mid_ptr + offs_m[:, None] * stride_mm + pid_s * stride_ms + offs_n[None, :] * stride_mn,
            acc,
            mask=m_mask[:, None] & n_mask[None, :],
        )

    @triton.jit
    def _w8a16_splitk_s2_kernel(
        mid_ptr,
        b_s_ptr,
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
        """Deterministic Split-K Stage 2 reduction + per-channel scale + optional bias."""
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
        sc = tl.load(b_s_ptr + offs_n, mask=mask, other=1.0).to(tl.float32)
        acc = acc * sc
        if HAS_BIAS:
            acc += tl.load(bias_ptr + offs_n, mask=mask, other=0.0).to(tl.float32)
        tl.store(
            out_ptr + m_idx * stride_om + offs_n * stride_on,
            acc.to(out_ptr.dtype.element_ty),
            mask=mask,
        )

    @triton.jit
    def _fp16_evict_linear_kernel(
        a_ptr,
        b_ptr,
        bias_ptr,
        c_ptr,
        M,
        N,
        K,
        stride_am,
        stride_ak,
        stride_bn,
        stride_bk,
        stride_cm,
        stride_cn,
        HAS_BIAS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ) -> None:
        """L2-streaming FP16/BF16 decode GEMM with evict_first weights for small-M wide-N."""
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        m_mask = offs_m < M
        n_mask = offs_n < N
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

        for k0 in range(0, K, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            k_mask = offs_k < K
            a = tl.load(
                a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak,
                mask=m_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
            b = tl.load(
                b_ptr + offs_n[:, None] * stride_bn + offs_k[None, :] * stride_bk,
                mask=n_mask[:, None] & k_mask[None, :],
                other=0.0,
                eviction_policy="evict_first",
            )
            acc += tl.dot(a, tl.trans(b))

        if HAS_BIAS:
            bias = tl.load(bias_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)
            acc = acc + bias[None, :]

        tl.store(
            c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn,
            acc.to(c_ptr.dtype.element_ty),
            mask=m_mask[:, None] & n_mask[None, :],
        )

    @triton.jit
    def _fp16_splitk_s1_kernel(
        a_ptr,
        b_ptr,
        mid_ptr,
        M,
        N,
        K,
        stride_am,
        stride_ak,
        stride_bn,
        stride_bk,
        stride_mm,
        stride_ms,
        stride_mn,
        SPLIT_K: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ) -> None:
        """Deterministic Split-K Stage 1 for small-N FP16/BF16 decode projections."""
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        pid_s = tl.program_id(2)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        m_mask = offs_m < M
        n_mask = offs_n < N
        total_k_blks = tl.cdiv(K, BLOCK_K)
        blks_per_split = tl.cdiv(total_k_blks, SPLIT_K)
        kb0 = pid_s * blks_per_split
        kb1 = tl.minimum(kb0 + blks_per_split, total_k_blks)

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for kb in range(kb0, kb1):
            offs_k = kb * BLOCK_K + tl.arange(0, BLOCK_K)
            k_mask = offs_k < K
            a = tl.load(
                a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak,
                mask=m_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
            b = tl.load(
                b_ptr + offs_n[:, None] * stride_bn + offs_k[None, :] * stride_bk,
                mask=n_mask[:, None] & k_mask[None, :],
                other=0.0,
                eviction_policy="evict_first",
            )
            acc += tl.dot(a, tl.trans(b))

        tl.store(
            mid_ptr + offs_m[:, None] * stride_mm + pid_s * stride_ms + offs_n[None, :] * stride_mn,
            acc,
            mask=m_mask[:, None] & n_mask[None, :],
        )


    @triton.jit
    def _fp16_fused_gate_up_silu_kernel(
        a_ptr,
        w_ptr,
        out_ptr,
        M,
        I,
        K,
        stride_am,
        stride_ak,
        stride_wn,
        stride_wk,
        stride_om,
        stride_oi,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ) -> None:
        """Fused FP16/BF16 Gate+Up projection + SiLU(gate)*up in a single kernel pass."""
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        m_mask = offs_m < M
        n_mask = offs_n < I

        acc_g = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        acc_u = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k0 in range(0, K, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            k_mask = offs_k < K
            a = tl.load(
                a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak,
                mask=m_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
            wg = tl.load(
                w_ptr + offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk,
                mask=n_mask[:, None] & k_mask[None, :],
                other=0.0,
                eviction_policy="evict_first",
            )
            wu = tl.load(
                w_ptr + (I + offs_n[:, None]) * stride_wn + offs_k[None, :] * stride_wk,
                mask=n_mask[:, None] & k_mask[None, :],
                other=0.0,
                eviction_policy="evict_first",
            )
            acc_g += tl.dot(a, tl.trans(wg))
            acc_u += tl.dot(a, tl.trans(wu))

        act = (acc_g * tl.sigmoid(acc_g)) * acc_u
        tl.store(
            out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_oi,
            act.to(out_ptr.dtype.element_ty),
            mask=m_mask[:, None] & n_mask[None, :],
        )


def quantize_weight_int8_per_channel(
    weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a 2D [N, K] linear/embedding weight into symmetric per-channel INT8."""
    n_out, k_in = weight.shape
    w_q = torch.empty((n_out, k_in), device=weight.device, dtype=torch.int8)
    scales = torch.empty((n_out,), device=weight.device, dtype=weight.dtype)
    # Chunk large matrices (e.g. 152K-vocab tied embed/lm_head) to avoid temporary FP32 VRAM spikes.
    chunk_rows = 16384
    for r0 in range(0, n_out, chunk_rows):
        r1 = min(r0 + chunk_rows, n_out)
        w_f32 = weight[r0:r1].detach().to(torch.float32)
        sc = (w_f32.abs().amax(dim=-1) / 127.0).clamp_min(1e-8)
        w_q[r0:r1] = torch.clamp(torch.round(w_f32 / sc[:, None]), -127, 127).to(torch.int8)
        scales[r0:r1] = sc.to(dtype=weight.dtype)
    return w_q.contiguous(), scales.contiguous()


def triton_w8a16_linear(
    x: torch.Tensor,
    w_q: torch.Tensor,
    scales: torch.Tensor,
    bias: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute x @ (w_q * scales).T + bias with in-register INT8->FP16 dequantization."""
    n_out, k_in = w_q.shape
    out_shape = (*x.shape[:-1], n_out)
    x_2d = x.contiguous().view(-1, k_in)
    m_rows = x_2d.shape[0]

    can_use_triton = (
        TRITON_AVAILABLE
        and x.is_cuda
        and w_q.is_cuda
        and x.dtype in (torch.float16, torch.bfloat16)
        and n_out > 0
        and k_in > 0
    )
    if not can_use_triton:
        w_deq = w_q.to(dtype=x.dtype) * scales.to(dtype=x.dtype)[:, None]
        res = F.linear(x_2d, w_deq, bias)
        if out is not None:
            out.view(-1, n_out).copy_(res)
            return out
        return res.view(*out_shape)

    c_out = (
        out.view(m_rows, n_out)
        if out is not None
        else torch.empty((m_rows, n_out), device=x.device, dtype=x.dtype)
    )
    if m_rows == 0:
        return c_out.view(*out_shape)

    # Deterministic Split-K=4 saturates all SMs on small-N, large-K decode projections (e.g. down_proj).
    if m_rows <= 32 and n_out <= 1280 and k_in >= 2048:
        split_k = 4
        block_m = 16
        block_n = 32
        block_k = 128
        mid = torch.empty((m_rows, split_k, n_out), device=x.device, dtype=torch.float32)
        _w8a16_splitk_s1_kernel[(triton.cdiv(m_rows, block_m), triton.cdiv(n_out, block_n), split_k)](
            x_2d,
            w_q,
            mid,
            m_rows,
            n_out,
            k_in,
            x_2d.stride(0),
            x_2d.stride(1),
            w_q.stride(0),
            w_q.stride(1),
            mid.stride(0),
            mid.stride(1),
            mid.stride(2),
            SPLIT_K=split_k,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            num_warps=4,
            num_stages=3,
        )
        bias_ptr = bias if bias is not None else c_out
        _w8a16_splitk_s2_kernel[(m_rows, triton.cdiv(n_out, 128))](
            mid,
            scales,
            bias_ptr,
            c_out,
            m_rows,
            n_out,
            mid.stride(0),
            mid.stride(1),
            mid.stride(2),
            c_out.stride(0),
            c_out.stride(1),
            HAS_BIAS=(bias is not None),
            SPLIT_K=split_k,
            BLOCK_N=128,
            num_warps=4,
        )
        return out if out is not None else c_out.view(*out_shape)

    if m_rows <= 16:
        block_m = 16
        block_n = 64 if (n_out >= 16384 and k_in >= 128) else 32
        block_k = 128 if k_in >= 128 else (64 if k_in >= 64 else 16)
    elif m_rows <= 64:
        block_m = 32
        block_n = 64 if n_out >= 64 else 32
        block_k = 64 if k_in >= 64 else 16
    else:
        block_m = 32
        block_n = 128 if n_out >= 128 else 32
        block_k = 64 if k_in >= 64 else 16

    grid = (triton.cdiv(m_rows, block_m), triton.cdiv(n_out, block_n))
    bias_ptr = bias if bias is not None else c_out
    _w8a16_linear_kernel[grid](
        x_2d,
        w_q,
        scales,
        bias_ptr,
        c_out,
        m_rows,
        n_out,
        k_in,
        x_2d.stride(0),
        x_2d.stride(1),
        w_q.stride(0),
        w_q.stride(1),
        c_out.stride(0),
        c_out.stride(1),
        HAS_BIAS=(bias is not None),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        num_warps=4,
        num_stages=3,
    )
    return out if out is not None else c_out.view(*out_shape)


def triton_w8a16_fused_gate_up_silu(
    x: torch.Tensor,
    w_q: torch.Tensor,
    scales: torch.Tensor,
) -> torch.Tensor:
    """Compute silu(x @ W_gate.T) * (x @ W_up.T) in one fused W8A16 Triton kernel."""
    inter = w_q.shape[0] // 2
    k_in = w_q.shape[1]
    out_shape = (*x.shape[:-1], inter)
    x_2d = x.contiguous().view(-1, k_in)
    m_rows = x_2d.shape[0]

    can_use_triton = (
        TRITON_AVAILABLE
        and x.is_cuda
        and w_q.is_cuda
        and x.dtype in (torch.float16, torch.bfloat16)
        and m_rows > 0
        and m_rows <= 32
        and inter >= 64
        and k_in >= 64
    )
    if not can_use_triton:
        gu = triton_w8a16_linear(x, w_q, scales)
        gate, up = gu.chunk(2, dim=-1)
        return F.silu(gate) * up

    out = torch.empty((m_rows, inter), device=x.device, dtype=x.dtype)
    block_m = 16
    block_n = 32
    block_k = 128 if k_in >= 128 else 64
    grid = (triton.cdiv(m_rows, block_m), triton.cdiv(inter, block_n))
    _w8a16_fused_gate_up_silu_kernel[grid](
        x_2d,
        w_q,
        scales,
        out,
        m_rows,
        inter,
        k_in,
        x_2d.stride(0),
        x_2d.stride(1),
        w_q.stride(0),
        w_q.stride(1),
        out.stride(0),
        out.stride(1),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        num_warps=4,
        num_stages=2,
    )
    return out.view(*out_shape)


def triton_fp16_fused_gate_up_silu(
    x: torch.Tensor,
    weight: torch.Tensor,
) -> torch.Tensor:
    """Fused FP16/BF16 Gate+Up + SiLU(gate)*up for small-M decode (M <= 8), else evict_first + SiLU."""
    inter = weight.shape[0] // 2
    k_in = weight.shape[1]
    out_shape = (*x.shape[:-1], inter)
    x_2d = x.contiguous().view(-1, k_in)
    m_rows = x_2d.shape[0]

    can_fused = (
        TRITON_AVAILABLE
        and x.is_cuda
        and weight.is_cuda
        and x.dtype in (torch.float16, torch.bfloat16)
        and weight.dtype == x.dtype
        and 0 < m_rows <= 8
        and inter >= 2048
        and k_in >= 256
    )
    if not can_fused:
        gu = triton_fp16_linear_evict(x, weight)
        if TRITON_AVAILABLE and gu.is_cuda:
            from lite_paged_infer.kernels.triton_fused_ops import triton_silu_and_mul

            return triton_silu_and_mul(gu)
        gate, up = gu.chunk(2, dim=-1)
        return F.silu(gate) * up

    out = torch.empty((m_rows, inter), device=x.device, dtype=x.dtype)
    block_m = 16
    block_n = 32
    block_k = 128 if k_in >= 128 else 64
    _fp16_fused_gate_up_silu_kernel[(1, triton.cdiv(inter, block_n))](
        x_2d,
        weight,
        out,
        m_rows,
        inter,
        k_in,
        x_2d.stride(0),
        x_2d.stride(1),
        weight.stride(0),
        weight.stride(1),
        out.stride(0),
        out.stride(1),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        num_warps=4,
        num_stages=3,
    )
    return out.view(*out_shape)


def triton_lm_head_argmax(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    w8: torch.Tensor | None = None,
    w8_scales: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute greedy argmax(x @ W_lm.T) in registers without materializing [M, V] logits."""
    x_2d = x.contiguous().view(-1, x.shape[-1])
    m_rows, k_in = x_2d.shape
    use_int8 = w8 is not None and w8_scales is not None
    w_ref = w8 if use_int8 else weight
    assert w_ref is not None
    vocab_size = w_ref.shape[0]
    if m_rows == 0:
        return torch.empty((0,), device=x.device, dtype=torch.long)

    can_use_triton = (
        TRITON_AVAILABLE
        and x.is_cuda
        and w_ref.is_cuda
        and x.dtype in (torch.float16, torch.bfloat16)
        and k_in >= 64
        and vocab_size >= 64
    )
    if not can_use_triton:
        if use_int8:
            assert w8 is not None and w8_scales is not None
            logits = triton_w8a16_linear(x_2d, w8, w8_scales)
        else:
            assert weight is not None
            logits = F.linear(x_2d, weight)
        return torch.argmax(logits, dim=-1)

    if use_int8:
        block_m = 16 if m_rows <= 16 else 32
        block_n = 64
        block_k = 128 if k_in >= 128 else 64
    else:
        block_m = 16 if m_rows <= 16 else 32
        block_n = 128 if vocab_size >= 128 else 64
        block_k = 128 if k_in >= 128 else 64

    num_n_blocks = triton.cdiv(vocab_size, block_n)
    blk_val = torch.empty((m_rows, num_n_blocks), device=x.device, dtype=torch.float32)
    blk_idx = torch.empty((m_rows, num_n_blocks), device=x.device, dtype=torch.int64)
    out_tok = torch.empty((m_rows,), device=x.device, dtype=torch.int64)

    s_ptr = w8_scales if use_int8 else w_ref
    assert s_ptr is not None
    _lm_head_argmax_s1_kernel[(triton.cdiv(m_rows, block_m), num_n_blocks)](
        x_2d,
        w_ref,
        s_ptr,
        blk_val,
        blk_idx,
        m_rows,
        vocab_size,
        k_in,
        x_2d.stride(0),
        x_2d.stride(1),
        w_ref.stride(0),
        w_ref.stride(1),
        blk_val.stride(0),
        blk_val.stride(1),
        USE_INT8_W=use_int8,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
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


def triton_w8a16_linear_add_rmsnorm(
    x: torch.Tensor,
    w_q: torch.Tensor,
    scales: torch.Tensor,
    residual: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused W8A16 Split-K GEMM + in-place residual add + RMSNorm (zero [M, N] HBM round-trip)."""
    n_out, k_in = w_q.shape
    x_2d = x.contiguous().view(-1, k_in)
    m_rows = x_2d.shape[0]
    can_splitk_fused = (
        TRITON_AVAILABLE
        and x.is_cuda
        and w_q.is_cuda
        and residual.is_cuda
        and residual.is_contiguous()
        and x.dtype in (torch.float16, torch.bfloat16)
        and 0 < m_rows <= 32
        and 0 < n_out <= 1280
        and k_in >= 512
    )
    if not can_splitk_fused:
        proj = triton_w8a16_linear(x, w_q, scales)
        return triton_fused_add_rms_norm_inplace(proj, residual, norm_weight, eps)

    split_k = 4 if k_in >= 2048 else 2
    block_m = 16
    block_n = 32
    block_k = 128 if k_in >= 128 else 64
    res_2d = residual.view(m_rows, n_out)
    mid = torch.empty((m_rows, split_k, n_out), device=x.device, dtype=torch.float32)
    norm_out = torch.empty((m_rows, n_out), device=x.device, dtype=residual.dtype)
    _w8a16_splitk_s1_kernel[(triton.cdiv(m_rows, block_m), triton.cdiv(n_out, block_n), split_k)](
        x_2d,
        w_q,
        mid,
        m_rows,
        n_out,
        k_in,
        x_2d.stride(0),
        x_2d.stride(1),
        w_q.stride(0),
        w_q.stride(1),
        mid.stride(0),
        mid.stride(1),
        mid.stride(2),
        SPLIT_K=split_k,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        num_warps=4,
        num_stages=3,
    )
    norm_bn = triton.next_power_of_2(n_out)
    norm_warps = 4 if norm_bn <= 1024 else 8
    _splitk_s2_add_rmsnorm_kernel[(m_rows,)](
        mid,
        scales,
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
        USE_SCALE=True,
        SPLIT_K=split_k,
        BLOCK_N=norm_bn,
        num_warps=norm_warps,
    )
    return norm_out.view_as(residual), residual


def triton_fp16_linear_evict(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """L2-streaming FP16/BF16 linear for small-M wide-N decode (e.g. Gate+Up), else F.linear."""
    n_out, k_in = weight.shape
    out_shape = (*x.shape[:-1], n_out)
    x_2d = x.contiguous().view(-1, k_in)
    m_rows = x_2d.shape[0]
    can_use = (
        TRITON_AVAILABLE
        and x.is_cuda
        and weight.is_cuda
        and x.dtype in (torch.float16, torch.bfloat16)
        and weight.dtype == x.dtype
        and 0 < m_rows <= 16
        and n_out >= 4096
        and k_in >= 256
    )
    if not can_use:
        return F.linear(x, weight, bias)

    out = torch.empty((m_rows, n_out), device=x.device, dtype=x.dtype)
    bias_ptr = bias if bias is not None else out
    block_m = 16
    block_n = 64
    block_k = 64
    _fp16_evict_linear_kernel[(1, triton.cdiv(n_out, block_n))](
        x_2d,
        weight,
        bias_ptr,
        out,
        m_rows,
        n_out,
        k_in,
        x_2d.stride(0),
        x_2d.stride(1),
        weight.stride(0),
        weight.stride(1),
        out.stride(0),
        out.stride(1),
        HAS_BIAS=(bias is not None),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        num_warps=4,
        num_stages=3,
    )
    return out.view(*out_shape)


def triton_fp16_linear_add_rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    residual: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused FP16/BF16 Split-K GEMM + in-place residual add + RMSNorm for small-M decode."""
    n_out, k_in = weight.shape
    x_2d = x.contiguous().view(-1, k_in)
    m_rows = x_2d.shape[0]
    use_sk4 = 0 < m_rows <= 32 and 0 < n_out <= 1280 and k_in >= 2048
    use_sk2 = 0 < m_rows <= 8 and 0 < n_out <= 1280 and 512 <= k_in < 2048
    can_use = (
        TRITON_AVAILABLE
        and x.is_cuda
        and weight.is_cuda
        and residual.is_cuda
        and residual.is_contiguous()
        and x.dtype in (torch.float16, torch.bfloat16)
        and weight.dtype == x.dtype
        and (use_sk4 or use_sk2)
    )
    if not can_use:
        proj = F.linear(x, weight)
        return triton_fused_add_rms_norm_inplace(proj, residual, norm_weight, eps)

    split_k = 4 if use_sk4 else 2
    block_m = 16
    block_n = 32
    block_k = 128 if use_sk4 else 64
    res_2d = residual.view(m_rows, n_out)
    mid = torch.empty((m_rows, split_k, n_out), device=x.device, dtype=torch.float32)
    norm_out = torch.empty((m_rows, n_out), device=x.device, dtype=residual.dtype)
    _fp16_splitk_s1_kernel[(triton.cdiv(m_rows, block_m), triton.cdiv(n_out, block_n), split_k)](
        x_2d,
        weight,
        mid,
        m_rows,
        n_out,
        k_in,
        x_2d.stride(0),
        x_2d.stride(1),
        weight.stride(0),
        weight.stride(1),
        mid.stride(0),
        mid.stride(1),
        mid.stride(2),
        SPLIT_K=split_k,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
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
