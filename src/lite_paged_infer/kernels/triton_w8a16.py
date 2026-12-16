from __future__ import annotations

import torch
import torch.nn.functional as F

from lite_paged_infer.kernels.triton_rmsnorm import TRITON_AVAILABLE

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


def quantize_weight_int8_per_channel(
    weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a 2D [N, K] linear/embedding weight into symmetric per-channel INT8."""
    w_f32 = weight.detach().to(torch.float32)
    max_abs = w_f32.abs().amax(dim=-1)
    scales = (max_abs / 127.0).clamp_min(1e-8)
    w_q = torch.clamp(torch.round(w_f32 / scales[:, None]), -127, 127).to(torch.int8).contiguous()
    return w_q, scales.to(dtype=weight.dtype).contiguous()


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
