from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    TRITON_AVAILABLE = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    TRITON_AVAILABLE = False


if TRITON_AVAILABLE:

    @triton.jit
    def _rms_norm_kernel(
        x_ptr,
        w_ptr,
        y_ptr,
        stride_x_row,
        stride_y_row,
        n_cols,
        eps,
        BLOCK_SIZE: tl.constexpr,
    ) -> None:
        row_idx = tl.program_id(0)
        cols = tl.arange(0, BLOCK_SIZE)
        mask = cols < n_cols

        x = tl.load(x_ptr + row_idx * stride_x_row + cols, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)

        mean_sq = tl.sum(x * x, axis=0) / n_cols
        rstd = tl.rsqrt(mean_sq + eps)
        y = x * rstd * w
        tl.store(y_ptr + row_idx * stride_y_row + cols, y, mask=mask)

    @triton.jit
    def _fused_add_rms_norm_kernel(
        x_ptr,
        res_ptr,
        w_ptr,
        norm_out_ptr,
        res_out_ptr,
        stride_row,
        n_cols,
        eps,
        BLOCK_SIZE: tl.constexpr,
    ) -> None:
        """Fuse residual addition + RMSNorm in a single SRAM pass, saving an HBM round-trip."""
        row_idx = tl.program_id(0)
        cols = tl.arange(0, BLOCK_SIZE)
        mask = cols < n_cols

        offset = row_idx * stride_row + cols
        x = tl.load(x_ptr + offset, mask=mask, other=0.0).to(tl.float32)
        res = tl.load(res_ptr + offset, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)

        updated = x + res
        tl.store(res_out_ptr + offset, updated, mask=mask)

        mean_sq = tl.sum(updated * updated, axis=0) / n_cols
        rstd = tl.rsqrt(mean_sq + eps)
        normed = updated * rstd * w
        tl.store(norm_out_ptr + offset, normed, mask=mask)


def triton_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Compute RMSNorm using a single-pass Triton kernel."""
    if not TRITON_AVAILABLE or not x.is_cuda:
        x_f32 = x.float()
        normed = x_f32 * torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + eps)
        return (weight * normed.to(weight.dtype)).to(x.dtype)

    n_cols = x.shape[-1]
    x_2d = x.contiguous().view(-1, n_cols)
    n_rows = x_2d.shape[0]
    block_size = triton.next_power_of_2(n_cols)
    if block_size > 8192:
        x_f32 = x.float()
        normed = x_f32 * torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + eps)
        return (weight * normed.to(weight.dtype)).to(x.dtype)

    out = torch.empty_like(x_2d)
    if n_rows > 0:
        num_warps = 4 if block_size <= 1024 else (8 if block_size <= 4096 else 16)
        _rms_norm_kernel[(n_rows,)](
            x_2d,
            weight,
            out,
            x_2d.stride(0),
            out.stride(0),
            n_cols,
            eps,
            BLOCK_SIZE=block_size,
            num_warps=num_warps,
        )
    return out.view_as(x)


def triton_fused_add_rms_norm(
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute (RMSNorm(hidden_states + residual), hidden_states + residual) in one kernel."""
    if not TRITON_AVAILABLE or not hidden_states.is_cuda:
        updated = residual + hidden_states
        x_f32 = updated.float()
        normed = x_f32 * torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + eps)
        return (weight * normed.to(weight.dtype)).to(updated.dtype), updated

    n_cols = hidden_states.shape[-1]
    x_2d = hidden_states.contiguous().view(-1, n_cols)
    res_2d = residual.contiguous().view(-1, n_cols)
    n_rows = x_2d.shape[0]
    block_size = triton.next_power_of_2(n_cols)
    if block_size > 8192:
        updated = residual + hidden_states
        x_f32 = updated.float()
        normed = x_f32 * torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + eps)
        return (weight * normed.to(weight.dtype)).to(updated.dtype), updated

    norm_out = torch.empty_like(x_2d)
    res_out = torch.empty_like(x_2d)
    if n_rows > 0:
        num_warps = 4 if block_size <= 1024 else (8 if block_size <= 4096 else 16)
        _fused_add_rms_norm_kernel[(n_rows,)](
            x_2d,
            res_2d,
            weight,
            norm_out,
            res_out,
            x_2d.stride(0),
            n_cols,
            eps,
            BLOCK_SIZE=block_size,
            num_warps=num_warps,
        )
    return norm_out.view_as(hidden_states), res_out.view_as(residual)


def triton_fused_add_rms_norm_inplace(
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute RMSNorm(x + residual) while updating `residual` in-place to save allocation."""
    if not TRITON_AVAILABLE or not hidden_states.is_cuda or not residual.is_contiguous():
        return triton_fused_add_rms_norm(hidden_states, residual, weight, eps)

    n_cols = hidden_states.shape[-1]
    x_2d = hidden_states.contiguous().view(-1, n_cols)
    res_2d = residual.view(-1, n_cols)
    n_rows = x_2d.shape[0]
    block_size = triton.next_power_of_2(n_cols)
    if block_size > 8192:
        updated = residual + hidden_states
        residual.copy_(updated)
        x_f32 = residual.float()
        normed = x_f32 * torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + eps)
        return (weight * normed.to(weight.dtype)).to(residual.dtype), residual

    norm_out = torch.empty_like(x_2d)
    if n_rows > 0:
        num_warps = 4 if block_size <= 1024 else (8 if block_size <= 4096 else 16)
        _fused_add_rms_norm_kernel[(n_rows,)](
            x_2d,
            res_2d,
            weight,
            norm_out,
            res_2d,
            x_2d.stride(0),
            n_cols,
            eps,
            BLOCK_SIZE=block_size,
            num_warps=num_warps,
        )
    return norm_out.view_as(hidden_states), residual
