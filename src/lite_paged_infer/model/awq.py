from __future__ import annotations

from typing import TYPE_CHECKING, Sequence

import torch

if TYPE_CHECKING:
    from lite_paged_infer.model.llama import DecoderCausalLM


DEFAULT_AWQ_CALIB_TEXTS: tuple[str, ...] = (
    "Large language models use Transformer decoder layers with grouped query attention, rotary position embeddings, RMSNorm, and SwiGLU feed-forward networks. During autoregressive generation, memory bandwidth dominates decode latency because every layer reads all model weights for each generated token.",
    "Operating systems manage virtual memory using fixed-size pages and page tables to eliminate external fragmentation. PagedAttention adapts this design to key-value caches, enabling continuous batching, dynamic block allocation, and prefix sharing across concurrent requests.",
    "Python and PyTorch combined with Triton kernels allow writing hardware-efficient fused operators including online softmax attention, Split-K flash decoding, and weight-only quantized matrix multiplication on modern NVIDIA GPUs.",
    "大语言模型推理优化的核心在于突破显存容量墙和带宽墙。通过连续批处理、分页 KV Cache、CUDA Graph 静态图重放以及权重量化技术，可以在消费级显卡上实现高吞吐低延迟的并发生成服务。",
    "def fibonacci(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\nThe time complexity is O(n) and space complexity is O(1).",
    "In computer architecture, cache locality, L2 eviction policies, tensor core matrix tiles, and asynchronous host-to-device DMA transfers determine whether inference workloads achieve peak hardware roofline utilization.",
    "The quick brown fox jumps over the lazy dog while distributed consensus protocols like Raft and Paxos replicate state machines reliably across fault-tolerant cluster nodes over asynchronous networks.",
    "Mathematics provides the foundation for linear algebra, orthogonal Walsh-Hadamard transforms, probability distributions, cross-entropy loss minimization, and singular value decomposition in modern machine learning.",
)


def _asym_w4_fake_quant(w: torch.Tensor, group_size: int) -> torch.Tensor:
    n_out, k_in = w.shape
    w_g = w.view(n_out, k_in // group_size, group_size)
    w_min = w_g.amin(dim=-1, keepdim=True)
    w_max = w_g.amax(dim=-1, keepdim=True)
    scales = ((w_max - w_min) / 15.0).clamp_min(1e-8)
    q = torch.clamp(torch.round((w_g - w_min) / scales), 0.0, 15.0)
    return (q * scales + w_min).view(n_out, k_in)


def _search_best_awq_scale(
    weights: list[torch.Tensor],
    x_sample: torch.Tensor,
    act_mean: torch.Tensor,
    group_size: int,
    alphas: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0),
) -> torch.Tensor:
    """AWQ alpha-grid search minimizing ||W X - Q(W * diag(s)) (diag(s)^-1 X)||_2^2."""
    w_cat = torch.cat([w.detach().to(torch.float32) for w in weights], dim=0)
    x_t = x_sample.to(torch.float32).t()  # [K, T]
    org_out = w_cat @ x_t
    best_err = float("inf")
    best_scale = torch.ones_like(act_mean)

    for alpha in alphas:
        s = act_mean.pow(alpha)
        s = s / (s.max() * s.min()).sqrt().clamp_min(1e-5)
        w_q = _asym_w4_fake_quant(w_cat * s[None, :], group_size=group_size) / s[None, :]
        err = (org_out - w_q @ x_t).pow(2).mean().item()
        if err < best_err:
            best_err = err
            best_scale = s
    return best_scale


@torch.inference_mode()
def calibrate_awq_mlp_scales(
    model: DecoderCausalLM,
    calibration_token_ids: Sequence[Sequence[int]],
    group_size: int = 32,
    max_tokens_per_layer: int = 256,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Collect MLP activation salience and search zero-overhead foldable AWQ scales per layer."""
    first_param = next(model.parameters())
    device = first_param.device
    num_layers = len(model.model.layers)

    act_sum: dict[str, torch.Tensor] = {}
    act_cnt: dict[str, int] = {}
    act_samples: dict[str, list[torch.Tensor]] = {}
    hooks = []

    def _make_hook(key: str):
        def _hook(_mod, inp, _out) -> None:
            x_in = inp[0].detach().to(torch.float32).reshape(-1, inp[0].shape[-1])
            cur_mean = x_in.abs().mean(dim=0)
            if key not in act_sum:
                act_sum[key] = cur_mean
                act_cnt[key] = 1
                act_samples[key] = [x_in[:64]]
            else:
                act_sum[key] = act_sum[key] + cur_mean
                act_cnt[key] += 1
                collected = sum(t.shape[0] for t in act_samples[key])
                if collected < max_tokens_per_layer:
                    act_samples[key].append(x_in[: min(64, max_tokens_per_layer - collected)])

        return _hook

    for idx, layer in enumerate(model.model.layers):
        hooks.append(layer.mlp.register_forward_hook(_make_hook(f"l{idx}.mlp_in")))
        hooks.append(layer.mlp.down_proj.register_forward_hook(_make_hook(f"l{idx}.down_in")))

    try:
        for seq in calibration_token_ids:
            if not seq:
                continue
            inp = torch.tensor([list(seq)], device=device, dtype=torch.long)
            _ = model(inp)
    finally:
        for h in hooks:
            h.remove()

    layer_scales: list[tuple[torch.Tensor, torch.Tensor]] = []
    for idx, layer in enumerate(model.model.layers):
        k_mlp = f"l{idx}.mlp_in"
        k_dn = f"l{idx}.down_in"
        s_mlp_mean = (act_sum[k_mlp] / act_cnt[k_mlp]).clamp_min(1e-5)
        s_dn_mean = (act_sum[k_dn] / act_cnt[k_dn]).clamp_min(1e-5)
        x_mlp = torch.cat(act_samples[k_mlp], dim=0)[:max_tokens_per_layer]
        x_dn = torch.cat(act_samples[k_dn], dim=0)[:max_tokens_per_layer]

        w_gate = (
            layer.mlp.gate_proj.weight
            if layer.mlp.gate_proj.weight is not None
            else layer.mlp._gate_up_weight[: layer.mlp.gate_proj.out_features]
        )
        w_up = (
            layer.mlp.up_proj.weight
            if layer.mlp.up_proj.weight is not None
            else layer.mlp._gate_up_weight[layer.mlp.gate_proj.out_features :]
        )
        w_down = layer.mlp.down_proj.weight
        assert w_gate is not None and w_up is not None and w_down is not None

        s_mlp = _search_best_awq_scale([w_gate, w_up], x_mlp, s_mlp_mean, group_size=group_size)
        s_down = _search_best_awq_scale([w_down], x_dn, s_dn_mean, group_size=group_size)
        layer_scales.append((s_mlp, s_down))

    return layer_scales
