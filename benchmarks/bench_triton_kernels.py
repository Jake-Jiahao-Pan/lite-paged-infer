from __future__ import annotations

import argparse
import json
from pathlib import Path
import random

import torch

from lite_paged_infer.engine.paged_engine import PagedLLMEngine
from lite_paged_infer.engine.request import GenerationRequest, SamplingParams
from lite_paged_infer.kv_cache.cache_pool import _paged_decode_attention, _paged_prefill_attention
from lite_paged_infer.model.config import ModelConfig
from lite_paged_infer.model.llama import DecoderCausalLM


def _build_skewed_eval_requests(vocab_size: int, num_requests: int = 16) -> list[GenerationRequest]:
    rng = random.Random(42)
    reqs: list[GenerationRequest] = []
    for idx in range(num_requests):
        is_long = rng.random() < 0.25
        p_len = rng.randint(128, 224) if is_long else rng.randint(24, 56)
        o_len = rng.randint(64, 96) if is_long else rng.randint(12, 24)
        prompt = [rng.randint(10, vocab_size - 1) for _ in range(p_len)]
        reqs.append(
            GenerationRequest(
                request_id=f"triton_eval_{idx}",
                prompt_token_ids=prompt,
                sampling_params=SamplingParams(max_new_tokens=o_len, temperature=0.0, ignore_eos=True),
            )
        )
    return reqs


def benchmark_fused_rmsnorm(hidden_size: int = 1536, eps: float = 1e-6) -> list[dict]:
    import triton
    from lite_paged_infer.kernels.triton_rmsnorm import triton_fused_add_rms_norm

    def pytorch_add_rmsnorm(x: torch.Tensor, res: torch.Tensor, w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        updated = res + x
        xf = updated.float()
        normed = (w * (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).to(w.dtype))
        return normed, updated

    rows_list = [1, 8, 32, 128, 512, 1024]
    results: list[dict] = []
    w = torch.randn(hidden_size, device="cuda", dtype=torch.float16)

    for n_rows in rows_list:
        x = torch.randn(n_rows, hidden_size, device="cuda", dtype=torch.float16)
        res = torch.randn(n_rows, hidden_size, device="cuda", dtype=torch.float16)

        ms_pt = float(triton.testing.do_bench(lambda: pytorch_add_rmsnorm(x, res, w), warmup=25, rep=100))
        ms_tr = float(
            triton.testing.do_bench(
                lambda: triton_fused_add_rms_norm(x, res, w, eps), warmup=25, rep=100
            )
        )
        # Logical data moved: read x + read res + write updated_res + write normed (4 * rows * hidden * 2 bytes)
        bytes_moved = 4 * n_rows * hidden_size * 2
        bw_pt = bytes_moved / (ms_pt * 1e-3) / 1e9
        bw_tr = bytes_moved / (ms_tr * 1e-3) / 1e9
        rec = {
            "num_tokens": n_rows,
            "hidden_size": hidden_size,
            "pytorch_us": round(ms_pt * 1000.0, 2),
            "triton_us": round(ms_tr * 1000.0, 2),
            "speedup": round(ms_pt / ms_tr, 2),
            "pytorch_gb_s": round(bw_pt, 2),
            "triton_gb_s": round(bw_tr, 2),
        }
        results.append(rec)
        print(
            f"[FusedRMSNorm T={n_rows:>4} D={hidden_size}] PyTorch={rec['pytorch_us']:>6.1f}us "
            f"| Triton={rec['triton_us']:>6.1f}us ({rec['speedup']:.2f}x, {rec['triton_gb_s']:.1f} GB/s)",
            flush=True,
        )
    return results


def benchmark_paged_decode_kernel() -> list[dict]:
    import triton
    from lite_paged_infer.kernels.triton_paged_attention import triton_paged_decode_attention

    num_q_heads, num_kv_heads, head_dim, block_size = 14, 2, 64, 16
    scale = 1.0 / (head_dim**0.5)
    configs = [
        (8, 256),
        (16, 512),
        (16, 1024),
        (32, 1024),
        (32, 2048),
    ]
    results: list[dict] = []
    for batch_size, ctx_len in configs:
        blocks_per_seq = (ctx_len + block_size - 1) // block_size
        num_blocks = batch_size * blocks_per_seq + 32
        q = torch.randn(batch_size, num_q_heads, head_dim, device="cuda", dtype=torch.float16)
        k_cache = torch.randn(num_blocks, block_size, num_kv_heads, head_dim, device="cuda", dtype=torch.float16)
        v_cache = torch.randn(num_blocks, block_size, num_kv_heads, head_dim, device="cuda", dtype=torch.float16)

        pool = list(range(num_blocks))
        random.Random(7).shuffle(pool)
        bt = torch.tensor(
            [pool[i * blocks_per_seq : (i + 1) * blocks_per_seq] for i in range(batch_size)],
            device="cuda",
            dtype=torch.long,
        )
        ctx_lens = torch.full((batch_size,), ctx_len, device="cuda", dtype=torch.long)

        # Measure peak temporary workspace allocated per attention call
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base_mem = torch.cuda.memory_allocated()
        _ = _paged_decode_attention(q, k_cache, v_cache, bt, ctx_lens, None, scale)
        torch.cuda.synchronize()
        pt_extra_mb = (torch.cuda.max_memory_allocated() - base_mem) / (1024.0 * 1024.0)

        torch.cuda.reset_peak_memory_stats()
        base_mem_tr = torch.cuda.memory_allocated()
        _ = triton_paged_decode_attention(q, k_cache, v_cache, bt, ctx_lens, scale)
        torch.cuda.synchronize()
        tr_extra_mb = (torch.cuda.max_memory_allocated() - base_mem_tr) / (1024.0 * 1024.0)

        ms_pt = float(
            triton.testing.do_bench(
                lambda: _paged_decode_attention(q, k_cache, v_cache, bt, ctx_lens, None, scale),
                warmup=25,
                rep=100,
            )
        )
        ms_tr = float(
            triton.testing.do_bench(
                lambda: triton_paged_decode_attention(q, k_cache, v_cache, bt, ctx_lens, scale),
                warmup=25,
                rep=100,
            )
        )
        rec = {
            "batch_size": batch_size,
            "ctx_len": ctx_len,
            "pytorch_ms": round(ms_pt, 4),
            "triton_ms": round(ms_tr, 4),
            "speedup": round(ms_pt / ms_tr, 2),
            "pytorch_workspace_mb": round(pt_extra_mb, 2),
            "triton_workspace_mb": round(tr_extra_mb, 2),
        }
        results.append(rec)
        print(
            f"[PagedDecode B={batch_size:>2} L={ctx_len:>4}] PyTorch={rec['pytorch_ms']:.3f}ms ({rec['pytorch_workspace_mb']:.1f}MB temp) "
            f"| Triton GQA-Dot={rec['triton_ms']:.3f}ms ({rec['triton_workspace_mb']:.2f}MB temp) -> {rec['speedup']:.2f}x",
            flush=True,
        )
    return results


def benchmark_paged_prefill_kernel() -> list[dict]:
    import triton
    from lite_paged_infer.kernels.triton_paged_attention import triton_paged_prefill_attention

    num_q_heads, num_kv_heads, head_dim, block_size = 14, 2, 64, 16
    scale = 1.0 / (head_dim**0.5)
    configs = [
        (4, 128, 0),
        (8, 256, 64),
        (16, 256, 128),
        (16, 512, 128),
    ]
    results: list[dict] = []
    for batch_size, q_len, prefix_len in configs:
        kv_len = q_len + prefix_len
        blocks_per_seq = (kv_len + block_size - 1) // block_size
        num_blocks = batch_size * blocks_per_seq + 32

        q_prefill = torch.randn(batch_size * q_len, num_q_heads, head_dim, device="cuda", dtype=torch.float16)
        k_cache = torch.randn(num_blocks, block_size, num_kv_heads, head_dim, device="cuda", dtype=torch.float16)
        v_cache = torch.randn(num_blocks, block_size, num_kv_heads, head_dim, device="cuda", dtype=torch.float16)

        pool = list(range(num_blocks))
        random.Random(11).shuffle(pool)
        bt = torch.tensor(
            [pool[i * blocks_per_seq : (i + 1) * blocks_per_seq] for i in range(batch_size)],
            device="cuda",
            dtype=torch.long,
        )
        q_lens = [q_len] * batch_size
        kv_lens = [kv_len] * batch_size
        q_starts_t = torch.arange(0, batch_size * q_len, q_len, device="cuda", dtype=torch.long)
        q_lens_t = torch.full((batch_size,), q_len, device="cuda", dtype=torch.long)
        kv_lens_t = torch.full((batch_size,), kv_len, device="cuda", dtype=torch.long)

        ms_pt = float(
            triton.testing.do_bench(
                lambda: _paged_prefill_attention(q_prefill, k_cache, v_cache, q_lens, kv_lens, bt, None, scale),
                warmup=25,
                rep=100,
            )
        )
        ms_tr = float(
            triton.testing.do_bench(
                lambda: triton_paged_prefill_attention(
                    q_prefill, k_cache, v_cache, q_starts_t, q_lens_t, kv_lens_t, bt, q_len, scale
                ),
                warmup=25,
                rep=100,
            )
        )
        rec = {
            "batch_size": batch_size,
            "q_len": q_len,
            "prefix_len": prefix_len,
            "pytorch_ms": round(ms_pt, 4),
            "triton_ms": round(ms_tr, 4),
            "speedup": round(ms_pt / ms_tr, 2),
        }
        results.append(rec)
        print(
            f"[PagedPrefill B={batch_size:>2} Q={q_len:>3} Pfx={prefix_len:>3}] PyTorch={rec['pytorch_ms']:.3f}ms "
            f"| Triton tl.dot={rec['triton_ms']:.3f}ms -> {rec['speedup']:.2f}x",
            flush=True,
        )
    return results


def benchmark_e2e_engine_triton() -> list[dict]:
    cfg = ModelConfig.qwen2_5_0_5b()
    model = DecoderCausalLM.from_random(cfg, device="cuda", dtype=torch.float16, seed=42)

    modes = [
        ("PyTorch", False, False),
        ("TritonEager", True, False),
        ("TritonGraph", True, True),
    ]
    # Warmup all backends
    for _, use_t, use_g in modes:
        w_req = [GenerationRequest("w", [10, 11, 12, 13], SamplingParams(max_new_tokens=4, ignore_eos=True))]
        PagedLLMEngine(
            model, num_blocks=32, block_size=16, max_num_seqs=2, use_triton=use_t, use_cuda_graph=use_g
        ).generate(w_req)

    results: list[dict] = []
    for conc in (4, 8, 16):
        base = _build_skewed_eval_requests(cfg.vocab_size, num_requests=16)
        num_blocks = max(64, (conc * 512) // 16)
        for label, use_t, use_g in modes:
            eng = PagedLLMEngine(
                model,
                num_blocks=num_blocks,
                block_size=16,
                max_num_seqs=conc,
                max_num_batched_tokens=2048,
                enable_prefix_caching=False,
                enable_chunked_prefill=True,
                kv_dtype=torch.float16,
                use_triton=use_t,
                use_cuda_graph=use_g,
            )
            if use_g:
                # Warm up all decode CUDA graph buckets cleanly before timed serving run
                warm = [
                    GenerationRequest(f"warm_{i}", [10, 11, 12, 13], SamplingParams(max_new_tokens=3, ignore_eos=True))
                    for i in range(conc)
                ]
                eng.generate(warm)
                eng.warmup_cuda_graphs()

            reqs = [
                GenerationRequest(
                    r.request_id,
                    list(r.prompt_token_ids),
                    SamplingParams(
                        max_new_tokens=r.sampling_params.max_new_tokens,
                        temperature=0.0,
                        ignore_eos=True,
                    ),
                )
                for r in base
            ]
            m = eng.generate(reqs)
            rec = {
                "concurrency": conc,
                "backend": label,
                "output_throughput_tok_s": round(m.output_throughput_tok_s, 2),
                "tpot_p50_ms": round(m.tpot_p50_ms, 2),
                "ttft_p50_ms": round(m.ttft_p50_ms, 2),
                "peak_vram_mb": round(m.peak_vram_mb, 2),
            }
            results.append(rec)
            print(
                f"[E2E conc={conc:>2} {label:<11}] out_tps={rec['output_throughput_tok_s']:>6.1f} "
                f"| TPOT_p50={rec['tpot_p50_ms']:>5.1f}ms | VRAM={rec['peak_vram_mb']:.1f}MB",
                flush=True,
            )
            del eng
            torch.cuda.empty_cache()
    return results


def plot_triton_results(payload: dict, out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), dpi=180)
    w = 0.36

    # Panel 1: Fused Add+RMSNorm Latency
    rms = payload["fused_rmsnorm"]
    x1 = list(range(len(rms)))
    axes[0, 0].bar([i - w / 2 for i in x1], [r["pytorch_us"] for r in rms], width=w, color="#d95f02", label="PyTorch Eager")
    axes[0, 0].bar([i + w / 2 for i in x1], [r["triton_us"] for r in rms], width=w, color="#1b9e77", label="Triton Fused Add+Norm")
    axes[0, 0].set_xticks(x1)
    axes[0, 0].set_xticklabels([str(r["num_tokens"]) for r in rms])
    axes[0, 0].set_xlabel("Batch Tokens (hidden=1536)")
    axes[0, 0].set_ylabel("Kernel Latency (us)")
    axes[0, 0].set_title("Fused Add+RMSNorm Kernel")
    axes[0, 0].legend(fontsize=8.5)

    # Panel 2: Paged Prefill Kernel (Triton tl.dot vs PyTorch gather+SDPA)
    pref = payload.get("paged_prefill_kernel", [])
    x_p = list(range(len(pref)))
    axes[0, 1].bar([i - w / 2 for i in x_p], [r["pytorch_ms"] for r in pref], width=w, color="#d95f02", label="PyTorch Gather + SDPA")
    bars_p = axes[0, 1].bar([i + w / 2 for i in x_p], [r["triton_ms"] for r in pref], width=w, color="#1b9e77", label="Triton Paged Prefill (tl.dot)")
    axes[0, 1].set_xticks(x_p)
    axes[0, 1].set_xticklabels([f"B{r['batch_size']}\nQ{r['q_len']}+P{r['prefix_len']}" for r in pref], fontsize=8.5)
    axes[0, 1].set_xlabel("Prefill (Batch, Query Len + Cached Prefix)")
    axes[0, 1].set_ylabel("Kernel Latency (ms)")
    axes[0, 1].set_title("Paged Prefill Kernel (Tensor Core tl.dot)")
    if pref:
        top_p = max(r["pytorch_ms"] for r in pref)
        for bar, r in zip(bars_p, pref):
            axes[0, 1].text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + top_p * 0.02,
                f"{r['speedup']:.2f}x",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
                color="#1b9e77",
            )
    axes[0, 1].legend(fontsize=8.5)

    # Panel 3: PagedAttention Decode Kernel (GQA tl.dot + Split-K)
    pa = payload["paged_decode_kernel"]
    x2 = list(range(len(pa)))
    axes[1, 0].bar([i - w / 2 for i in x2], [r["pytorch_ms"] for r in pa], width=w, color="#d95f02", label="PyTorch Gather")
    bars_t = axes[1, 0].bar([i + w / 2 for i in x2], [r["triton_ms"] for r in pa], width=w, color="#1b9e77", label="Triton GQA tl.dot + Split-K")
    axes[1, 0].set_xticks(x2)
    axes[1, 0].set_xticklabels([f"B{r['batch_size']}\nL{r['ctx_len']}" for r in pa], fontsize=8.5)
    axes[1, 0].set_xlabel("Decode (Batch Size, Context Len)")
    axes[1, 0].set_ylabel("Kernel Latency (ms)")
    axes[1, 0].set_title("PagedAttention Decode Kernel")
    for bar, r in zip(bars_t, pa):
        axes[1, 0].text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + max(x["pytorch_ms"] for x in pa) * 0.02,
            f"{r['speedup']:.1f}x",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color="#1b9e77",
        )
    axes[1, 0].legend(fontsize=8.5)

    # Panel 4: E2E Engine Output Throughput (PyTorch vs Triton Eager vs Triton + CUDA Graph)
    e2e = payload["e2e_engine"]
    pt_rows = [r for r in e2e if r["backend"] == "PyTorch"]
    te_rows = [r for r in e2e if r["backend"] == "TritonEager"]
    tg_rows = [r for r in e2e if r["backend"] == "TritonGraph"]
    x3 = list(range(len(pt_rows)))
    w3 = 0.26
    axes[1, 1].bar([i - w3 for i in x3], [r["output_throughput_tok_s"] for r in pt_rows], width=w3, color="#7570b3", label="Paged PyTorch")
    axes[1, 1].bar(x3, [r["output_throughput_tok_s"] for r in te_rows], width=w3, color="#e7298a", label="Paged + Triton Eager")
    axes[1, 1].bar([i + w3 for i in x3], [r["output_throughput_tok_s"] for r in tg_rows], width=w3, color="#1b9e77", label="Paged + Triton + CUDA Graph")
    axes[1, 1].set_xticks(x3)
    axes[1, 1].set_xticklabels([f"conc={r['concurrency']}" for r in pt_rows])
    axes[1, 1].set_xlabel("Max Concurrent Sequences (Qwen2.5-0.5B)")
    axes[1, 1].set_ylabel("Output Throughput (tokens/s)")
    axes[1, 1].set_title("E2E Serving Throughput: Triton + CUDA Graph")
    axes[1, 1].legend(fontsize=8.5)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Triton kernels vs PyTorch.")
    parser.add_argument("--plot-only", action="store_true", help="Render PNG from existing JSON.")
    args = parser.parse_args()

    out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "triton_benchmark.json"
    png_path = out_dir / "triton_kernel_speedup.png"

    if not args.plot_only:
        payload = {
            "hardware": torch.cuda.get_device_name(0),
            "torch_version": torch.__version__,
            "fused_rmsnorm": benchmark_fused_rmsnorm(hidden_size=1536),
            "paged_prefill_kernel": benchmark_paged_prefill_kernel(),
            "paged_decode_kernel": benchmark_paged_decode_kernel(),
            "e2e_engine": benchmark_e2e_engine_triton(),
        }
        json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Saved JSON -> {json_path}", flush=True)
    else:
        payload = json.loads(json_path.read_text(encoding="utf-8"))

    try:
        plot_triton_results(payload, png_path)
        print(f"Saved PNG  -> {png_path}", flush=True)
    except ImportError:
        print("matplotlib not installed in current env; run `--plot-only` in an env with matplotlib.")


if __name__ == "__main__":
    main()
