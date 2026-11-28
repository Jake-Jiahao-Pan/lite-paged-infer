from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from benchmarks.workload import build_shared_prefix_requests, build_skewed_requests
from lite_paged_infer.engine.paged_engine import PagedLLMEngine
from lite_paged_infer.engine.request import EngineRunMetrics, GenerationRequest, SamplingParams
from lite_paged_infer.engine.static_engine import StaticBatchLLMEngine
from lite_paged_infer.model.config import ModelConfig
from lite_paged_infer.model.llama import DecoderCausalLM


def _metrics_to_dict(m: EngineRunMetrics, concurrency: int) -> dict:
    return {
        "concurrency": concurrency,
        "engine": m.engine_name,
        "num_requests": m.num_requests,
        "total_prompt_tokens": m.total_prompt_tokens,
        "total_output_tokens": m.total_output_tokens,
        "total_time_s": round(m.total_time_s, 4),
        "output_throughput_tok_s": round(m.output_throughput_tok_s, 2),
        "total_throughput_tok_s": round(m.total_throughput_tok_s, 2),
        "ttft_mean_ms": round(m.ttft_mean_ms, 2),
        "ttft_p50_ms": round(m.ttft_p50_ms, 2),
        "ttft_p99_ms": round(m.ttft_p99_ms, 2),
        "tpot_mean_ms": round(m.tpot_mean_ms, 2),
        "tpot_p50_ms": round(m.tpot_p50_ms, 2),
        "tpot_p99_ms": round(m.tpot_p99_ms, 2),
        "e2e_mean_ms": round(m.e2e_mean_ms, 2),
        "peak_vram_mb": round(m.peak_vram_mb, 2),
        "kv_pool_allocated_mb": round(m.kv_pool_allocated_mb, 2),
        "avg_kv_utilization_pct": round(m.avg_kv_utilization * 100.0, 2),
        "prefix_cache_hit_rate_pct": round(m.prefix_cache_hit_rate * 100.0, 2),
        "num_preemptions": m.num_preemptions,
    }


def _warmup(model: DecoderCausalLM, device: str, dtype: torch.dtype) -> None:
    warm_req_s = [
        GenerationRequest("w0", [11, 12, 13, 14], SamplingParams(max_new_tokens=4, ignore_eos=True))
    ]
    StaticBatchLLMEngine(model, max_batch_size=2, max_model_len=64, kv_dtype=dtype).generate(warm_req_s)
    warm_req_p = [
        GenerationRequest("w1", [11, 12, 13, 14], SamplingParams(max_new_tokens=4, ignore_eos=True))
    ]
    PagedLLMEngine(model, num_blocks=16, block_size=16, max_num_seqs=2, kv_dtype=dtype).generate(warm_req_p)
    if device == "cuda":
        torch.cuda.synchronize()


def run_concurrency_sweep(
    model: DecoderCausalLM,
    device: str,
    dtype: torch.dtype,
    concurrencies: tuple[int, ...] = (1, 2, 4, 8, 16),
    num_requests: int = 24,
) -> list[dict]:
    records: list[dict] = []
    max_model_len = 512

    for conc in concurrencies:
        base_requests = build_skewed_requests(
            num_requests=num_requests,
            vocab_size=model.config.vocab_size,
            seed=42,
            short_prompt_range=(20, 48),
            short_out_range=(8, 20),
            long_prompt_range=(128, 224),
            long_out_range=(64, 104),
            long_ratio=0.25,
        )

        # 1. Static Batching Baseline
        static_reqs = [
            GenerationRequest(
                request_id=r.request_id,
                prompt_token_ids=list(r.prompt_token_ids),
                sampling_params=SamplingParams(
                    max_new_tokens=r.sampling_params.max_new_tokens,
                    temperature=0.0,
                    ignore_eos=True,
                ),
            )
            for r in base_requests
        ]
        static_engine = StaticBatchLLMEngine(
            model,
            max_batch_size=conc,
            max_model_len=max_model_len,
            kv_dtype=dtype,
        )
        m_static = static_engine.generate(static_reqs)
        rec_s = _metrics_to_dict(m_static, conc)
        records.append(rec_s)
        print(
            f"[Sweep conc={conc:>2}] Static  | out_tps={rec_s['output_throughput_tok_s']:>6.1f} "
            f"| TTFT_p50={rec_s['ttft_p50_ms']:>7.1f}ms | TPOT_p50={rec_s['tpot_p50_ms']:>5.1f}ms",
            flush=True,
        )
        del static_engine
        if device == "cuda":
            torch.cuda.empty_cache()

        # 2. Continuous Batching + Paged KV Cache
        num_blocks = max(64, (conc * max_model_len) // 16)
        paged_reqs = [
            GenerationRequest(
                request_id=r.request_id,
                prompt_token_ids=list(r.prompt_token_ids),
                sampling_params=SamplingParams(
                    max_new_tokens=r.sampling_params.max_new_tokens,
                    temperature=0.0,
                    ignore_eos=True,
                ),
            )
            for r in base_requests
        ]
        paged_engine = PagedLLMEngine(
            model,
            num_blocks=num_blocks,
            block_size=16,
            max_num_seqs=conc,
            max_num_batched_tokens=2048,
            enable_prefix_caching=False,
            enable_chunked_prefill=True,
            kv_dtype=dtype,
        )
        m_paged = paged_engine.generate(paged_reqs)
        rec_p = _metrics_to_dict(m_paged, conc)
        records.append(rec_p)
        print(
            f"[Sweep conc={conc:>2}] Paged   | out_tps={rec_p['output_throughput_tok_s']:>6.1f} "
            f"| TTFT_p50={rec_p['ttft_p50_ms']:>7.1f}ms | TPOT_p50={rec_p['tpot_p50_ms']:>5.1f}ms",
            flush=True,
        )
        del paged_engine
        if device == "cuda":
            torch.cuda.empty_cache()

    return records


def run_prefix_caching_ablation(
    model: DecoderCausalLM,
    device: str,
    dtype: torch.dtype,
    prefix_lengths: tuple[int, ...] = (256, 512, 1024, 2048),
) -> list[dict]:
    records: list[dict] = []
    for plen in prefix_lengths:
        base = build_shared_prefix_requests(
            num_requests=8,
            shared_prefix_len=plen,
            suffix_len=16,
            output_len=1,
            num_groups=1,
            vocab_size=model.config.vocab_size,
            seed=101,
        )
        for enable_apc in (False, True):
            reqs = [
                GenerationRequest(
                    request_id=r.request_id,
                    prompt_token_ids=list(r.prompt_token_ids),
                    sampling_params=SamplingParams(
                        max_new_tokens=r.sampling_params.max_new_tokens,
                        temperature=0.0,
                        ignore_eos=True,
                    ),
                )
                for r in base
            ]
            # max_num_seqs=1 models sequential turns sharing a long system/RAG prefix
            engine = PagedLLMEngine(
                model,
                num_blocks=512,
                block_size=16,
                max_num_seqs=1,
                max_num_batched_tokens=4096,
                enable_prefix_caching=enable_apc,
                enable_chunked_prefill=False,
                kv_dtype=dtype,
            )
            m = engine.generate(reqs)
            rec = _metrics_to_dict(m, concurrency=1)
            rec["shared_prefix_len"] = plen
            rec["prefix_caching_enabled"] = enable_apc
            # Measure steady-state per-request prefill execution latency (excluding burst queueing)
            # Total wall time / num_requests gives exact average prefill TTFT per incoming turn!
            rec["turn_ttft_ms"] = round((m.total_time_s / m.num_requests) * 1000.0, 2)
            records.append(rec)
            print(
                f"[APC prefix={plen:>4} on={str(enable_apc):<5}] total_tps={rec['total_throughput_tok_s']:>7.1f} "
                f"| turn_TTFT={rec['turn_ttft_ms']:>6.1f}ms | hit_rate={rec['prefix_cache_hit_rate_pct']:>5.1f}%",
                flush=True,
            )
            del engine
            if device == "cuda":
                torch.cuda.empty_cache()
    return records


def plot_throughput_results(records: list[dict], out_path: Path) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9.0), dpi=180)

    static_rows = [r for r in records if r["engine"] == "StaticBatchEngine"]
    paged_rows = [r for r in records if r["engine"] == "PagedContinuousEngine"]
    x = [r["concurrency"] for r in static_rows]

    # 1. Output Throughput
    axes[0, 0].plot(
        x,
        [r["output_throughput_tok_s"] for r in static_rows],
        marker="o",
        linewidth=2.2,
        color="#d95f02",
        label="Static Batching (Baseline)",
    )
    axes[0, 0].plot(
        x,
        [r["output_throughput_tok_s"] for r in paged_rows],
        marker="s",
        linewidth=2.2,
        color="#1b9e77",
        label="Continuous Batching + Paged KV",
    )
    axes[0, 0].set_title("Output Throughput vs Concurrency")
    axes[0, 0].set_xlabel("Max Concurrent Sequences (Batch Limit)")
    axes[0, 0].set_ylabel("Output Throughput (tokens/s)")
    axes[0, 0].set_xticks(x)
    axes[0, 0].legend()

    # 2. TTFT P50 & P99
    axes[0, 1].plot(
        x,
        [r["ttft_p50_ms"] for r in static_rows],
        marker="o",
        linewidth=2.0,
        color="#d95f02",
        label="Static TTFT P50",
    )
    axes[0, 1].plot(
        x,
        [r["ttft_p99_ms"] for r in static_rows],
        marker="o",
        linestyle="--",
        linewidth=1.8,
        color="#fc8d62",
        label="Static TTFT P99",
    )
    axes[0, 1].plot(
        x,
        [r["ttft_p50_ms"] for r in paged_rows],
        marker="s",
        linewidth=2.0,
        color="#1b9e77",
        label="Paged Continuous TTFT P50",
    )
    axes[0, 1].plot(
        x,
        [r["ttft_p99_ms"] for r in paged_rows],
        marker="s",
        linestyle="--",
        linewidth=1.8,
        color="#66c2a5",
        label="Paged Continuous TTFT P99",
    )
    axes[0, 1].set_title("Time To First Token (TTFT) vs Concurrency")
    axes[0, 1].set_xlabel("Max Concurrent Sequences (Batch Limit)")
    axes[0, 1].set_ylabel("TTFT Latency (ms)")
    axes[0, 1].set_xticks(x)
    axes[0, 1].legend(fontsize=8.5)

    # 3. TPOT P50
    axes[1, 0].plot(
        x,
        [r["tpot_p50_ms"] for r in static_rows],
        marker="o",
        linewidth=2.2,
        color="#d95f02",
        label="Static TPOT P50",
    )
    axes[1, 0].plot(
        x,
        [r["tpot_p50_ms"] for r in paged_rows],
        marker="s",
        linewidth=2.2,
        color="#1b9e77",
        label="Paged Continuous TPOT P50",
    )
    axes[1, 0].set_title("Time Per Output Token (TPOT P50) vs Concurrency")
    axes[1, 0].set_xlabel("Max Concurrent Sequences (Batch Limit)")
    axes[1, 0].set_ylabel("TPOT (ms / token)")
    axes[1, 0].set_xticks(x)
    axes[1, 0].legend()

    # 4. E2E Mean Latency
    axes[1, 1].plot(
        x,
        [r["e2e_mean_ms"] for r in static_rows],
        marker="o",
        linewidth=2.2,
        color="#d95f02",
        label="Static Mean E2E Latency",
    )
    axes[1, 1].plot(
        x,
        [r["e2e_mean_ms"] for r in paged_rows],
        marker="s",
        linewidth=2.2,
        color="#1b9e77",
        label="Paged Continuous Mean E2E Latency",
    )
    axes[1, 1].set_title("Average End-to-End Request Latency")
    axes[1, 1].set_xlabel("Max Concurrent Sequences (Batch Limit)")
    axes[1, 1].set_ylabel("Mean Request Latency (ms)")
    axes[1, 1].set_xticks(x)
    axes[1, 1].legend()

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_prefix_ablation(records: list[dict], out_path: Path) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.6), dpi=180)

    off_rows = [r for r in records if not r["prefix_caching_enabled"]]
    on_rows = [r for r in records if r["prefix_caching_enabled"]]
    x = [r["shared_prefix_len"] for r in off_rows]
    idx = list(range(len(x)))
    width = 0.35

    axes[0].bar(
        [i - width / 2 for i in idx],
        [r.get("turn_ttft_ms", r["ttft_mean_ms"]) for r in off_rows],
        width=width,
        color="#7570b3",
        label="Prefix Cache OFF",
    )
    axes[0].bar(
        [i + width / 2 for i in idx],
        [r.get("turn_ttft_ms", r["ttft_mean_ms"]) for r in on_rows],
        width=width,
        color="#e7298a",
        label="Prefix Cache ON (APC)",
    )
    axes[0].set_xticks(idx)
    axes[0].set_xticklabels([str(v) for v in x])
    axes[0].set_xlabel("Shared Prefix Length (tokens)")
    axes[0].set_ylabel("Per-Turn Prefill Latency / TTFT (ms)")
    axes[0].set_title("Prefill TTFT Reduction via Automatic Prefix Caching")
    axes[0].legend()

    axes[1].bar(
        [i - width / 2 for i in idx],
        [r["total_throughput_tok_s"] for r in off_rows],
        width=width,
        color="#7570b3",
        label="Prefix Cache OFF",
    )
    axes[1].bar(
        [i + width / 2 for i in idx],
        [r["total_throughput_tok_s"] for r in on_rows],
        width=width,
        color="#e7298a",
        label="Prefix Cache ON (APC)",
    )
    axes[1].set_xticks(idx)
    axes[1].set_xticklabels([str(v) for v in x])
    axes[1].set_xlabel("Shared Prefix Length (tokens)")
    axes[1].set_ylabel("Effective Total Throughput (tokens/s)")
    axes[1].set_title("Total Serving Throughput (Prompt + Output tok/s)")
    axes[1].legend()

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run RTX 4070 throughput and APC benchmarks.")
    parser.add_argument("--only-sweep", action="store_true", help="Run only concurrency sweep.")
    parser.add_argument("--only-apc", action="store_true", help="Run only prefix cache ablation.")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    gpu_name = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"

    # Qwen2.5-0.5B architecture in fp16 (~1 GB weights) for realistic 8GB GPU benchmarking
    cfg = ModelConfig.qwen2_5_0_5b()
    model = DecoderCausalLM.from_random(cfg, device=device, dtype=dtype, seed=42)
    _warmup(model, device=device, dtype=dtype)

    out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "throughput_benchmark.json"
    existing = json.loads(json_path.read_text(encoding="utf-8")) if json_path.exists() else {}

    sweep = existing.get("concurrency_sweep", [])
    apc = existing.get("prefix_cache_ablation", [])

    if not args.only_apc:
        sweep = run_concurrency_sweep(
            model, device=device, dtype=dtype, concurrencies=(1, 2, 4, 8, 16), num_requests=24
        )
    if not args.only_sweep:
        apc = run_prefix_caching_ablation(
            model, device=device, dtype=dtype, prefix_lengths=(256, 512, 1024, 2048)
        )

    payload = {
        "hardware": gpu_name,
        "dtype": str(dtype),
        "model": "Qwen2.5-0.5B architecture (24L, 14H_q, 2H_kv, d=896)",
        "concurrency_sweep": sweep,
        "prefix_cache_ablation": apc,
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    tp_png = out_dir / "throughput_latency_comparison.png"
    apc_png = out_dir / "prefix_cache_ablation.png"
    if sweep:
        plot_throughput_results(sweep, tp_png)
    if apc:
        plot_prefix_ablation(apc, apc_png)

    print(f"Hardware: {gpu_name} | dtype={dtype}")
    print(f"Saved JSON -> {json_path}")
    if sweep:
        print(f"Saved PNG  -> {tp_png}")
    if apc:
        print(f"Saved PNG  -> {apc_png}")


if __name__ == "__main__":
    main()
