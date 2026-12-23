from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import random
import subprocess
import sys
import time

import torch


@dataclass
class WorkloadSpec:
    request_id: str
    prompt_ids: list[int]
    output_len: int


def build_real_mixed_workload(model_dir: str, num_requests: int = 24) -> list[WorkloadSpec]:
    """Build deterministic 24-request skewed workload tokenized from real English/Chinese texts."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    short_seeds = [
        "Explain why continuous batching eliminates head-of-line tail waiting in LLM serving.",
        "Briefly compare static KV cache pre-allocation against PagedAttention block tables.",
        "用两句话概括为什么连续批处理能降低并发推理时的首字延迟与尾延迟。",
        "解释 Paged KV Cache 如何把外部显存碎片消除并限制内部碎片。",
    ]
    long_seed = (
        "Modern large language model serving systems operate across two distinct phases: "
        "compute-bound prefill and memory-bandwidth-bound autoregressive decode. "
        "In traditional static batching frameworks, the GPU reserves contiguous memory slots "
        "up to max_model_len for every sequence in the batch, forcing short prompts to occupy "
        "the same memory footprint and wall-clock execution steps as long outlier requests. "
        "PagedAttention partitions each request's Key-Value cache into fixed-size physical blocks "
        "managed via a non-contiguous block table, enabling dynamic allocation, automatic prefix sharing, "
        "and chunked prefill co-scheduling with ongoing decode steps. "
    )

    rng = random.Random(2025)
    specs: list[WorkloadSpec] = []
    for idx in range(num_requests):
        is_long = (idx % 4 == 0)  # 6 long outlier requests + 18 short interactive requests
        target_p = rng.randint(192, 256) if is_long else rng.randint(32, 64)
        out_len = rng.randint(128, 192) if is_long else rng.randint(16, 32)
        base_text = (long_seed * 4) if is_long else (short_seeds[idx % len(short_seeds)] + " " + long_seed)
        messages = [{"role": "user", "content": base_text}]
        formatted = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        ids = tok.encode(formatted, add_special_tokens=False)
        while len(ids) < target_p:
            ids = ids + ids
        specs.append(
            WorkloadSpec(
                request_id=f"ext_{idx:02d}",
                prompt_ids=ids[:target_p],
                output_len=out_len,
            )
        )
    return specs


def _peak_vram_mb() -> float:
    return torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)


def _run_lite_engine(backend: str, model_dir: str, specs: list[WorkloadSpec], max_num_seqs: int) -> dict:
    from lite_paged_infer.engine.paged_engine import PagedLLMEngine
    from lite_paged_infer.engine.request import GenerationRequest, SamplingParams
    from lite_paged_infer.engine.static_engine import StaticBatchLLMEngine
    from lite_paged_infer.model.hf_loader import load_hf_weights

    model = load_hf_weights(model_dir, device="cuda", dtype=torch.float16)

    def make_reqs(items: list[WorkloadSpec]) -> list[GenerationRequest]:
        return [
            GenerationRequest(
                s.request_id,
                list(s.prompt_ids),
                SamplingParams(max_new_tokens=s.output_len, temperature=0.0, ignore_eos=True),
            )
            for s in items
        ]

    if backend == "static":
        max_len = max(len(s.prompt_ids) + s.output_len for s in specs)
        max_model_len = max(512, max_len)
        eng_s = StaticBatchLLMEngine(
            model, max_batch_size=max_num_seqs, max_model_len=max_model_len, kv_dtype=torch.float16
        )
        # Warmup
        eng_s.generate([GenerationRequest("warm", specs[0].prompt_ids[:32], SamplingParams(max_new_tokens=4, ignore_eos=True))])
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        m = eng_s.generate(make_reqs(specs))
        return {
            "backend": "StaticBatch (ours)",
            "e2e_time_s": round(m.total_time_s, 4),
            "output_throughput_tok_s": round(m.output_throughput_tok_s, 2),
            "total_throughput_tok_s": round(m.total_throughput_tok_s, 2),
            "tpot_p50_ms": round(m.tpot_p50_ms, 2),
            "ttft_p50_ms": round(m.ttft_p50_ms, 2),
            "peak_vram_mb": round(m.peak_vram_mb, 2),
            "total_prompt_tokens": m.total_prompt_tokens,
            "total_output_tokens": m.total_output_tokens,
        }

    cfg_map = {
        "paged_pytorch": ("Paged PyTorch (ours, FP16)", False, False, "none", "none"),
        "paged_triton_eager": ("Paged Triton Eager (ours, FP16)", True, False, "none", "none"),
        "paged_triton_graph": ("Paged Triton + Async CUDAGraph (ours, FP16)", True, True, "none", "none"),
        "paged_triton_had_graph": ("Paged Triton + INT8-Had KV + CUDAGraph (ours)", True, True, "int8_had", "none"),
        "paged_triton_w8a16_graph": ("Paged Triton W8A16 + CUDAGraph (ours, INT8 Wt)", True, True, "none", "int8"),
        "paged_triton_w8kv8had_graph": ("Paged Triton W8A16+INT8-Had + CUDAGraph (ours)", True, True, "int8_had", "int8"),
        "paged_triton_w4awq_graph": ("Paged Triton W4-AWQ + CUDAGraph (ours, INT4 Wt)", True, True, "none", "int4_awq"),
    }
    label, use_triton, use_graph, kv_q, w_q = cfg_map[backend]
    awq_calib_tokens = None
    if w_q == "int4_awq":
        from transformers import AutoTokenizer
        from lite_paged_infer.model.awq import DEFAULT_AWQ_CALIB_TEXTS

        tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        awq_calib_tokens = [tok.encode(t, add_special_tokens=False) for t in DEFAULT_AWQ_CALIB_TEXTS]

    eng = PagedLLMEngine(
        model,
        num_blocks=512,
        block_size=16,
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=2048,
        enable_prefix_caching=False,
        enable_chunked_prefill=True,
        kv_dtype=torch.float16,
        kv_quant=kv_q,
        weight_quant=w_q,
        awq_group_size=32,
        awq_calibration_tokens=awq_calib_tokens,
        use_triton=use_triton,
        use_flash_decoding=True,
        use_cuda_graph=use_graph,
    )
    # Warmup active buckets up to max_num_seqs cleanly before timed workload
    warm_bs = min(max_num_seqs, len(specs))
    warm_reqs = [
        GenerationRequest(f"warm_{i}", list(specs[i].prompt_ids[:32]), SamplingParams(max_new_tokens=4, ignore_eos=True))
        for i in range(warm_bs)
    ]
    eng.generate(warm_reqs)
    if use_graph:
        eng.warmup_cuda_graphs()

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    m = eng.generate(make_reqs(specs))
    return {
        "backend": label,
        "e2e_time_s": round(m.total_time_s, 4),
        "output_throughput_tok_s": round(m.output_throughput_tok_s, 2),
        "total_throughput_tok_s": round(m.total_throughput_tok_s, 2),
        "tpot_p50_ms": round(m.tpot_p50_ms, 2),
        "ttft_p50_ms": round(m.ttft_p50_ms, 2),
        "peak_vram_mb": round(m.peak_vram_mb, 2),
        "total_prompt_tokens": m.total_prompt_tokens,
        "total_output_tokens": m.total_output_tokens,
    }


def _run_hf_batched(model_dir: str, specs: list[WorkloadSpec], max_batch_size: int) -> dict:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    pad_id = int(tok.pad_token_id)

    hf_model = AutoModelForCausalLM.from_pretrained(
        model_dir, dtype=torch.float16, local_files_only=True
    ).to("cuda").eval()

    # Warmup
    with torch.inference_mode():
        w_inp = torch.tensor([specs[0].prompt_ids[:32]], device="cuda", dtype=torch.long)
        _ = hf_model.generate(
            w_inp,
            max_new_tokens=4,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            repetition_penalty=1.0,
            eos_token_id=None,
        )

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()

    total_prompt = sum(len(s.prompt_ids) for s in specs)
    total_output = sum(s.output_len for s in specs)
    with torch.inference_mode():
        for start in range(0, len(specs), max_batch_size):
            wave = specs[start : start + max_batch_size]
            max_p = max(len(s.prompt_ids) for s in wave)
            max_o = max(s.output_len for s in wave)
            padded_ids = []
            attn_masks = []
            for s in wave:
                pad_len = max_p - len(s.prompt_ids)
                padded_ids.append([pad_id] * pad_len + s.prompt_ids)
                attn_masks.append([0] * pad_len + [1] * len(s.prompt_ids))
            inp_t = torch.tensor(padded_ids, device="cuda", dtype=torch.long)
            mask_t = torch.tensor(attn_masks, device="cuda", dtype=torch.long)
            _ = hf_model.generate(
                inp_t,
                attention_mask=mask_t,
                max_new_tokens=max_o,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                repetition_penalty=1.0,
                eos_token_id=None,
                pad_token_id=pad_id,
                use_cache=True,
            )

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    return {
        "backend": "HF Transformers (batched)",
        "e2e_time_s": round(elapsed, 4),
        "output_throughput_tok_s": round(total_output / elapsed, 2),
        "total_throughput_tok_s": round((total_prompt + total_output) / elapsed, 2),
        "tpot_p50_ms": None,
        "ttft_p50_ms": None,
        "peak_vram_mb": round(_peak_vram_mb(), 2),
        "total_prompt_tokens": total_prompt,
        "total_output_tokens": total_output,
    }


def _run_vllm(model_dir: str, specs: list[WorkloadSpec], max_num_seqs: int, enforce_eager: bool) -> dict:
    from vllm import LLM, SamplingParams as VllmSamplingParams, TokensPrompt

    llm = LLM(
        model=model_dir,
        dtype="float16",
        max_num_seqs=max_num_seqs,
        max_model_len=1024,
        gpu_memory_utilization=0.45,
        enforce_eager=enforce_eager,
        generation_config="vllm",
        disable_log_stats=True,
    )

    # Warmup
    _ = llm.generate(
        [TokensPrompt(prompt_token_ids=list(specs[0].prompt_ids[:32]))],
        VllmSamplingParams(temperature=0.0, repetition_penalty=1.0, max_tokens=4, ignore_eos=True),
        use_tqdm=False,
    )

    prompts = [TokensPrompt(prompt_token_ids=list(s.prompt_ids)) for s in specs]
    sp_list = [
        VllmSamplingParams(
            temperature=0.0, repetition_penalty=1.0, max_tokens=s.output_len, ignore_eos=True
        )
        for s in specs
    ]

    t0 = time.perf_counter()
    outputs = llm.generate(prompts, sp_list, use_tqdm=False)
    elapsed = time.perf_counter() - t0

    total_prompt = sum(len(s.prompt_ids) for s in specs)
    total_output = sum(len(o.outputs[0].token_ids) for o in outputs)
    label = "vLLM (Eager)" if enforce_eager else "vLLM (CUDA Graph)"
    return {
        "backend": label,
        "e2e_time_s": round(elapsed, 4),
        "output_throughput_tok_s": round(total_output / elapsed, 2),
        "total_throughput_tok_s": round((total_prompt + total_output) / elapsed, 2),
        "tpot_p50_ms": None,
        "ttft_p50_ms": None,
        "peak_vram_mb": None,
        "total_prompt_tokens": total_prompt,
        "total_output_tokens": total_output,
    }


def plot_external_baselines(payload: dict, out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = payload["results"]
    labels = [r["backend"] for r in rows]
    out_tps = [r["output_throughput_tok_s"] for r in rows]
    lat_s = [r["e2e_time_s"] for r in rows]

    color_map = {
        "HF Transformers (batched)": "#999999",
        "StaticBatch (ours)": "#d95f02",
        "Paged PyTorch (ours, FP16)": "#7570b3",
        "Paged Triton Eager (ours, FP16)": "#e7298a",
        "vLLM (Eager)": "#66a61e",
        "vLLM (CUDA Graph)": "#1f78b4",
        "Paged Triton + Async CUDAGraph (ours, FP16)": "#1b9e77",
        "Paged Triton + INT8-Had KV + CUDAGraph (ours)": "#17becf",
        "Paged Triton W8A16 + CUDAGraph (ours, INT8 Wt)": "#e6ab02",
        "Paged Triton W8A16+INT8-Had + CUDAGraph (ours)": "#d95f02",
        "Paged Triton W4-AWQ + CUDAGraph (ours, INT4 Wt)": "#984ea3",
    }
    colors = [color_map.get(lbl, "#386cb0") for lbl in labels]

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(15.4, 6.8), dpi=180)
    y_pos = list(range(len(labels)))

    # Panel 1: Output Throughput (tokens/s)
    bars1 = axes[0].barh(y_pos, out_tps, color=colors, height=0.62, edgecolor="#222222", linewidth=0.6)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(labels, fontsize=9)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Output Generation Throughput (tokens/s)")
    axes[0].set_title(
        f"Real Qwen2.5-0.5B-Instruct (FP16) Serving Throughput\n"
        f"{payload['hardware']} | 24 Skewed Requests (conc={payload['max_num_seqs']})"
    )
    axes[0].set_xlim(0, max(out_tps) * 1.24)
    for bar, val in zip(bars1, out_tps):
        axes[0].text(
            val + max(out_tps) * 0.015,
            bar.get_y() + bar.get_height() / 2.0,
            f"{val:.1f} tok/s",
            va="center",
            ha="left",
            fontsize=8.5,
            fontweight="bold",
        )

    # Panel 2: E2E Wall Latency (lower is better)
    bars2 = axes[1].barh(y_pos, lat_s, color=colors, height=0.62, edgecolor="#222222", linewidth=0.6)
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(["" for _ in labels])
    axes[1].invert_yaxis()
    axes[1].set_xlabel("End-to-End 24-Request Batch Time (seconds, Lower is Better)")
    axes[1].set_title("Wall-Clock Completion Latency vs External Baselines")
    axes[1].set_xlim(0, max(lat_s) * 1.18)
    for bar, val in zip(bars2, lat_s):
        axes[1].text(
            val + max(lat_s) * 0.015,
            bar.get_y() + bar.get_height() / 2.0,
            f"{val:.2f} s",
            va="center",
            ha="left",
            fontsize=8.5,
            fontweight="bold",
        )

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark lite-paged-infer vs HF & vLLM on real weights.")
    parser.add_argument("--model-dir", type=str, default="/root/models/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--max-num-seqs", type=int, default=16)
    parser.add_argument("--num-requests", type=int, default=24)
    parser.add_argument(
        "--backend",
        type=str,
        default="all",
        choices=[
            "all",
            "hf",
            "static",
            "paged_pytorch",
            "paged_triton_eager",
            "paged_triton_graph",
            "paged_triton_had_graph",
            "paged_triton_w8a16_graph",
            "paged_triton_w8kv8had_graph",
            "paged_triton_w4awq_graph",
            "vllm_eager",
            "vllm_graph",
        ],
    )
    parser.add_argument("--plot-only", action="store_true")
    parser.add_argument("--cooldown", type=float, default=3.0, help="Seconds to cool GPU between isolated runs.")
    args = parser.parse_args()

    out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "external_baselines.json"
    png_path = out_dir / "external_baselines.png"

    if args.plot_only:
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        plot_external_baselines(payload, png_path)
        print(f"Saved PNG -> {png_path}", flush=True)
        return

    specs = build_real_mixed_workload(args.model_dir, num_requests=args.num_requests)

    if args.backend != "all":
        if args.backend == "hf":
            rec = _run_hf_batched(args.model_dir, specs, args.max_num_seqs)
        elif args.backend in (
            "static",
            "paged_pytorch",
            "paged_triton_eager",
            "paged_triton_graph",
            "paged_triton_had_graph",
            "paged_triton_w8a16_graph",
            "paged_triton_w8kv8had_graph",
            "paged_triton_w4awq_graph",
        ):
            rec = _run_lite_engine(args.backend, args.model_dir, specs, args.max_num_seqs)
        elif args.backend == "vllm_eager":
            rec = _run_vllm(args.model_dir, specs, args.max_num_seqs, enforce_eager=True)
        elif args.backend == "vllm_graph":
            rec = _run_vllm(args.model_dir, specs, args.max_num_seqs, enforce_eager=False)
        else:
            raise ValueError(args.backend)
        print(f"__BENCH_JSON__:{json.dumps(rec)}", flush=True)
        return

    order = [
        "hf",
        "static",
        "paged_pytorch",
        "paged_triton_eager",
        "vllm_eager",
        "vllm_graph",
        "paged_triton_graph",
        "paged_triton_had_graph",
        "paged_triton_w8a16_graph",
        "paged_triton_w8kv8had_graph",
        "paged_triton_w4awq_graph",
    ]
    results: list[dict] = []
    for backend in order:
        cmd = [
            sys.executable,
            __file__,
            "--model-dir",
            args.model_dir,
            "--max-num-seqs",
            str(args.max_num_seqs),
            "--num-requests",
            str(args.num_requests),
            "--backend",
            backend,
        ]
        print(f"\n--- Running isolated baseline: {backend} ---", flush=True)
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            print(proc.stdout)
            print(proc.stderr)
            raise RuntimeError(f"Baseline {backend} failed with exit code {proc.returncode}")
        line = next(
            (ln for ln in reversed(proc.stdout.splitlines()) if ln.startswith("__BENCH_JSON__:")),
            None,
        )
        if line is None:
            raise RuntimeError(f"Missing result JSON line for {backend}:\n{proc.stdout}\n{proc.stderr}")
        rec = json.loads(line.split("__BENCH_JSON__:", 1)[1])
        results.append(rec)
        print(
            f"[{rec['backend']}] out={rec['output_throughput_tok_s']:.1f} tok/s "
            f"| e2e={rec['e2e_time_s']:.3f}s | tpot_p50={rec['tpot_p50_ms']}",
            flush=True,
        )
        if args.cooldown > 0:
            time.sleep(args.cooldown)

    payload = {
        "model": Path(args.model_dir).name,
        "dtype": "float16",
        "hardware": torch.cuda.get_device_name(0),
        "max_num_seqs": args.max_num_seqs,
        "num_requests": args.num_requests,
        "results": results,
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved JSON -> {json_path}", flush=True)
    plot_external_baselines(payload, png_path)
    print(f"Saved PNG  -> {png_path}", flush=True)


if __name__ == "__main__":
    main()
