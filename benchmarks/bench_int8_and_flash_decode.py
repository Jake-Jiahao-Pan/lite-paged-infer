from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random

import torch
import torch.nn.functional as F

from lite_paged_infer.kv_cache.block_manager import BlockManager
from lite_paged_infer.kv_cache.cache_pool import (
    PagedBatchMetadata,
    PagedKVCachePool,
    _paged_decode_attention,
    quantize_kv_int8,
)
from lite_paged_infer.model.config import ModelConfig
from lite_paged_infer.model.llama import DecoderCausalLM


def benchmark_flash_decoding_splitk() -> list[dict]:
    import triton
    from lite_paged_infer.kernels.triton_paged_attention import (
        choose_flash_decode_splits,
        triton_paged_decode_attention,
    )

    num_q_heads, num_kv_heads, head_dim, block_size = 14, 2, 64, 16
    scale = 1.0 / (head_dim**0.5)
    configs = [
        (1, 512),
        (1, 1024),
        (1, 2048),
        (1, 4096),
        (2, 2048),
        (4, 2048),
    ]
    results: list[dict] = []
    for batch_size, ctx_len in configs:
        blocks_per_seq = (ctx_len + block_size - 1) // block_size
        num_blocks = batch_size * blocks_per_seq + 32
        q = torch.randn(batch_size, num_q_heads, head_dim, device="cuda", dtype=torch.float16)
        k_fp16 = torch.randn(num_blocks, block_size, num_kv_heads, head_dim, device="cuda", dtype=torch.float16)
        v_fp16 = torch.randn(num_blocks, block_size, num_kv_heads, head_dim, device="cuda", dtype=torch.float16)
        k_i8, k_sc = quantize_kv_int8(k_fp16, scale_dtype=torch.float16)
        v_i8, v_sc = quantize_kv_int8(v_fp16, scale_dtype=torch.float16)

        pool = list(range(num_blocks))
        random.Random(19).shuffle(pool)
        bt = torch.tensor(
            [pool[i * blocks_per_seq : (i + 1) * blocks_per_seq] for i in range(batch_size)],
            device="cuda",
            dtype=torch.long,
        )
        ctx_lens = torch.full((batch_size,), ctx_len, device="cuda", dtype=torch.long)
        splits = choose_flash_decode_splits(batch_size, num_kv_heads, blocks_per_seq)

        ms_pt = float(
            triton.testing.do_bench(
                lambda: _paged_decode_attention(q, k_fp16, v_fp16, bt, ctx_lens, None, scale),
                warmup=25,
                rep=100,
            )
        )
        ms_1s = float(
            triton.testing.do_bench(
                lambda: triton_paged_decode_attention(
                    q, k_fp16, v_fp16, bt, ctx_lens, scale, use_flash_decoding=False, num_splits=1
                ),
                warmup=25,
                rep=100,
            )
        )
        ms_fd = float(
            triton.testing.do_bench(
                lambda: triton_paged_decode_attention(
                    q, k_fp16, v_fp16, bt, ctx_lens, scale, use_flash_decoding=True, num_splits=splits
                ),
                warmup=25,
                rep=100,
            )
        )
        ms_fd_i8 = float(
            triton.testing.do_bench(
                lambda: triton_paged_decode_attention(
                    q,
                    k_i8,
                    v_i8,
                    bt,
                    ctx_lens,
                    scale,
                    k_scales=k_sc,
                    v_scales=v_sc,
                    use_flash_decoding=True,
                    num_splits=splits,
                ),
                warmup=25,
                rep=100,
            )
        )
        rec = {
            "batch_size": batch_size,
            "ctx_len": ctx_len,
            "num_splits": splits,
            "pytorch_fp16_ms": round(ms_pt, 4),
            "triton_1stage_fp16_ms": round(ms_1s, 4),
            "triton_flashdecode_fp16_ms": round(ms_fd, 4),
            "triton_flashdecode_int8_ms": round(ms_fd_i8, 4),
            "splitk_vs_1stage_speedup": round(ms_1s / ms_fd, 2),
            "flashdecode_vs_pytorch_speedup": round(ms_pt / ms_fd, 2),
        }
        results.append(rec)
        print(
            f"[FlashDecode B={batch_size} L={ctx_len:>4} splits={splits:>2}] "
            f"PyTorch={rec['pytorch_fp16_ms']:.3f}ms | 1Stage={rec['triton_1stage_fp16_ms']:.3f}ms "
            f"| SplitK={rec['triton_flashdecode_fp16_ms']:.3f}ms ({rec['splitk_vs_1stage_speedup']:.2f}x vs 1Stage) "
            f"| SplitK+INT8={rec['triton_flashdecode_int8_ms']:.3f}ms",
            flush=True,
        )
    return results


def benchmark_int8_capacity_and_accuracy() -> dict:
    cfg = ModelConfig.qwen2_5_0_5b()
    assert cfg.head_dim is not None
    block_size = 16
    kv_budget_mb = 256.0
    budget_bytes = int(kv_budget_mb * 1024 * 1024)

    # Bytes per block = 2 * num_layers * block_size * num_kv_heads * (elem_bytes * head_dim + scale_bytes)
    fp16_block_bytes = 2 * cfg.num_hidden_layers * block_size * cfg.num_key_value_heads * (2 * cfg.head_dim)
    int8_block_bytes = 2 * cfg.num_hidden_layers * block_size * cfg.num_key_value_heads * (1 * cfg.head_dim + 2)

    fp16_blocks = budget_bytes // fp16_block_bytes
    int8_blocks = budget_bytes // int8_block_bytes

    rng = random.Random(42)
    seq_lengths = [
        rng.randint(40, 140) if rng.random() < 0.75 else rng.randint(320, 768)
        for _ in range(300)
    ]

    def _admit_max(total_blocks: int) -> int:
        bm = BlockManager(num_blocks=total_blocks, block_size=block_size, enable_prefix_caching=False)
        admitted = 0
        for idx, slen in enumerate(seq_lengths):
            toks = [100 + idx * 1000 + t for t in range(slen)]
            if not bm.can_allocate_sequence(toks):
                break
            bm.allocate_sequence(f"cap_{idx}", toks)
            bm.prepare_slots(f"cap_{idx}", toks, slen)
            admitted += 1
        return admitted

    conc_fp16 = _admit_max(fp16_blocks)
    conc_int8 = _admit_max(int8_blocks)

    # Accuracy check: compare step-by-step logits of FP16 KV vs INT8 KV across 32 decode steps
    acc_cfg = ModelConfig(
        vocab_size=2048,
        hidden_size=256,
        intermediate_size=768,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=512,
        tie_word_embeddings=True,
    )
    model = DecoderCausalLM.from_random(acc_cfg, device="cuda", dtype=torch.float16, seed=7)
    prompt = [10 + (i % 50) for i in range(64)]

    pool_fp16 = PagedKVCachePool(acc_cfg, num_blocks=16, block_size=16, device="cuda", dtype=torch.float16, kv_quant="none")
    pool_int8 = PagedKVCachePool(acc_cfg, num_blocks=16, block_size=16, device="cuda", dtype=torch.float16, kv_quant="int8")

    # Prefill both on exact same prompt tokens
    bm_fp = BlockManager(num_blocks=16, block_size=16, enable_prefix_caching=False)
    bm_i8 = BlockManager(num_blocks=16, block_size=16, enable_prefix_caching=False)
    bm_fp.allocate_sequence("s", prompt)
    bm_i8.allocate_sequence("s", prompt)
    slots_fp = bm_fp.prepare_slots("s", prompt, len(prompt))
    slots_i8 = bm_i8.prepare_slots("s", prompt, len(prompt))

    inp = torch.tensor(prompt, device="cuda", dtype=torch.long)
    pos = torch.arange(len(prompt), device="cuda", dtype=torch.long)
    meta_fp = PagedBatchMetadata(
        slot_mapping=torch.tensor(slots_fp, device="cuda", dtype=torch.long),
        sample_indices=torch.tensor([len(prompt) - 1], device="cuda", dtype=torch.long),
        prefill_q_lens=[len(prompt)],
        prefill_kv_lens=[len(prompt)],
        prefill_block_tables=torch.tensor([bm_fp.get_block_ids("s")], device="cuda", dtype=torch.long),
        decode_block_tables=torch.empty((0, 0), device="cuda", dtype=torch.long),
        decode_context_lens=torch.empty((0,), device="cuda", dtype=torch.long),
    )
    meta_i8 = PagedBatchMetadata(
        slot_mapping=torch.tensor(slots_i8, device="cuda", dtype=torch.long),
        sample_indices=torch.tensor([len(prompt) - 1], device="cuda", dtype=torch.long),
        prefill_q_lens=[len(prompt)],
        prefill_kv_lens=[len(prompt)],
        prefill_block_tables=torch.tensor([bm_i8.get_block_ids("s")], device="cuda", dtype=torch.long),
        decode_block_tables=torch.empty((0, 0), device="cuda", dtype=torch.long),
        decode_context_lens=torch.empty((0,), device="cuda", dtype=torch.long),
    )

    l_fp = model.forward_paged(inp, pos, pool_fp16, meta_fp, use_triton=True)
    l_i8 = model.forward_paged(inp, pos, pool_int8, meta_i8, use_triton=True)

    cos_sims: list[float] = []
    kl_divs: list[float] = []
    token_matches = 0
    tokens_fp = list(prompt)
    tokens_i8 = list(prompt)
    steps = 32

    for step in range(steps):
        cos = F.cosine_similarity(l_fp.float(), l_i8.float(), dim=-1).item()
        p_fp = F.softmax(l_fp.float(), dim=-1).clamp_min(1e-9)
        p_i8 = F.softmax(l_i8.float(), dim=-1).clamp_min(1e-9)
        kl = float((p_fp * (p_fp.log() - p_i8.log())).sum().item())
        cos_sims.append(cos)
        kl_divs.append(kl)

        tok_fp = int(l_fp[0].argmax().item())
        tok_i8 = int(l_i8[0].argmax().item())
        if tok_fp == tok_i8:
            token_matches += 1

        tokens_fp.append(tok_fp)
        tokens_i8.append(tok_fp)  # teacher-force same prefix to measure per-step KV drift cleanly
        s_fp = bm_fp.prepare_slots("s", tokens_fp, 1)
        s_i8 = bm_i8.prepare_slots("s", tokens_i8, 1)
        cur_len = len(tokens_fp)

        d_inp = torch.tensor([tok_fp], device="cuda", dtype=torch.long)
        d_pos = torch.tensor([cur_len - 1], device="cuda", dtype=torch.long)
        m_fp = PagedBatchMetadata(
            slot_mapping=torch.tensor(s_fp, device="cuda", dtype=torch.long),
            sample_indices=torch.tensor([0], device="cuda", dtype=torch.long),
            prefill_q_lens=[],
            prefill_kv_lens=[],
            prefill_block_tables=torch.empty((0, 0), device="cuda", dtype=torch.long),
            decode_block_tables=torch.tensor([bm_fp.get_block_ids("s")], device="cuda", dtype=torch.long),
            decode_context_lens=torch.tensor([cur_len], device="cuda", dtype=torch.long),
        )
        m_i8 = PagedBatchMetadata(
            slot_mapping=torch.tensor(s_i8, device="cuda", dtype=torch.long),
            sample_indices=torch.tensor([0], device="cuda", dtype=torch.long),
            prefill_q_lens=[],
            prefill_kv_lens=[],
            prefill_block_tables=torch.empty((0, 0), device="cuda", dtype=torch.long),
            decode_block_tables=torch.tensor([bm_i8.get_block_ids("s")], device="cuda", dtype=torch.long),
            decode_context_lens=torch.tensor([cur_len], device="cuda", dtype=torch.long),
        )
        l_fp = model.forward_paged(d_inp, d_pos, pool_fp16, m_fp, use_triton=True)
        l_i8 = model.forward_paged(d_inp, d_pos, pool_int8, m_i8, use_triton=True)

    summary = {
        "kv_budget_mb": kv_budget_mb,
        "fp16_bytes_per_token": fp16_block_bytes // block_size,
        "int8_bytes_per_token": int8_block_bytes // block_size,
        "memory_reduction_pct": round((1.0 - int8_block_bytes / fp16_block_bytes) * 100.0, 2),
        "fp16_max_concurrent_seqs": conc_fp16,
        "int8_max_concurrent_seqs": conc_int8,
        "concurrency_multiplier": round(conc_int8 / conc_fp16, 2),
        "mean_logit_cosine_similarity": round(sum(cos_sims) / len(cos_sims), 6),
        "mean_kl_divergence": round(sum(kl_divs) / len(kl_divs), 6),
        "greedy_token_agreement_pct": round((token_matches / steps) * 100.0, 2),
    }
    print("[INT8 KV Summary]", json.dumps(summary, indent=2), flush=True)
    return summary


def plot_results(payload: dict, out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(1, 3, figsize=(16.2, 4.8), dpi=180)

    fd = payload["flash_decoding"]
    # Panel 1: B=1 scaling across ctx_len (512, 1024, 2048, 4096)
    b1 = [r for r in fd if r["batch_size"] == 1]
    x1 = list(range(len(b1)))
    w = 0.25
    axes[0].bar([i - w for i in x1], [r["pytorch_fp16_ms"] for r in b1], width=w, color="#d95f02", label="PyTorch Gather (FP16)")
    axes[0].bar(x1, [r["triton_1stage_fp16_ms"] for r in b1], width=w, color="#7570b3", label="Triton 1-Stage (FP16)")
    bars_fd = axes[0].bar([i + w for i in x1], [r["triton_flashdecode_fp16_ms"] for r in b1], width=w, color="#1b9e77", label="Triton Split-K FlashDecode")
    axes[0].set_xticks(x1)
    axes[0].set_xticklabels([f"L={r['ctx_len']}\n(K={r['num_splits']})" for r in b1], fontsize=8.5)
    axes[0].set_xlabel("Context Length (Batch=1)")
    axes[0].set_ylabel("Decode Attention Latency (ms)")
    axes[0].set_title("Low-Batch Long-Context: Split-K FlashDecoding")
    for bar, r in zip(bars_fd, b1):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + max(x["pytorch_fp16_ms"] for x in b1) * 0.02,
            f"{r['splitk_vs_1stage_speedup']:.2f}x",
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
            color="#1b9e77",
        )
    axes[0].legend(fontsize=8.0)

    # Panel 2: L=2048 across batch sizes (B=1, 2, 4): FP16 vs INT8
    l2k = [r for r in fd if r["ctx_len"] == 2048]
    x2 = list(range(len(l2k)))
    w2 = 0.25
    axes[1].bar([i - w2 for i in x2], [r["triton_1stage_fp16_ms"] for r in l2k], width=w2, color="#7570b3", label="Triton 1-Stage FP16")
    axes[1].bar(x2, [r["triton_flashdecode_fp16_ms"] for r in l2k], width=w2, color="#1b9e77", label="FlashDecode FP16")
    axes[1].bar([i + w2 for i in x2], [r["triton_flashdecode_int8_ms"] for r in l2k], width=w2, color="#e7298a", label="FlashDecode + INT8 KV")
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels([f"B={r['batch_size']}\n(K={r['num_splits']})" for r in l2k])
    axes[1].set_xlabel("Batch Size (Context=2048)")
    axes[1].set_ylabel("Decode Attention Latency (ms)")
    axes[1].set_title("FlashDecoding FP16 vs INT8 Register Dequant")
    axes[1].legend(fontsize=8.0)

    # Panel 3: KV Memory Footprint & Sustainable Concurrency (FP16 vs INT8)
    i8 = payload["int8_kv_summary"]
    labels = ["FP16 KV Cache", "INT8 KV Cache\n(Per-Token Scale)"]
    concs = [i8["fp16_max_concurrent_seqs"], i8["int8_max_concurrent_seqs"]]
    bars3 = axes[2].bar(labels, concs, color=["#386cb0", "#e7298a"], width=0.5, edgecolor="#222222", linewidth=0.7)
    axes[2].set_ylim(0, max(concs) * 1.22)
    axes[2].set_ylabel("Max Concurrent Sequences (256 MB Budget)")
    axes[2].set_title(
        f"INT8 KV Capacity ({i8['memory_reduction_pct']:.1f}% Memory Saved,\n"
        f"Cosine Sim={i8['mean_logit_cosine_similarity']:.5f})"
    )
    for bar, val in zip(bars3, concs):
        axes[2].text(
            bar.get_x() + bar.get_width() / 2.0,
            val + max(concs) * 0.02,
            f"{val} seqs",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark INT8 KV quantization and Split-K FlashDecoding.")
    parser.add_argument("--plot-only", action="store_true", help="Render PNG from existing JSON.")
    args = parser.parse_args()

    out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "int8_flash_decode_benchmark.json"
    png_path = out_dir / "int8_flash_decode.png"

    if not args.plot_only:
        payload = {
            "hardware": torch.cuda.get_device_name(0),
            "torch_version": torch.__version__,
            "flash_decoding": benchmark_flash_decoding_splitk(),
            "int8_kv_summary": benchmark_int8_capacity_and_accuracy(),
        }
        json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Saved JSON -> {json_path}", flush=True)
    else:
        payload = json.loads(json_path.read_text(encoding="utf-8"))

    try:
        plot_results(payload, png_path)
        print(f"Saved PNG  -> {png_path}", flush=True)
    except ImportError:
        print("matplotlib not installed in current env; run `--plot-only` in an env with matplotlib.")


if __name__ == "__main__":
    main()
