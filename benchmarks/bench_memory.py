from __future__ import annotations

import json
import math
from pathlib import Path
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from lite_paged_infer.kv_cache.block_manager import BlockManager
from lite_paged_infer.model.config import ModelConfig


def _bytes_per_token_kv(config: ModelConfig, dtype_bytes: int = 2) -> int:
    assert config.head_dim is not None
    return 2 * config.num_hidden_layers * config.num_key_value_heads * config.head_dim * dtype_bytes


def measure_memory_ablation(
    config: ModelConfig,
    max_model_len: int = 1024,
    kv_budget_mb: float = 256.0,
    num_requests: int = 64,
    seed: int = 42,
) -> dict:
    """Measure KV memory efficiency, internal fragmentation, and sustainable concurrency."""
    rng = random.Random(seed)
    # Skewed sequence lengths (prompt + output), realistic distribution up to 768 tokens.
    seq_lengths = [
        rng.randint(40, 140) if rng.random() < 0.75 else rng.randint(320, 768)
        for _ in range(num_requests)
    ]

    bpt = _bytes_per_token_kv(config, dtype_bytes=2)
    kv_budget_bytes = int(kv_budget_mb * 1024 * 1024)
    total_token_slots_budget = kv_budget_bytes // bpt

    # 1. Static Pre-allocation baseline (reserves max_model_len per sequence)
    static_reserved_per_seq = max_model_len
    static_max_conc = max(1, total_token_slots_budget // static_reserved_per_seq)
    static_useful = sum(seq_lengths[:static_max_conc])
    static_reserved = static_max_conc * static_reserved_per_seq
    static_util = static_useful / static_reserved

    # 2. Paged KV Cache across block sizes (4, 8, 16, 32)
    block_size_results = []
    for bs in (4, 8, 16, 32):
        total_blocks = total_token_slots_budget // bs
        bm = BlockManager(num_blocks=total_blocks, block_size=bs, enable_prefix_caching=False)

        admitted = 0
        useful_tokens = 0
        allocated_blocks = 0
        for idx, slen in enumerate(seq_lengths):
            toks = [100 + idx * 1000 + t for t in range(slen)]
            if not bm.can_allocate_sequence(toks):
                break
            bm.allocate_sequence(f"mem_{idx}", toks)
            bm.prepare_slots(f"mem_{idx}", toks, slen)
            admitted += 1
            useful_tokens += slen
            allocated_blocks += math.ceil(slen / bs)

        reserved_tokens = allocated_blocks * bs
        util = useful_tokens / reserved_tokens if reserved_tokens > 0 else 0.0
        waste_pct = (1.0 - util) * 100.0
        block_size_results.append(
            {
                "block_size": bs,
                "max_concurrent_seqs": admitted,
                "useful_tokens": useful_tokens,
                "allocated_token_slots": reserved_tokens,
                "utilization_pct": util * 100.0,
                "internal_fragmentation_pct": waste_pct,
            }
        )

    # 3. Paged (block_size=16) + Automatic Prefix Caching with shared 256-token system prompt
    bs = 16
    total_blocks = total_token_slots_budget // bs
    bm_apc = BlockManager(num_blocks=total_blocks, block_size=bs, enable_prefix_caching=True)
    shared_sys = [777 + i for i in range(256)]
    apc_admitted = 0
    apc_logical_tokens = 0
    for idx in range(num_requests * 2):
        suffix_len = rng.randint(48, 160)
        toks = shared_sys + [50000 + idx * 500 + t for t in range(suffix_len)]
        if not bm_apc.can_allocate_sequence(toks):
            break
        bm_apc.allocate_sequence(f"apc_{idx}", toks)
        bm_apc.prepare_slots(f"apc_{idx}", toks, len(toks) - bm_apc.get_num_computed_tokens(f"apc_{idx}"))
        apc_admitted += 1
        apc_logical_tokens += len(toks)

    physical_used_slots = bm_apc.allocator.num_active_blocks * bs
    effective_ratio = (apc_logical_tokens / physical_used_slots) * 100.0 if physical_used_slots else 0.0

    return {
        "model": "Qwen2.5-0.5B (fp16 KV)",
        "kv_budget_mb": kv_budget_mb,
        "bytes_per_token_kv": bpt,
        "max_model_len_static": max_model_len,
        "static": {
            "max_concurrent_seqs": static_max_conc,
            "useful_tokens": static_useful,
            "reserved_token_slots": static_reserved,
            "utilization_pct": static_util * 100.0,
            "waste_pct": (1.0 - static_util) * 100.0,
        },
        "paged_by_block_size": block_size_results,
        "paged_prefix_cache_shared_256": {
            "block_size": bs,
            "max_concurrent_seqs": apc_admitted,
            "logical_tokens_served": apc_logical_tokens,
            "physical_token_slots_used": physical_used_slots,
            "effective_capacity_pct": effective_ratio,
        },
    }


def plot_memory_results(results: dict, out_path: Path) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=180)

    labels = ["Static\n(max_len=1024)"] + [
        f"Paged\n(bs={r['block_size']})" for r in results["paged_by_block_size"]
    ]
    utils = [results["static"]["utilization_pct"]] + [
        r["utilization_pct"] for r in results["paged_by_block_size"]
    ]
    colors = ["#d95f02"] + ["#1b9e77", "#2b8cbe", "#386cb0", "#7570b3"]

    bars1 = axes[0].bar(labels, utils, color=colors, width=0.58, edgecolor="#222222", linewidth=0.7)
    axes[0].set_ylim(0, 112)
    axes[0].set_ylabel("Effective KV Memory Utilization (%)")
    axes[0].set_title("KV Memory Utilization: Static vs Paged Block Size")
    for bar, val in zip(bars1, utils):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 2.0,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )

    conc_labels = labels + ["Paged + APC\n(bs=16, shared 256)"]
    concs = (
        [results["static"]["max_concurrent_seqs"]]
        + [r["max_concurrent_seqs"] for r in results["paged_by_block_size"]]
        + [results["paged_prefix_cache_shared_256"]["max_concurrent_seqs"]]
    )
    conc_colors = colors + ["#e7298a"]
    bars2 = axes[1].bar(
        conc_labels, concs, color=conc_colors, width=0.58, edgecolor="#222222", linewidth=0.7
    )
    axes[1].set_ylim(0, max(concs) * 1.18)
    axes[1].set_ylabel("Max Concurrent Requests")
    axes[1].set_title(f"Sustainable Concurrency under {results['kv_budget_mb']:.0f} MB KV Budget")
    for bar, val in zip(bars2, concs):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2.0,
            val + max(concs) * 0.02,
            f"{val}",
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
    out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = ModelConfig.qwen2_5_0_5b()
    results = measure_memory_ablation(cfg, max_model_len=1024, kv_budget_mb=256.0, num_requests=128)
    json_path = out_dir / "memory_benchmark.json"
    json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    png_path = out_dir / "memory_utilization.png"
    plot_memory_results(results, png_path)
    print(f"Saved memory benchmark JSON -> {json_path}")
    print(f"Saved memory chart PNG     -> {png_path}")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
