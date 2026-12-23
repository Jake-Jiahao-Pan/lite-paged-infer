from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from lite_paged_infer.engine.paged_engine import PagedLLMEngine
from lite_paged_infer.engine.request import GenerationRequest, SamplingParams
from lite_paged_infer.kernels import TRITON_AVAILABLE
from lite_paged_infer.kv_cache.block_manager import BlockManager
from lite_paged_infer.kv_cache.cache_pool import PagedBatchMetadata, PagedKVCachePool
from lite_paged_infer.model.awq import DEFAULT_AWQ_CALIB_TEXTS
from lite_paged_infer.model.hf_loader import load_hf_weights


_FALLBACK_TEXTS = [
    (
        "Large language model serving systems face two distinct bottlenecks across prefill and decode. "
        "During prefill, all prompt tokens are processed in parallel through dense matrix multiplications, "
        "which effectively saturates GPU tensor cores. During autoregressive decoding, however, each request "
        "generates only one token per step while loading the full model weights and all historical key-value "
        "cache tensors from high-bandwidth memory. Consequently, decode latency is strictly memory-bandwidth "
        "and capacity bound, making KV cache compression and paged memory allocation critical for concurrency."
    ),
    (
        "操作系统中的虚拟内存分页将逻辑连续的地址空间映射到物理离散的页框上，从而消除外部碎片并把内部碎片控制在最后一页以内。"
        "PagedAttention 将这一思想引入大模型推理引擎：每个请求的 KV Cache 按固定块大小切分并通过页表动态映射，"
        "结合自动前缀缓存（Automatic Prefix Caching）的链式哈希机制，可以在不发生显存拷贝的前提下共享系统提示词，"
        "再配合 Split-K FlashDecoding 在低并发长上下文场景下充分调度流处理器。"
    ),
]


def _load_wikitext2_tokens(
    tokenizer, target_tokens: int = 2560, local_parquet: str = "/root/wikitext2_test.parquet"
) -> tuple[str, list[int]]:
    if Path(local_parquet).exists():
        try:
            from datasets import Dataset

            ds = Dataset.from_parquet(local_parquet)
            text = "\n".join(row["text"] for row in ds if row["text"].strip())
            ids = tokenizer.encode(text, add_special_tokens=False)
            if len(ids) >= target_tokens:
                return "wikitext-2-raw-v1 (test)", ids[:target_tokens]
        except Exception as exc:
            print(f"[Warn] Local parquet read failed ({exc}).", flush=True)

    try:
        from datasets import load_dataset

        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
        text = "\n".join(row["text"] for row in ds if row["text"].strip())
        ids = tokenizer.encode(text, add_special_tokens=False)
        if len(ids) >= target_tokens:
            return "wikitext-2-raw-v1 (test)", ids[:target_tokens]
    except Exception as exc:
        print(f"[Warn] WikiText-2 download failed ({exc}); using built-in bilingual corpus.", flush=True)

    joined = "\n\n".join(_FALLBACK_TEXTS * 12)
    ids = tokenizer.encode(joined, add_special_tokens=False)
    return "bilingual-tech-corpus", ids[:target_tokens]


@torch.inference_mode()
def _eval_single_mode_ppl(
    model,
    token_stream: list[int],
    seq_len: int,
    prefix_warmup: int,
    kv_quant: str,
    use_triton: bool,
) -> dict:
    num_seqs = len(token_stream) // seq_len
    nll_sum = 0.0
    n_tokens = 0
    logits_cache: list[torch.Tensor] = []

    for s_idx in range(num_seqs):
        seq = token_stream[s_idx * seq_len : (s_idx + 1) * seq_len]
        num_blocks = (seq_len + 15) // 16 + 4
        pool = PagedKVCachePool(
            model.config,
            num_blocks=num_blocks,
            block_size=16,
            device="cuda",
            dtype=torch.float16,
            kv_quant=kv_quant,
        )
        bm = BlockManager(num_blocks=num_blocks, block_size=16, enable_prefix_caching=False)
        bm.allocate_sequence("eval", seq)

        slots_p = bm.prepare_slots("eval", seq, prefix_warmup)
        inp_p = torch.tensor(seq[:prefix_warmup], device="cuda", dtype=torch.long)
        pos_p = torch.arange(prefix_warmup, device="cuda", dtype=torch.long)
        meta_p = PagedBatchMetadata(
            slot_mapping=torch.tensor(slots_p, device="cuda", dtype=torch.long),
            sample_indices=torch.tensor([prefix_warmup - 1], device="cuda", dtype=torch.long),
            prefill_q_lens=[prefix_warmup],
            prefill_kv_lens=[prefix_warmup],
            prefill_block_tables=torch.tensor([bm.get_block_ids("eval")], device="cuda", dtype=torch.long),
            decode_block_tables=torch.empty((0, 0), device="cuda", dtype=torch.long),
            decode_context_lens=torch.empty((0,), device="cuda", dtype=torch.long),
        )
        logits = model.forward_paged(inp_p, pos_p, pool, meta_p, use_triton=use_triton)

        for step in range(prefix_warmup, seq_len):
            target = seq[step]
            log_probs = F.log_softmax(logits[0].float(), dim=-1)
            nll_sum += float(-log_probs[target].item())
            n_tokens += 1
            if s_idx == 0:
                logits_cache.append(logits[0].detach().cpu())

            if step + 1 < seq_len:
                slots_d = bm.prepare_slots("eval", seq, 1)
                inp_d = torch.tensor([target], device="cuda", dtype=torch.long)
                pos_d = torch.tensor([step], device="cuda", dtype=torch.long)
                meta_d = PagedBatchMetadata(
                    slot_mapping=torch.tensor(slots_d, device="cuda", dtype=torch.long),
                    sample_indices=torch.tensor([0], device="cuda", dtype=torch.long),
                    prefill_q_lens=[],
                    prefill_kv_lens=[],
                    prefill_block_tables=torch.empty((0, 0), device="cuda", dtype=torch.long),
                    decode_block_tables=torch.tensor([bm.get_block_ids("eval")], device="cuda", dtype=torch.long),
                    decode_context_lens=torch.tensor([step + 1], device="cuda", dtype=torch.long),
                )
                logits = model.forward_paged(inp_d, pos_d, pool, meta_d, use_triton=use_triton)

    mean_nll = nll_sum / n_tokens
    return {
        "num_sequences": num_seqs,
        "evaluated_tokens": n_tokens,
        "mean_nll": round(mean_nll, 5),
        "perplexity": round(math.exp(mean_nll), 4),
        "kv_pool_mb_per_seq": round(pool.allocated_bytes() / (1024.0 * 1024.0), 4),
        "_seq0_logits": logits_cache,
    }


@torch.inference_mode()
def evaluate_autoregressive_ppl(
    model,
    token_stream: list[int],
    model_dir: str,
    tokenizer,
    seq_len: int = 256,
    prefix_warmup: int = 32,
    use_triton: bool = True,
) -> dict:
    """Evaluate teacher-forced autoregressive PPL across FP16, INT8/INT8-Had KV, W8A16, and W4-AWQ."""
    num_seqs = len(token_stream) // seq_len
    if num_seqs == 0:
        raise ValueError("token_stream shorter than seq_len")

    results: dict[str, dict] = {}
    for kv_quant in ("none", "int8", "int8_had"):
        model.prepare_hadamard_o_proj(kv_quant == "int8_had")
        results[kv_quant] = _eval_single_mode_ppl(
            model, token_stream, seq_len, prefix_warmup, kv_quant, use_triton
        )

    # Evaluate W8A16 per-channel weight quantization (folded before quantization for INT8-Had)
    model.prepare_hadamard_o_proj(True)
    model.quantize_weights_int8()
    results["w8a16"] = _eval_single_mode_ppl(
        model, token_stream, seq_len, prefix_warmup, "none", use_triton
    )
    results["w8a16_had_kv"] = _eval_single_mode_ppl(
        model, token_stream, seq_len, prefix_warmup, "int8_had", use_triton
    )

    # Evaluate True-Folded AWQ W4A16 on a fresh FP16 copy using strictly disjoint calibration texts
    del model
    torch.cuda.empty_cache()
    model_awq = load_hf_weights(model_dir, device="cuda", dtype=torch.float16)
    calib_tokens = [tokenizer.encode(t, add_special_tokens=False) for t in DEFAULT_AWQ_CALIB_TEXTS]
    model_awq.quantize_weights_int4_awq(
        calibration_token_ids=calib_tokens, group_size=32, quantize_lm_head=True
    )
    results["w4_awq"] = _eval_single_mode_ppl(
        model_awq, token_stream, seq_len, prefix_warmup, "none", use_triton
    )
    del model_awq
    torch.cuda.empty_cache()

    def _dist_metrics(ref_logits: list[torch.Tensor], cand_logits: list[torch.Tensor]) -> tuple[float, float]:
        cos_s: list[float] = []
        kls: list[float] = []
        for l_fp, l_q in zip(ref_logits, cand_logits):
            cos_s.append(float(F.cosine_similarity(l_fp.float(), l_q.float(), dim=-1).item()))
            p_fp = F.softmax(l_fp.float(), dim=-1).clamp_min(1e-9)
            p_q = F.softmax(l_q.float(), dim=-1).clamp_min(1e-9)
            kls.append(float((p_fp * (p_fp.log() - p_q.log())).sum().item()))
        return round(sum(cos_s) / len(cos_s), 6), round(sum(kls) / len(kls), 6)

    i8_cos, i8_kl = _dist_metrics(results["none"]["_seq0_logits"], results["int8"]["_seq0_logits"])
    had_cos, had_kl = _dist_metrics(results["none"]["_seq0_logits"], results["int8_had"]["_seq0_logits"])
    w8_cos, w8_kl = _dist_metrics(results["none"]["_seq0_logits"], results["w8a16"]["_seq0_logits"])
    w8h_cos, w8h_kl = _dist_metrics(results["none"]["_seq0_logits"], results["w8a16_had_kv"]["_seq0_logits"])
    w4_cos, w4_kl = _dist_metrics(results["none"]["_seq0_logits"], results["w4_awq"]["_seq0_logits"])

    for k in ("none", "int8", "int8_had", "w8a16", "w8a16_had_kv", "w4_awq"):
        results[k].pop("_seq0_logits")

    return {
        "fp16_kv": results["none"],
        "int8_kv": results["int8"],
        "int8_had_kv": results["int8_had"],
        "w8a16": results["w8a16"],
        "w8a16_had_kv": results["w8a16_had_kv"],
        "w4_awq": results["w4_awq"],
        "ppl_delta": round(results["int8"]["perplexity"] - results["none"]["perplexity"], 4),
        "ppl_relative_change_pct": round(
            (results["int8"]["perplexity"] / results["none"]["perplexity"] - 1.0) * 100.0, 3
        ),
        "mean_logit_cosine_similarity": i8_cos,
        "mean_kl_divergence": i8_kl,
        "had_ppl_delta": round(results["int8_had"]["perplexity"] - results["none"]["perplexity"], 4),
        "had_ppl_relative_change_pct": round(
            (results["int8_had"]["perplexity"] / results["none"]["perplexity"] - 1.0) * 100.0, 3
        ),
        "had_mean_logit_cosine_similarity": had_cos,
        "had_mean_kl_divergence": had_kl,
        "w8a16_ppl_delta": round(results["w8a16"]["perplexity"] - results["none"]["perplexity"], 4),
        "w8a16_ppl_relative_change_pct": round(
            (results["w8a16"]["perplexity"] / results["none"]["perplexity"] - 1.0) * 100.0, 3
        ),
        "w8a16_mean_logit_cosine_similarity": w8_cos,
        "w8a16_mean_kl_divergence": w8_kl,
        "w8kv8had_ppl_delta": round(results["w8a16_had_kv"]["perplexity"] - results["none"]["perplexity"], 4),
        "w8kv8had_ppl_relative_change_pct": round(
            (results["w8a16_had_kv"]["perplexity"] / results["none"]["perplexity"] - 1.0) * 100.0, 3
        ),
        "w8kv8had_mean_logit_cosine_similarity": w8h_cos,
        "w8kv8had_mean_kl_divergence": w8h_kl,
        "w4awq_ppl_delta": round(results["w4_awq"]["perplexity"] - results["none"]["perplexity"], 4),
        "w4awq_ppl_relative_change_pct": round(
            (results["w4_awq"]["perplexity"] / results["none"]["perplexity"] - 1.0) * 100.0, 3
        ),
        "w4awq_mean_logit_cosine_similarity": w4_cos,
        "w4awq_mean_kl_divergence": w4_kl,
    }


def evaluate_100_step_generation(model, tokenizer, use_triton: bool = True) -> list[dict]:
    prompts = [
        "Explain how virtual memory paging in operating systems inspired PagedAttention for LLM inference:",
        "请详细解释在大模型自回归解码阶段，为什么使用 INT8 对称量化能够提升并发数量：",
    ]
    records: list[dict] = []
    for idx, p_text in enumerate(prompts):
        messages = [{"role": "user", "content": p_text}]
        formatted = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        prompt_ids = tokenizer.encode(formatted, add_special_tokens=False)

        req_fp16 = GenerationRequest(
            f"gen100_fp_{idx}",
            list(prompt_ids),
            SamplingParams(max_new_tokens=100, temperature=0.0, ignore_eos=True),
        )
        m_fp = PagedLLMEngine(
            model,
            num_blocks=64,
            block_size=16,
            kv_dtype=torch.float16,
            kv_quant="none",
            use_triton=use_triton,
            use_flash_decoding=True,
        ).generate([req_fp16])

        req_int8 = GenerationRequest(
            f"gen100_i8_{idx}",
            list(prompt_ids),
            SamplingParams(max_new_tokens=100, temperature=0.0, ignore_eos=True),
        )
        m_i8 = PagedLLMEngine(
            model,
            num_blocks=64,
            block_size=16,
            kv_dtype=torch.float16,
            kv_quant="int8",
            use_triton=use_triton,
            use_flash_decoding=True,
        ).generate([req_int8])

        req_had = GenerationRequest(
            f"gen100_had_{idx}",
            list(prompt_ids),
            SamplingParams(max_new_tokens=100, temperature=0.0, ignore_eos=True),
        )
        m_had = PagedLLMEngine(
            model,
            num_blocks=64,
            block_size=16,
            kv_dtype=torch.float16,
            kv_quant="int8_had",
            use_triton=use_triton,
            use_flash_decoding=True,
        ).generate([req_had])

        matches = sum(a == b for a, b in zip(req_fp16.output_token_ids, req_int8.output_token_ids))
        first_diff = next(
            (i for i, (a, b) in enumerate(zip(req_fp16.output_token_ids, req_int8.output_token_ids)) if a != b),
            None,
        )
        had_matches = sum(a == b for a, b in zip(req_fp16.output_token_ids, req_had.output_token_ids))
        had_first_diff = next(
            (i for i, (a, b) in enumerate(zip(req_fp16.output_token_ids, req_had.output_token_ids)) if a != b),
            None,
        )
        text_fp16 = tokenizer.decode(req_fp16.output_token_ids, skip_special_tokens=True)
        text_int8 = tokenizer.decode(req_int8.output_token_ids, skip_special_tokens=True)
        text_had = tokenizer.decode(req_had.output_token_ids, skip_special_tokens=True)

        print(f"\n=== 100-Step Real Generation Prompt {idx + 1} ===", flush=True)
        print(f"INT8 Token Agreement     : {matches}/100 (first_diff={first_diff})", flush=True)
        print(f"INT8-Had Token Agreement : {had_matches}/100 (first_diff={had_first_diff})", flush=True)
        print(
            f"KV Pool MB (FP16/I8/Had) : {m_fp.kv_pool_allocated_mb:.2f} / {m_i8.kv_pool_allocated_mb:.2f} / {m_had.kv_pool_allocated_mb:.2f} MB",
            flush=True,
        )

        records.append(
            {
                "prompt": p_text,
                "steps": 100,
                "exact_token_matches": matches,
                "first_divergent_step": first_diff,
                "had_exact_token_matches": had_matches,
                "had_first_divergent_step": had_first_diff,
                "fp16_kv_pool_mb": round(m_fp.kv_pool_allocated_mb, 2),
                "int8_kv_pool_mb": round(m_i8.kv_pool_allocated_mb, 2),
                "int8_had_kv_pool_mb": round(m_had.kv_pool_allocated_mb, 2),
                "fp16_text": text_fp16,
                "int8_text": text_int8,
                "int8_had_text": text_had,
            }
        )
    return records


def plot_real_eval(payload: dict, out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.8), dpi=180)

    ppl = payload["perplexity_eval"]
    fp_ppl = ppl["fp16_kv"]["perplexity"]
    i8_ppl = ppl["int8_kv"]["perplexity"]
    had_ppl = ppl["int8_had_kv"]["perplexity"]
    w8_ppl = ppl["w8a16"]["perplexity"]
    w8h_ppl = ppl["w8a16_had_kv"]["perplexity"]
    w4_ppl = ppl["w4_awq"]["perplexity"]

    ppls = [fp_ppl, w8_ppl, had_ppl, w8h_ppl, w4_ppl, i8_ppl]
    bars1 = axes[0].bar(
        [
            "FP16\n(Base)",
            "W8A16\n(INT8 Wt)",
            "INT8-Had\n(KV)",
            "W8A16+\nINT8-Had",
            "W4-AWQ\n(INT4 Wt)",
            "INT8\n(KV)",
        ],
        ppls,
        color=["#386cb0", "#e6ab02", "#1b9e77", "#66a61e", "#984ea3", "#e7298a"],
        width=0.58,
        edgecolor="#222222",
        linewidth=0.7,
    )
    axes[0].set_ylim(0, max(ppls) * 1.25)
    axes[0].tick_params(axis="x", labelsize=8)
    axes[0].set_ylabel("Autoregressive Perplexity (Lower is Better)")
    axes[0].set_title(
        f"Real Qwen2.5-0.5B-Instruct ({payload['dataset']})\n"
        f"W8={ppl['w8a16_ppl_delta']:+.2f} | Had={ppl['had_ppl_delta']:+.2f} | "
        f"W4-AWQ={ppl['w4awq_ppl_delta']:+.2f} | INT8={ppl['ppl_delta']:+.2f}"
    )
    for bar, val in zip(bars1, ppls):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2.0,
            val + max(ppls) * 0.02,
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )

    gens = payload["generation_100_steps"]
    fp_mb = gens[0]["fp16_kv_pool_mb"]
    i8_mb = gens[0]["int8_kv_pool_mb"]
    had_mb = gens[0]["int8_had_kv_pool_mb"]
    mbs = [fp_mb, i8_mb, had_mb]
    bars2 = axes[1].bar(
        ["FP16 Pool", "INT8 Pool", "INT8-Had Pool"],
        mbs,
        color=["#386cb0", "#66a61e", "#1b9e77"],
        width=0.52,
        edgecolor="#222222",
        linewidth=0.7,
    )
    axes[1].set_ylim(0, max(mbs) * 1.25)
    axes[1].set_ylabel("Allocated KV Cache Pool (64 blks, MB)")
    axes[1].set_title(
        f"64-Block KV Footprint & 100-Step Greedy Match\n"
        f"INT8 EN/ZH={gens[0]['exact_token_matches']}/{gens[1]['exact_token_matches']} | "
        f"INT8-Had EN/ZH={gens[0]['had_exact_token_matches']}/{gens[1]['had_exact_token_matches']}"
    )
    for bar, val in zip(bars2, mbs):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2.0,
            val + max(mbs) * 0.02,
            f"{val:.2f} MB",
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
    parser = argparse.ArgumentParser(description="Evaluate real HF checkpoint FP16 vs INT8 KV cache.")
    parser.add_argument("--model-dir", type=str, default="/root/models/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()

    out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "real_model_int8_eval.json"
    png_path = out_dir / "real_model_int8_ppl.png"

    if not args.plot_only:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
        model = load_hf_weights(args.model_dir, device="cuda", dtype=torch.float16)
        use_triton = TRITON_AVAILABLE

        dataset_name, token_stream = _load_wikitext2_tokens(tok, target_tokens=2048)
        gen_res = evaluate_100_step_generation(model, tok, use_triton=use_triton)
        ppl_res = evaluate_autoregressive_ppl(
            model,
            token_stream,
            model_dir=args.model_dir,
            tokenizer=tok,
            seq_len=256,
            prefix_warmup=32,
            use_triton=use_triton,
        )

        payload = {
            "model": Path(args.model_dir).name,
            "hardware": torch.cuda.get_device_name(0),
            "use_triton": use_triton,
            "dataset": dataset_name,
            "perplexity_eval": ppl_res,
            "generation_100_steps": gen_res,
        }
        json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nSaved JSON -> {json_path}", flush=True)
    else:
        payload = json.loads(json_path.read_text(encoding="utf-8"))

    try:
        plot_real_eval(payload, png_path)
        print(f"Saved PNG  -> {png_path}", flush=True)
    except ImportError:
        print("matplotlib not installed in current env; run `--plot-only` in an env with matplotlib.")


if __name__ == "__main__":
    main()
