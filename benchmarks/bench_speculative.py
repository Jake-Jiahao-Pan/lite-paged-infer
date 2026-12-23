from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from lite_paged_infer.engine.paged_engine import PagedLLMEngine
from lite_paged_infer.engine.request import GenerationRequest, SamplingParams
from lite_paged_infer.model.awq import DEFAULT_AWQ_CALIB_TEXTS
from lite_paged_infer.model.hf_loader import load_hf_weights


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark lossless Prompt-Lookup speculative decoding on RAG/context-copying.")
    parser.add_argument("--model-dir", type=str, default="/root/models/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--num-requests", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--draft-len", type=int, default=5)
    args = parser.parse_args()

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    doc = (
        "In PagedLLMEngine, the ContinuousBatchScheduler coordinates chunked prefill and iteration-level "
        "decode steps across multiple concurrent sequences using BlockManager physical block pools. "
        "Key methods include prepare_slots(), sync_prefix_hashes(), triton_paged_prefill_attention(), "
        "triton_paged_decode_attention(), triton_w8a16_linear(), and triton_fused_qkv_rope_and_kv_write(). "
        "When reproducing exact API names, configuration keys, and code symbols: ContinuousBatchScheduler, "
        "PagedBatchMetadata, BlockManager.prepare_slots, triton_w8a16_linear, triton_paged_prefill_attention."
    )
    prompts = [
        tok.encode(
            tok.apply_chat_template(
                [{"role": "user", "content": f"Repeat the exact paragraph word-for-word without changing any symbol:\n\n{doc}"}],
                tokenize=False,
                add_generation_prompt=True,
            ),
            add_special_tokens=False,
        )
        for _ in range(args.num_requests)
    ]

    model_fp16 = load_hf_weights(args.model_dir, device="cuda", dtype=torch.float16)
    warm_req = [GenerationRequest("warm", prompts[0][:32], SamplingParams(max_new_tokens=4, ignore_eos=True))]

    eng_base = PagedLLMEngine(
        model_fp16,
        num_blocks=256,
        block_size=16,
        max_num_seqs=args.num_requests,
        enable_prefix_caching=False,
        use_triton=True,
        use_cuda_graph=True,
    )
    eng_base.generate(warm_req)
    eng_base.warmup_cuda_graphs()
    reqs_base = [
        GenerationRequest(f"base_{i}", list(prompts[i]), SamplingParams(max_new_tokens=args.max_new_tokens, ignore_eos=True))
        for i in range(args.num_requests)
    ]
    m_base = eng_base.generate(reqs_base)

    eng_spec = PagedLLMEngine(
        model_fp16,
        num_blocks=256,
        block_size=16,
        max_num_seqs=args.num_requests,
        enable_prefix_caching=False,
        speculative_draft_tokens=args.draft_len,
        use_triton=True,
        use_cuda_graph=True,
    )
    eng_spec.generate(list(warm_req))
    eng_spec.warmup_cuda_graphs()
    eng_spec.speculative_drafted = 0
    eng_spec.speculative_accepted = 0
    reqs_spec = [
        GenerationRequest(f"spec_{i}", list(prompts[i]), SamplingParams(max_new_tokens=args.max_new_tokens, ignore_eos=True))
        for i in range(args.num_requests)
    ]
    m_spec = eng_spec.generate(reqs_spec)
    exact_matches = sum(a.output_token_ids == b.output_token_ids for a, b in zip(reqs_base, reqs_spec))

    # Also test W8A16 + PromptLookup Speculative
    model_w8 = load_hf_weights(args.model_dir, device="cuda", dtype=torch.float16)
    eng_w8_spec = PagedLLMEngine(
        model_w8,
        num_blocks=256,
        block_size=16,
        max_num_seqs=args.num_requests,
        enable_prefix_caching=False,
        weight_quant="int8",
        speculative_draft_tokens=args.draft_len,
        use_triton=True,
        use_cuda_graph=True,
    )
    eng_w8_spec.generate(list(warm_req))
    eng_w8_spec.warmup_cuda_graphs()
    eng_w8_spec.speculative_drafted = 0
    eng_w8_spec.speculative_accepted = 0
    reqs_w8_spec = [
        GenerationRequest(f"w8spec_{i}", list(prompts[i]), SamplingParams(max_new_tokens=args.max_new_tokens, ignore_eos=True))
        for i in range(args.num_requests)
    ]
    m_w8_spec = eng_w8_spec.generate(reqs_w8_spec)
    fp16_drafted, fp16_accepted = eng_spec.speculative_drafted, eng_spec.speculative_accepted
    w8_drafted, w8_accepted = eng_w8_spec.speculative_drafted, eng_w8_spec.speculative_accepted

    # Also test W4-AWQ + PromptLookup Speculative
    del eng_w8_spec, model_w8, eng_base, eng_spec, model_fp16
    torch.cuda.empty_cache()
    model_w4 = load_hf_weights(args.model_dir, device="cuda", dtype=torch.float16)
    calib_tokens = [tok.encode(t, add_special_tokens=False) for t in DEFAULT_AWQ_CALIB_TEXTS]
    eng_w4_spec = PagedLLMEngine(
        model_w4,
        num_blocks=256,
        block_size=16,
        max_num_seqs=args.num_requests,
        enable_prefix_caching=False,
        weight_quant="int4_awq",
        awq_group_size=32,
        awq_calibration_tokens=calib_tokens,
        speculative_draft_tokens=args.draft_len,
        use_triton=True,
        use_cuda_graph=True,
    )
    eng_w4_spec.generate(list(warm_req))
    eng_w4_spec.warmup_cuda_graphs()
    eng_w4_spec.speculative_drafted = 0
    eng_w4_spec.speculative_accepted = 0
    reqs_w4_spec = [
        GenerationRequest(f"w4spec_{i}", list(prompts[i]), SamplingParams(max_new_tokens=args.max_new_tokens, ignore_eos=True))
        for i in range(args.num_requests)
    ]
    m_w4_spec = eng_w4_spec.generate(reqs_w4_spec)

    payload = {
        "model": Path(args.model_dir).name,
        "hardware": torch.cuda.get_device_name(0),
        "num_requests": args.num_requests,
        "max_new_tokens": args.max_new_tokens,
        "draft_len": args.draft_len,
        "fp16_base": {
            "e2e_time_s": round(m_base.total_time_s, 4),
            "output_throughput_tok_s": round(m_base.output_throughput_tok_s, 2),
            "tpot_p50_ms": round(m_base.tpot_p50_ms, 2),
        },
        "fp16_prompt_lookup": {
            "e2e_time_s": round(m_spec.total_time_s, 4),
            "output_throughput_tok_s": round(m_spec.output_throughput_tok_s, 2),
            "tpot_p50_ms": round(m_spec.tpot_p50_ms, 2),
            "speedup_vs_base": round(m_spec.output_throughput_tok_s / m_base.output_throughput_tok_s, 2),
            "exact_sequence_matches": f"{exact_matches}/{args.num_requests}",
            "speculative_drafted": fp16_drafted,
            "speculative_accepted": fp16_accepted,
            "acceptance_rate_pct": round(fp16_accepted / max(1, fp16_drafted) * 100.0, 2),
        },
        "w8a16_prompt_lookup": {
            "e2e_time_s": round(m_w8_spec.total_time_s, 4),
            "output_throughput_tok_s": round(m_w8_spec.output_throughput_tok_s, 2),
            "tpot_p50_ms": round(m_w8_spec.tpot_p50_ms, 2),
            "speedup_vs_base": round(m_w8_spec.output_throughput_tok_s / m_base.output_throughput_tok_s, 2),
            "speculative_drafted": w8_drafted,
            "speculative_accepted": w8_accepted,
            "acceptance_rate_pct": round(w8_accepted / max(1, w8_drafted) * 100.0, 2),
        },
        "w4awq_prompt_lookup": {
            "e2e_time_s": round(m_w4_spec.total_time_s, 4),
            "output_throughput_tok_s": round(m_w4_spec.output_throughput_tok_s, 2),
            "tpot_p50_ms": round(m_w4_spec.tpot_p50_ms, 2),
            "speedup_vs_base": round(m_w4_spec.output_throughput_tok_s / m_base.output_throughput_tok_s, 2),
            "speculative_drafted": eng_w4_spec.speculative_drafted,
            "speculative_accepted": eng_w4_spec.speculative_accepted,
            "acceptance_rate_pct": round(eng_w4_spec.speculative_accepted / max(1, eng_w4_spec.speculative_drafted) * 100.0, 2),
        },
    }
    out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "speculative_benchmark.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
