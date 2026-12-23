from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

import torch

from lite_paged_infer.engine.paged_engine import PagedLLMEngine
from lite_paged_infer.engine.request import GenerationRequest, SamplingParams
from lite_paged_infer.model.awq import DEFAULT_AWQ_CALIB_TEXTS
from lite_paged_infer.model.hf_loader import load_hf_weights


def _build_prompts(model_dir: str, num_requests: int) -> tuple[list[list[int]], object]:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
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
        for _ in range(num_requests)
    ]
    return prompts, tok


def _run_mode(mode: str, model_dir: str, num_requests: int, max_new_tokens: int, draft_len: int) -> dict:
    prompts, tok = _build_prompts(model_dir, num_requests)
    warm_req = [GenerationRequest("warm", prompts[0][:32], SamplingParams(max_new_tokens=4, ignore_eos=True))]

    if mode == "fp16":
        model = load_hf_weights(model_dir, device="cuda", dtype=torch.float16)
        with PagedLLMEngine(
            model,
            num_blocks=256,
            block_size=16,
            max_num_seqs=num_requests,
            enable_prefix_caching=False,
            use_triton=True,
            use_cuda_graph=True,
        ) as eng_base:
            eng_base.generate(list(warm_req))
            eng_base.warmup_cuda_graphs()
            reqs_base = [
                GenerationRequest(f"base_{i}", list(prompts[i]), SamplingParams(max_new_tokens=max_new_tokens, ignore_eos=True))
                for i in range(num_requests)
            ]
            m_base = eng_base.generate(reqs_base)

        with PagedLLMEngine(
            model,
            num_blocks=256,
            block_size=16,
            max_num_seqs=num_requests,
            enable_prefix_caching=False,
            speculative_draft_tokens=draft_len,
            use_triton=True,
            use_cuda_graph=True,
        ) as eng_spec:
            eng_spec.generate(list(warm_req))
            eng_spec.warmup_cuda_graphs()
            eng_spec.speculative_drafted = 0
            eng_spec.speculative_accepted = 0
            reqs_spec = [
                GenerationRequest(f"spec_{i}", list(prompts[i]), SamplingParams(max_new_tokens=max_new_tokens, ignore_eos=True))
                for i in range(num_requests)
            ]
            m_spec = eng_spec.generate(reqs_spec)
            drafted, accepted = eng_spec.speculative_drafted, eng_spec.speculative_accepted

        exact_matches = sum(a.output_token_ids == b.output_token_ids for a, b in zip(reqs_base, reqs_spec))
        return {
            "hardware": torch.cuda.get_device_name(0),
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
                "exact_sequence_matches": f"{exact_matches}/{num_requests}",
                "speculative_drafted": drafted,
                "speculative_accepted": accepted,
                "acceptance_rate_pct": round(accepted / max(1, drafted) * 100.0, 2),
            },
        }

    model = load_hf_weights(model_dir, device="cuda", dtype=torch.float16)
    calib_tokens = (
        [tok.encode(t, add_special_tokens=False) for t in DEFAULT_AWQ_CALIB_TEXTS]
        if mode == "w4awq"
        else None
    )
    weight_quant = "int8" if mode == "w8a16" else "int4_awq"
    with PagedLLMEngine(
        model,
        num_blocks=256,
        block_size=16,
        max_num_seqs=num_requests,
        enable_prefix_caching=False,
        weight_quant=weight_quant,
        awq_group_size=32,
        awq_calibration_tokens=calib_tokens,
        speculative_draft_tokens=draft_len,
        use_triton=True,
        use_cuda_graph=True,
    ) as eng:
        eng.generate(list(warm_req))
        eng.warmup_cuda_graphs()
        eng.speculative_drafted = 0
        eng.speculative_accepted = 0
        reqs = [
            GenerationRequest(f"{mode}_{i}", list(prompts[i]), SamplingParams(max_new_tokens=max_new_tokens, ignore_eos=True))
            for i in range(num_requests)
        ]
        m = eng.generate(reqs)
        drafted, accepted = eng.speculative_drafted, eng.speculative_accepted

    return {
        "e2e_time_s": round(m.total_time_s, 4),
        "output_throughput_tok_s": round(m.output_throughput_tok_s, 2),
        "tpot_p50_ms": round(m.tpot_p50_ms, 2),
        "speculative_drafted": drafted,
        "speculative_accepted": accepted,
        "acceptance_rate_pct": round(accepted / max(1, drafted) * 100.0, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark lossless Prompt-Lookup speculative decoding on RAG/context-copying.")
    parser.add_argument("--model-dir", type=str, default="/root/models/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--num-requests", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--draft-len", type=int, default=5)
    parser.add_argument("--mode", type=str, default="all", choices=["all", "fp16", "w8a16", "w4awq"])
    args = parser.parse_args()

    if args.mode != "all":
        rec = _run_mode(args.mode, args.model_dir, args.num_requests, args.max_new_tokens, args.draft_len)
        print(f"__SPEC_JSON__:{json.dumps(rec)}", flush=True)
        return

    parts: dict[str, dict] = {}
    for mode in ("fp16", "w8a16", "w4awq"):
        cmd = [
            sys.executable,
            __file__,
            "--model-dir",
            args.model_dir,
            "--num-requests",
            str(args.num_requests),
            "--max-new-tokens",
            str(args.max_new_tokens),
            "--draft-len",
            str(args.draft_len),
            "--mode",
            mode,
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            print(proc.stdout)
            print(proc.stderr)
            raise RuntimeError(f"Speculative benchmark mode={mode} failed with code {proc.returncode}")
        line = next(
            (ln for ln in reversed(proc.stdout.splitlines()) if ln.startswith("__SPEC_JSON__:")),
            None,
        )
        if line is None:
            raise RuntimeError(f"Missing result line for mode={mode}:\n{proc.stdout}\n{proc.stderr}")
        parts[mode] = json.loads(line.split("__SPEC_JSON__:", 1)[1])

    base_tps = parts["fp16"]["fp16_base"]["output_throughput_tok_s"]
    parts["w8a16"]["speedup_vs_base"] = round(parts["w8a16"]["output_throughput_tok_s"] / base_tps, 2)
    parts["w4awq"]["speedup_vs_base"] = round(parts["w4awq"]["output_throughput_tok_s"] / base_tps, 2)

    payload = {
        "model": Path(args.model_dir).name,
        "hardware": parts["fp16"]["hardware"],
        "num_requests": args.num_requests,
        "max_new_tokens": args.max_new_tokens,
        "draft_len": args.draft_len,
        "fp16_base": parts["fp16"]["fp16_base"],
        "fp16_prompt_lookup": parts["fp16"]["fp16_prompt_lookup"],
        "w8a16_prompt_lookup": parts["w8a16"],
        "w4awq_prompt_lookup": parts["w4awq"],
    }
    out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "speculative_benchmark.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
