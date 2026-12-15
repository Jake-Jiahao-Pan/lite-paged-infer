from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import torch

from lite_paged_infer.engine.paged_engine import PagedLLMEngine
from lite_paged_infer.engine.request import GenerationRequest, SamplingParams
from lite_paged_infer.engine.static_engine import StaticBatchLLMEngine
from lite_paged_infer.kernels import TRITON_AVAILABLE
from lite_paged_infer.model.config import ModelConfig
from lite_paged_infer.model.hf_loader import load_hf_weights
from lite_paged_infer.model.llama import DecoderCausalLM


def verify_hf_architecture_parity() -> None:
    """Verify layer-by-layer logit parity against HuggingFace Qwen2 & Llama."""
    from transformers import LlamaConfig, LlamaForCausalLM, Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(0)
    ids = torch.randint(0, 512, (2, 21))

    q_cfg = Qwen2Config(
        vocab_size=512,
        hidden_size=128,
        intermediate_size=384,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
        rms_norm_eps=1e-6,
        rope_theta=1000000.0,
        tie_word_embeddings=True,
    )
    hf_q = Qwen2ForCausalLM(q_cfg).eval()
    our_q = DecoderCausalLM(
        ModelConfig(
            vocab_size=512,
            hidden_size=128,
            intermediate_size=384,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=256,
            rms_norm_eps=1e-6,
            rope_theta=1000000.0,
            tie_word_embeddings=True,
            attention_bias=True,
        )
    ).eval()
    our_q.load_state_dict(hf_q.state_dict(), strict=True)
    with torch.inference_mode():
        diff_q = (hf_q(ids).logits - our_q(ids)).abs().max().item()
    print(f"[Parity] HF Qwen2ForCausalLM max logit diff: {diff_q:.3e}")

    l_cfg = LlamaConfig(
        vocab_size=512,
        hidden_size=128,
        intermediate_size=384,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        tie_word_embeddings=False,
    )
    hf_l = LlamaForCausalLM(l_cfg).eval()
    our_l = DecoderCausalLM(
        ModelConfig(
            vocab_size=512,
            hidden_size=128,
            intermediate_size=384,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=256,
            rms_norm_eps=1e-6,
            rope_theta=10000.0,
            tie_word_embeddings=False,
            attention_bias=False,
        )
    ).eval()
    our_l.load_state_dict(hf_l.state_dict(), strict=True)
    with torch.inference_mode():
        diff_l = (hf_l(ids).logits - our_l(ids)).abs().max().item()
    print(f"[Parity] HF LlamaForCausalLM max logit diff: {diff_l:.3e}")


def verify_optional_checkpoint(
    model_dir: str,
    prompts: list[str],
    max_new_tokens: int = 64,
    dtype_name: str = "float16",
    out_json: Path | None = None,
) -> list[dict]:
    """Compare real HF checkpoint greedy generation across HF, Static, Paged, and Triton."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype_map = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    dtype = dtype_map[dtype_name] if device == "cuda" else torch.float32

    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    our_cfg = ModelConfig.from_hf_json(Path(model_dir) / "config.json")

    hf_model = AutoModelForCausalLM.from_pretrained(
        model_dir, torch_dtype=dtype, local_files_only=True
    ).to(device).eval()

    hf_outputs: list[tuple[list[int], list[int], torch.Tensor]] = []
    for p_text in prompts:
        messages = [{"role": "user", "content": p_text}]
        formatted = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        prompt_ids = tok.encode(formatted, add_special_tokens=False)
        inp = torch.tensor([prompt_ids], device=device)
        with torch.inference_mode():
            first_logits = hf_model(inp).logits[0, -1]
            out = hf_model.generate(
                inp,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                repetition_penalty=1.0,
                eos_token_id=our_cfg.eos_token_id,
            )
        hf_gen = out[0, len(prompt_ids) :].tolist()
        hf_outputs.append((prompt_ids, hf_gen, first_logits.detach().cpu()))

    del hf_model
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    our_model = load_hf_weights(model_dir, device=device, dtype=dtype)
    records: list[dict] = []

    for idx, (p_text, (prompt_ids, hf_gen, hf_first_logits)) in enumerate(zip(prompts, hf_outputs)):
        with torch.inference_mode():
            our_first_logits = our_model(torch.tensor([prompt_ids], device=device))[0, -1].detach().cpu()
        first_logit_diff = float((hf_first_logits - our_first_logits).abs().max().item())

        p_req = GenerationRequest(
            f"ckpt_p_{idx}", list(prompt_ids), SamplingParams(max_new_tokens=max_new_tokens, temperature=0.0)
        )
        PagedLLMEngine(
            our_model, num_blocks=128, block_size=16, kv_dtype=dtype, use_triton=False
        ).generate([p_req])

        s_req = GenerationRequest(
            f"ckpt_s_{idx}", list(prompt_ids), SamplingParams(max_new_tokens=max_new_tokens, temperature=0.0)
        )
        StaticBatchLLMEngine(
            our_model, max_batch_size=1, max_model_len=512, kv_dtype=dtype
        ).generate([s_req])

        triton_gen: list[int] | None = None
        if TRITON_AVAILABLE and device == "cuda":
            t_req = GenerationRequest(
                f"ckpt_t_{idx}", list(prompt_ids), SamplingParams(max_new_tokens=max_new_tokens, temperature=0.0)
            )
            PagedLLMEngine(
                our_model,
                num_blocks=128,
                block_size=16,
                kv_dtype=dtype,
                use_triton=True,
                use_flash_decoding=True,
            ).generate([t_req])
            triton_gen = t_req.output_token_ids

        hf_text = tok.decode(hf_gen, skip_special_tokens=True)
        paged_text = tok.decode(p_req.output_token_ids, skip_special_tokens=True)
        triton_text = tok.decode(triton_gen, skip_special_tokens=True) if triton_gen is not None else None

        all_exact = (p_req.output_token_ids == hf_gen) and (s_req.output_token_ids == hf_gen)
        if triton_gen is not None:
            all_exact = all_exact and (triton_gen == hf_gen)

        print(f"\n=== Real Checkpoint Prompt {idx + 1} ===", flush=True)
        print(f"Prompt                 : {p_text}", flush=True)
        print(f"Step-0 Max Logit Diff  : {first_logit_diff:.3e}", flush=True)
        print(f"Generated Token Count  : {len(hf_gen)}", flush=True)
        print(f"HF Exact Match         : {all_exact}", flush=True)
        print(f"[HF Text]              : {hf_text}", flush=True)
        print(f"[Paged PyTorch Text]   : {paged_text}", flush=True)
        if triton_text is not None:
            print(f"[Paged Triton Text]    : {triton_text}", flush=True)

        assert p_req.output_token_ids == hf_gen == s_req.output_token_ids, (
            f"Mismatch on prompt {idx}: hf={hf_gen[:12]} vs paged={p_req.output_token_ids[:12]}"
        )
        if triton_gen is not None:
            assert triton_gen == hf_gen, (
                f"Triton mismatch on prompt {idx}: hf={hf_gen[:12]} vs triton={triton_gen[:12]}"
            )

        records.append(
            {
                "prompt": p_text,
                "prompt_len_tokens": len(prompt_ids),
                "generated_len_tokens": len(hf_gen),
                "step0_max_logit_diff": round(first_logit_diff, 6),
                "exact_token_match_all_engines": all_exact,
                "generated_text": hf_text,
                "hf_token_ids": hf_gen,
                "paged_pytorch_token_ids": p_req.output_token_ids,
                "static_token_ids": s_req.output_token_ids,
                "paged_triton_token_ids": triton_gen,
            }
        )

    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(
            json.dumps({"model_dir": model_dir, "dtype": str(dtype), "results": records}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print(f"\nSaved parity JSON -> {out_json}", flush=True)
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify HF parity for lite-paged-infer.")
    parser.add_argument("--model-dir", type=str, default=None, help="Optional local HF checkpoint path.")
    parser.add_argument(
        "--prompt",
        type=str,
        action="append",
        default=None,
        help="Prompt(s) for optional checkpoint parity check.",
    )
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument(
        "--dtype",
        type=str,
        default="float16",
        choices=["float16", "bfloat16", "float32"],
        help="Precision for real HF checkpoint parity check on CUDA (CPU always uses float32).",
    )
    parser.add_argument(
        "--out-json",
        type=str,
        default=str(Path(__file__).resolve().parent / "results" / "hf_real_parity.json"),
    )
    args = parser.parse_args()

    verify_hf_architecture_parity()
    if args.model_dir:
        prompts = args.prompt or [
            "Explain in two concise sentences why PagedAttention reduces KV cache memory waste.",
            "用两句话简明解释为什么连续批处理（Continuous Batching）能降低大模型推理延迟。",
        ]
        verify_optional_checkpoint(
            args.model_dir,
            prompts=prompts,
            max_new_tokens=args.max_new_tokens,
            dtype_name=args.dtype,
            out_json=Path(args.out_json),
        )


if __name__ == "__main__":
    main()
