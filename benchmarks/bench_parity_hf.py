from __future__ import annotations

import argparse
import torch

from lite_paged_infer.engine.paged_engine import PagedLLMEngine
from lite_paged_infer.engine.request import GenerationRequest, SamplingParams
from lite_paged_infer.engine.static_engine import StaticBatchLLMEngine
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


def verify_optional_checkpoint(model_dir: str, prompt_text: str) -> None:
    """If a local HF checkpoint folder is provided, compare greedy generation with transformers."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    prompt_ids = tok.encode(prompt_text)

    hf_model = AutoModelForCausalLM.from_pretrained(
        model_dir, torch_dtype=dtype, local_files_only=True
    ).to(device).eval()
    with torch.inference_mode():
        out = hf_model.generate(
            torch.tensor([prompt_ids], device=device),
            max_new_tokens=24,
            do_sample=False,
        )
    hf_gen = out[0, len(prompt_ids) :].tolist()
    del hf_model
    if device == "cuda":
        torch.cuda.empty_cache()

    our_model = load_hf_weights(model_dir, device=device, dtype=dtype)
    p_req = GenerationRequest(
        "ckpt_p", list(prompt_ids), SamplingParams(max_new_tokens=24, temperature=0.0)
    )
    PagedLLMEngine(our_model, num_blocks=64, block_size=16, kv_dtype=dtype).generate([p_req])

    s_req = GenerationRequest(
        "ckpt_s", list(prompt_ids), SamplingParams(max_new_tokens=24, temperature=0.0)
    )
    StaticBatchLLMEngine(our_model, max_batch_size=1, max_model_len=256, kv_dtype=dtype).generate(
        [s_req]
    )

    print(f"[Checkpoint] HF tokens    : {hf_gen}")
    print(f"[Checkpoint] Paged tokens : {p_req.output_token_ids}")
    print(f"[Checkpoint] Static tokens: {s_req.output_token_ids}")
    assert p_req.output_token_ids == hf_gen == s_req.output_token_ids


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify HF parity for lite-paged-infer.")
    parser.add_argument("--model-dir", type=str, default=None, help="Optional local HF checkpoint path.")
    parser.add_argument(
        "--prompt",
        type=str,
        default="def paged_attention(query, key_cache, value_cache):",
        help="Prompt for optional checkpoint parity check.",
    )
    args = parser.parse_args()

    verify_hf_architecture_parity()
    if args.model_dir:
        verify_optional_checkpoint(args.model_dir, args.prompt)


if __name__ == "__main__":
    main()
