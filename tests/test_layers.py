import unittest

import torch

from lite_paged_infer.model.config import ModelConfig
from lite_paged_infer.model.layers import RMSNorm, RotaryEmbedding, apply_rotary_emb
from lite_paged_infer.model.llama import DecoderCausalLM


class TestModelLayers(unittest.TestCase):
    def test_rms_norm_matches_manual_fp32(self) -> None:
        torch.manual_seed(0)
        norm = RMSNorm(64, eps=1e-6).half()
        x = torch.randn(3, 12, 64, dtype=torch.float16)
        out = norm(x)

        x_f32 = x.float()
        expected = (
            norm.weight.float() * (x_f32 * torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + 1e-6))
        ).to(torch.float16)
        self.assertEqual(out.dtype, torch.float16)
        self.assertTrue(torch.allclose(out, expected, atol=1e-3, rtol=1e-3))

    def test_rotary_relative_position_invariance(self) -> None:
        torch.manual_seed(1)
        rope = RotaryEmbedding(head_dim=32, max_position_embeddings=128, base=10000.0)
        q = torch.randn(1, 2, 32)
        k = torch.randn(1, 2, 32)

        pos_a = torch.tensor([10])
        pos_b = torch.tensor([3])
        cos_a, sin_a = rope.get_cos_sin(pos_a)
        cos_b, sin_b = rope.get_cos_sin(pos_b)
        q_a, _ = apply_rotary_emb(q, k, cos_a, sin_a)
        _, k_b = apply_rotary_emb(q, k, cos_b, sin_b)
        dot_1 = (q_a * k_b).sum(dim=-1)

        pos_a2 = torch.tensor([57])
        pos_b2 = torch.tensor([50])
        cos_a2, sin_a2 = rope.get_cos_sin(pos_a2)
        cos_b2, sin_b2 = rope.get_cos_sin(pos_b2)
        q_a2, _ = apply_rotary_emb(q, k, cos_a2, sin_a2)
        _, k_b2 = apply_rotary_emb(q, k, cos_b2, sin_b2)
        dot_2 = (q_a2 * k_b2).sum(dim=-1)

        self.assertTrue(torch.allclose(dot_1, dot_2, atol=1e-5, rtol=1e-5))

    def test_hf_qwen2_and_llama_logit_parity(self) -> None:
        try:
            from transformers import LlamaConfig, LlamaForCausalLM, Qwen2Config, Qwen2ForCausalLM
        except ImportError:
            self.skipTest("transformers not installed")

        torch.manual_seed(42)
        input_ids = torch.randint(0, 512, (2, 17))

        # 1. Qwen2 parity (attention_bias=True, tied embeddings, rope_theta=1e6)
        qwen_hf_cfg = Qwen2Config(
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
        hf_qwen = Qwen2ForCausalLM(qwen_hf_cfg).eval()
        our_qwen_cfg = ModelConfig(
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
        our_qwen = DecoderCausalLM(our_qwen_cfg).eval()
        our_qwen.load_state_dict(hf_qwen.state_dict(), strict=True)

        with torch.inference_mode():
            hf_logits = hf_qwen(input_ids).logits
            our_logits = our_qwen(input_ids)
        max_diff_qwen = (hf_logits - our_logits).abs().max().item()
        self.assertLess(max_diff_qwen, 1e-5)

        # 2. Llama parity (attention_bias=False, untied embeddings)
        llama_hf_cfg = LlamaConfig(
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
        hf_llama = LlamaForCausalLM(llama_hf_cfg).eval()
        our_llama_cfg = ModelConfig(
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
        our_llama = DecoderCausalLM(our_llama_cfg).eval()
        our_llama.load_state_dict(hf_llama.state_dict(), strict=True)

        with torch.inference_mode():
            hf_logits_l = hf_llama(input_ids).logits
            our_logits_l = our_llama(input_ids)
        max_diff_llama = (hf_logits_l - our_logits_l).abs().max().item()
        self.assertLess(max_diff_llama, 1e-5)

    def test_hf_safetensors_meta_loader(self) -> None:
        import json
        import tempfile
        from pathlib import Path
        from safetensors.torch import save_file

        from lite_paged_infer.model.hf_loader import load_hf_weights

        cfg = ModelConfig(
            vocab_size=256,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=128,
            rms_norm_eps=1e-6,
            rope_theta=1000000.0,
            tie_word_embeddings=True,
            attention_bias=True,
        )
        ref = DecoderCausalLM.from_random(cfg, device="cpu", dtype=torch.bfloat16, seed=9)
        sd = {k: v.detach().cpu() for k, v in ref.state_dict().items() if k != "lm_head.weight"}

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            save_file(sd, str(p / "model.safetensors"))
            (p / "config.json").write_text(
                json.dumps(
                    {
                        "model_type": "qwen2",
                        "vocab_size": cfg.vocab_size,
                        "hidden_size": cfg.hidden_size,
                        "intermediate_size": cfg.intermediate_size,
                        "num_hidden_layers": cfg.num_hidden_layers,
                        "num_attention_heads": cfg.num_attention_heads,
                        "num_key_value_heads": cfg.num_key_value_heads,
                        "max_position_embeddings": cfg.max_position_embeddings,
                        "rms_norm_eps": cfg.rms_norm_eps,
                        "rope_theta": cfg.rope_theta,
                        "tie_word_embeddings": True,
                        "eos_token_id": cfg.eos_token_id,
                    }
                ),
                encoding="utf-8",
            )
            dev = "cuda" if torch.cuda.is_available() else "cpu"
            dt = torch.float16 if dev == "cuda" else torch.float32
            loaded = load_hf_weights(p, device=dev, dtype=dt)
            self.assertIs(loaded.lm_head.weight, loaded.model.embed_tokens.weight)
            self.assertEqual(loaded.model.rotary_emb.cos_cached.device.type, dev)

            ids = torch.tensor([[1, 5, 19, 42]], device=dev, dtype=torch.long)
            for p_ref in ref.parameters():
                p_ref.data = p_ref.data.to(device=dev, dtype=dt)
            ref.model.rotary_emb = RotaryEmbedding(
                head_dim=cfg.head_dim,
                max_position_embeddings=cfg.max_position_embeddings,
                base=cfg.rope_theta,
            ).to(device=dev)
            if cfg.tie_word_embeddings:
                ref.lm_head.weight = ref.model.embed_tokens.weight
            with torch.inference_mode():
                diff = (loaded(ids) - ref(ids)).abs().max().item()
            self.assertEqual(diff, 0.0)


if __name__ == "__main__":
    unittest.main()
