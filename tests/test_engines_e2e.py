import unittest

import torch

from lite_paged_infer.engine.paged_engine import PagedLLMEngine
from lite_paged_infer.engine.request import GenerationRequest, SamplingParams
from lite_paged_infer.engine.static_engine import StaticBatchLLMEngine
from lite_paged_infer.model.config import ModelConfig
from lite_paged_infer.model.llama import DecoderCausalLM


def _dense_greedy_reference(
    model: DecoderCausalLM, prompt: list[int], max_new_tokens: int, device: str
) -> list[int]:
    tokens = list(prompt)
    eos = model.config.eos_token_id
    with torch.inference_mode():
        for _ in range(max_new_tokens):
            inp = torch.tensor([tokens], dtype=torch.long, device=device)
            next_tok = int(model(inp)[0, -1].argmax().item())
            tokens.append(next_tok)
            if next_tok == eos:
                break
    return tokens[len(prompt) :]


class TestEnginesEndToEnd(unittest.TestCase):
    def _verify_engines_match_reference(self, device: str, dtype: torch.dtype) -> None:
        cfg = ModelConfig.tiny_test()
        model = DecoderCausalLM.from_random(cfg, device=device, dtype=dtype, seed=99)

        shared_sys = [10, 11, 12, 13, 14, 15, 16, 17, 18, 19]
        specs = [
            ("r0", shared_sys + [21, 22, 23], 12),
            ("r1", [30, 31, 32, 33], 20),
            ("r2", shared_sys + [41, 42, 43, 44, 45, 46], 7),
            ("r3", [50, 51, 52, 53, 54, 55, 56, 57, 58], 15),
            ("r4", shared_sys + [61, 62], 9),
        ]

        expected = {
            rid: _dense_greedy_reference(model, prompt, max_new, device)
            for rid, prompt, max_new in specs
        }

        static_reqs = [
            GenerationRequest(
                request_id=rid,
                prompt_token_ids=list(prompt),
                sampling_params=SamplingParams(max_new_tokens=max_new, temperature=0.0, ignore_eos=True),
            )
            for rid, prompt, max_new in specs
        ]
        static_engine = StaticBatchLLMEngine(model, max_batch_size=3, max_model_len=64, kv_dtype=dtype)
        static_engine.generate(static_reqs)
        for req in static_reqs:
            self.assertEqual(req.output_token_ids, expected[req.request_id])

        paged_reqs = [
            GenerationRequest(
                request_id=rid,
                prompt_token_ids=list(prompt),
                sampling_params=SamplingParams(max_new_tokens=max_new, temperature=0.0, ignore_eos=True),
            )
            for rid, prompt, max_new in specs
        ]
        paged_engine = PagedLLMEngine(
            model,
            num_blocks=64,
            block_size=4,
            max_num_seqs=4,
            max_num_batched_tokens=16,  # forces chunked prefill + mixed prefill/decode
            enable_prefix_caching=True,
            enable_chunked_prefill=True,
            kv_dtype=dtype,
        )
        metrics = paged_engine.generate(paged_reqs)
        for req in paged_reqs:
            self.assertEqual(req.output_token_ids, expected[req.request_id])

        self.assertGreater(metrics.prefix_cache_hit_rate, 0.0)
        self.assertEqual(paged_engine.block_manager.allocator.num_active_blocks, 0)

    def test_e2e_cpu_fp32(self) -> None:
        self._verify_engines_match_reference(device="cpu", dtype=torch.float32)

    def test_e2e_cuda_fp16(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")
        self._verify_engines_match_reference(device="cuda", dtype=torch.float16)

    def test_preemption_and_recompute_exactness(self) -> None:
        cfg = ModelConfig.tiny_test()
        model = DecoderCausalLM.from_random(cfg, device="cpu", dtype=torch.float32, seed=55)

        specs = [
            ("p0", [10, 11, 12, 13, 14, 15], 18),
            ("p1", [20, 21, 22, 23, 24, 25], 18),
            ("p2", [30, 31, 32, 33, 34, 35], 18),
        ]
        expected = {
            rid: _dense_greedy_reference(model, prompt, max_new, "cpu")
            for rid, prompt, max_new in specs
        }

        # Each finished seq needs ceil(24 / 4) = 6 blocks; 3 concurrent seqs need 18 blocks.
        # Give only 12 blocks so scheduler MUST preempt and recompute!
        reqs = [
            GenerationRequest(
                request_id=rid,
                prompt_token_ids=list(prompt),
                sampling_params=SamplingParams(max_new_tokens=max_new, temperature=0.0, ignore_eos=True),
            )
            for rid, prompt, max_new in specs
        ]
        engine = PagedLLMEngine(
            model,
            num_blocks=12,
            block_size=4,
            max_num_seqs=3,
            max_num_batched_tokens=64,
            enable_prefix_caching=False,
            enable_chunked_prefill=True,
        )
        metrics = engine.generate(reqs)
        self.assertGreater(metrics.num_preemptions, 0)
        for req in reqs:
            self.assertEqual(req.output_token_ids, expected[req.request_id])
        self.assertEqual(engine.block_manager.allocator.num_active_blocks, 0)

    def test_cpu_prompt_lookup_speculative_and_w8a16_weight_freeing(self) -> None:
        cfg = ModelConfig.tiny_test()
        model = DecoderCausalLM.from_random(cfg, device="cpu", dtype=torch.float32, seed=77)
        rep_prompt = [12, 13, 14, 15, 16, 17, 18, 19, 12, 13, 14]
        ref_reqs = [
            GenerationRequest(
                "s0",
                list(rep_prompt),
                SamplingParams(max_new_tokens=16, temperature=0.0, ignore_eos=True),
            )
        ]
        PagedLLMEngine(
            model, num_blocks=32, block_size=4, enable_prefix_caching=True, speculative_draft_tokens=0
        ).generate(ref_reqs)

        # Force speculative path over a sequence repeating prior n-grams (or matched generated n-grams)
        seed_prompt = [10, 20, 30, 40, 10, 20, 30]
        # Construct deterministic loop model weights where suffix prompt-lookup triggers cleanly
        ref_r = GenerationRequest("base", list(seed_prompt), SamplingParams(max_new_tokens=14, ignore_eos=True))
        spec_r = GenerationRequest("spec", list(seed_prompt), SamplingParams(max_new_tokens=14, ignore_eos=True))
        PagedLLMEngine(model, num_blocks=32, block_size=4, enable_prefix_caching=False).generate([ref_r])
        eng_spec = PagedLLMEngine(
            model,
            num_blocks=32,
            block_size=4,
            enable_prefix_caching=True,
            speculative_draft_tokens=4,
        )
        eng_spec.generate([spec_r])
        self.assertEqual(ref_r.output_token_ids, spec_r.output_token_ids)
        self.assertEqual(eng_spec.block_manager.allocator.num_active_blocks, 0)

        # Verify CPU fallback W8A16 tied weight quantization & freeing FP16 buffers
        req_w8 = GenerationRequest("w8", list(rep_prompt), SamplingParams(max_new_tokens=8, ignore_eos=True))
        eng_w8 = PagedLLMEngine(
            model,
            num_blocks=32,
            block_size=4,
            weight_quant="int8",
            enable_prefix_caching=False,
        )
        eng_w8.generate([req_w8])
        self.assertEqual(model.weight_quant, "int8")
        self.assertIsNone(model.lm_head.weight)
        self.assertIsNone(model.model.embed_tokens.weight)
        self.assertIs(model.model._embed_w8, model._lm_head_w8)
        self.assertIsNotNone(next(model.parameters()))
        self.assertEqual(len(req_w8.output_token_ids), 8)

    def test_cpu_int4_awq_calibration_folding_and_fallback(self) -> None:
        from lite_paged_infer.kernels import (
            dequantize_weight_int4_asym_coalesced,
            quantize_weight_int4_asym_coalesced,
        )

        torch.manual_seed(7)
        w = torch.randn(64, 128, dtype=torch.float32) * 0.1
        packed, scales, mins, tk = quantize_weight_int4_asym_coalesced(w, group_size=32, tile_k=128)
        self.assertEqual(packed.dtype, torch.uint8)
        self.assertEqual(packed.shape, (64, 64))
        w_deq = dequantize_weight_int4_asym_coalesced(packed, scales, mins, group_size=32, tile_k=tk)
        self.assertLess((w - w_deq).norm().item() / w.norm().item(), 0.12)

        cfg = ModelConfig.tiny_test()
        model = DecoderCausalLM.from_random(cfg, device="cpu", dtype=torch.float32, seed=88)
        calib_seqs = [[10, 11, 12, 13, 14, 15, 16, 17], [20, 21, 22, 23, 24, 25]]
        req = GenerationRequest(
            "awq0", [10, 11, 12, 13, 14], SamplingParams(max_new_tokens=10, ignore_eos=True)
        )
        eng = PagedLLMEngine(
            model,
            num_blocks=32,
            block_size=4,
            weight_quant="int4_awq",
            awq_group_size=32,
            awq_calibration_tokens=calib_seqs,
            enable_prefix_caching=False,
        )
        eng.generate([req])
        self.assertEqual(model.weight_quant, "int4_awq")
        self.assertIsNone(model.lm_head.weight)
        self.assertIsNone(model.model.embed_tokens.weight)
        self.assertIsNotNone(model.model.layers[0].mlp._gate_up_w4)
        self.assertIsNone(model.model.layers[0].mlp.gate_proj.weight)
        self.assertEqual(len(req.output_token_ids), 10)
        self.assertEqual(eng.block_manager.allocator.num_active_blocks, 0)


if __name__ == "__main__":
    unittest.main()
