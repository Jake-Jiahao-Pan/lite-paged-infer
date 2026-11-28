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


if __name__ == "__main__":
    unittest.main()
