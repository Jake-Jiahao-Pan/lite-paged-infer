import random
import unittest

import torch

from lite_paged_infer.engine.paged_engine import PagedLLMEngine
from lite_paged_infer.engine.request import GenerationRequest, SamplingParams
from lite_paged_infer.kernels import (
    TRITON_AVAILABLE,
    triton_fused_add_rms_norm,
    triton_paged_decode_attention,
    triton_rms_norm,
)
from lite_paged_infer.kv_cache.cache_pool import _paged_decode_attention
from lite_paged_infer.model.config import ModelConfig
from lite_paged_infer.model.llama import DecoderCausalLM


@unittest.skipUnless(
    TRITON_AVAILABLE and torch.cuda.is_available(),
    "Requires Triton and CUDA",
)
class TestTritonKernels(unittest.TestCase):
    def test_triton_rms_and_fused_add_norm_parity(self) -> None:
        torch.manual_seed(0)
        x = torch.randn(32, 896, device="cuda", dtype=torch.float16)
        res = torch.randn(32, 896, device="cuda", dtype=torch.float16)
        w = torch.randn(896, device="cuda", dtype=torch.float16)

        y_triton = triton_rms_norm(x, w, 1e-6)
        x_f32 = x.float()
        y_ref = (
            w.float() * (x_f32 * torch.rsqrt(x_f32.pow(2).mean(-1, keepdim=True) + 1e-6))
        ).to(torch.float16)
        self.assertLess((y_triton - y_ref).abs().max().item(), 5e-3)

        norm_t, res_t = triton_fused_add_rms_norm(x, res, w, 1e-6)
        res_ref = (x.float() + res.float()).to(torch.float16)
        r_f32 = res_ref.float()
        norm_ref = (
            w.float() * (r_f32 * torch.rsqrt(r_f32.pow(2).mean(-1, keepdim=True) + 1e-6))
        ).to(torch.float16)
        self.assertLess((res_t - res_ref).abs().max().item(), 2e-3)
        self.assertLess((norm_t - norm_ref).abs().max().item(), 5e-3)

    def test_triton_paged_decode_attention_gqa_and_blocks(self) -> None:
        torch.manual_seed(42)
        for num_q_heads, num_kv_heads, block_size, head_dim in [
            (14, 2, 16, 64),
            (8, 8, 4, 128),
            (12, 2, 32, 64),
        ]:
            ctx_lens = torch.tensor(
                [1, 3, block_size, block_size + 1, 47, 64, 79, 96, 111, 128],
                device="cuda",
                dtype=torch.long,
            )
            num_seqs = len(ctx_lens)
            blocks_per_seq = ((ctx_lens + block_size - 1) // block_size).tolist()
            num_blocks = sum(blocks_per_seq) + 16
            q = torch.randn(num_seqs, num_q_heads, head_dim, device="cuda", dtype=torch.float16)
            k_cache = torch.randn(
                num_blocks, block_size, num_kv_heads, head_dim, device="cuda", dtype=torch.float16
            )
            v_cache = torch.randn(
                num_blocks, block_size, num_kv_heads, head_dim, device="cuda", dtype=torch.float16
            )
            max_b = max(blocks_per_seq)
            pool = list(range(num_blocks))
            random.Random(7).shuffle(pool)
            bt = torch.zeros(num_seqs, max_b, device="cuda", dtype=torch.long)
            cursor = 0
            for s, nb in enumerate(blocks_per_seq):
                bt[s, :nb] = torch.tensor(pool[cursor : cursor + nb], device="cuda", dtype=torch.long)
                cursor += nb

            scale = 1.0 / (head_dim**0.5)
            out_t = triton_paged_decode_attention(q, k_cache, v_cache, bt, ctx_lens, scale)
            out_ref = _paged_decode_attention(q, k_cache, v_cache, bt, ctx_lens, None, scale)
            self.assertLess((out_t - out_ref).abs().max().item(), 5e-3)

    def test_e2e_triton_engine_matches_pytorch_engine(self) -> None:
        cfg = ModelConfig.tiny_test()
        model = DecoderCausalLM.from_random(cfg, device="cuda", dtype=torch.float16, seed=123)
        specs = [
            ("t0", [10, 11, 12, 13, 14, 15, 16], 16),
            ("t1", [10, 11, 12, 13, 21, 22], 24),
            ("t2", [31, 32, 33, 34, 35, 36, 37, 38, 39], 12),
        ]

        reqs_pt = [
            GenerationRequest(rid, list(p), SamplingParams(max_new_tokens=n, ignore_eos=True))
            for rid, p, n in specs
        ]
        PagedLLMEngine(model, num_blocks=64, block_size=4, use_triton=False).generate(reqs_pt)

        reqs_triton = [
            GenerationRequest(rid, list(p), SamplingParams(max_new_tokens=n, ignore_eos=True))
            for rid, p, n in specs
        ]
        PagedLLMEngine(model, num_blocks=64, block_size=4, use_triton=True).generate(reqs_triton)

        for r_pt, r_tr in zip(reqs_pt, reqs_triton):
            self.assertEqual(r_pt.output_token_ids, r_tr.output_token_ids)


if __name__ == "__main__":
    unittest.main()
