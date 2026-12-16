import random
import unittest

import torch

from lite_paged_infer.engine.paged_engine import PagedLLMEngine
from lite_paged_infer.engine.request import GenerationRequest, SamplingParams
from lite_paged_infer.kernels import TRITON_AVAILABLE, triton_paged_decode_attention
from lite_paged_infer.kv_cache.cache_pool import (
    PagedKVCachePool,
    _paged_decode_attention,
    dequantize_kv_int8,
    quantize_kv_int8,
)
from lite_paged_infer.model.config import ModelConfig
from lite_paged_infer.model.llama import DecoderCausalLM


class TestInt8KVCacheAndFlashDecode(unittest.TestCase):
    def test_quantize_dequantize_roundtrip_and_memory_savings(self) -> None:
        torch.manual_seed(0)
        x = torch.randn(32, 4, 64, dtype=torch.float16)
        q, s = quantize_kv_int8(x, scale_dtype=torch.float16)
        self.assertEqual(q.dtype, torch.int8)
        self.assertEqual(s.dtype, torch.float16)
        x_hat = dequantize_kv_int8(q, s, out_dtype=torch.float16)

        rel_err = (x - x_hat).norm() / x.norm()
        self.assertLess(rel_err.item(), 0.02)

        cfg = ModelConfig.qwen2_5_0_5b()
        fp16_pool = PagedKVCachePool(cfg, num_blocks=64, block_size=16, device="cpu", dtype=torch.float16, kv_quant="none")
        int8_pool = PagedKVCachePool(cfg, num_blocks=64, block_size=16, device="cpu", dtype=torch.float16, kv_quant="int8")
        ratio = int8_pool.allocated_bytes() / fp16_pool.allocated_bytes()
        # With head_dim=64: (1 + 2/64) / 2 = 0.5156 (~48.4% savings)
        self.assertLess(ratio, 0.55)

    def test_pytorch_int8_engine_matches_fp16_engine(self) -> None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if device == "cuda" else torch.float32
        cfg = ModelConfig.tiny_test()
        model = DecoderCausalLM.from_random(cfg, device=device, dtype=dtype, seed=42)

        prompts = [
            ("q0", [10, 11, 12, 13, 14, 15, 16], 16),
            ("q1", [10, 11, 12, 13, 21, 22, 23, 24], 20),
        ]
        reqs_fp = [
            GenerationRequest(rid, list(p), SamplingParams(max_new_tokens=n, ignore_eos=True))
            for rid, p, n in prompts
        ]
        reqs_i8 = [
            GenerationRequest(rid, list(p), SamplingParams(max_new_tokens=n, ignore_eos=True))
            for rid, p, n in prompts
        ]
        PagedLLMEngine(model, num_blocks=64, block_size=4, kv_quant="none", kv_dtype=dtype).generate(reqs_fp)
        PagedLLMEngine(model, num_blocks=64, block_size=4, kv_quant="int8", kv_dtype=dtype).generate(reqs_i8)

        for r_fp, r_i8 in zip(reqs_fp, reqs_i8):
            self.assertEqual(r_fp.output_token_ids, r_i8.output_token_ids)

    @unittest.skipUnless(
        TRITON_AVAILABLE and torch.cuda.is_available(),
        "Requires Triton and CUDA",
    )
    def test_triton_splitk_flash_decoding_parity_fp16_and_int8(self) -> None:
        torch.manual_seed(17)
        num_seqs, num_q_heads, num_kv_heads, head_dim = 4, 14, 2, 64
        block_size = 16
        # Heterogeneous lengths covering tiny (17 tokens -> 2 blocks) and long (513 tokens -> 33 blocks)
        ctx_lens = torch.tensor([17, 128, 300, 513], device="cuda", dtype=torch.long)
        blocks_per_seq = ((ctx_lens + block_size - 1) // block_size).tolist()
        num_blocks = sum(blocks_per_seq) + 16

        q = torch.randn(num_seqs, num_q_heads, head_dim, device="cuda", dtype=torch.float16)
        k_fp16 = torch.randn(num_blocks, block_size, num_kv_heads, head_dim, device="cuda", dtype=torch.float16)
        v_fp16 = torch.randn(num_blocks, block_size, num_kv_heads, head_dim, device="cuda", dtype=torch.float16)

        pool = list(range(num_blocks))
        random.Random(9).shuffle(pool)
        max_b = max(blocks_per_seq)
        bt = torch.zeros(num_seqs, max_b, device="cuda", dtype=torch.long)
        cur = 0
        for s, nb in enumerate(blocks_per_seq):
            bt[s, :nb] = torch.tensor(pool[cur : cur + nb], device="cuda", dtype=torch.long)
            cur += nb

        scale = 1.0 / (head_dim**0.5)
        ref_fp16 = _paged_decode_attention(q, k_fp16, v_fp16, bt, ctx_lens, None, scale)

        for splits in (1, 2, 4, 8, 16):
            out_fp16 = triton_paged_decode_attention(
                q, k_fp16, v_fp16, bt, ctx_lens, scale, use_flash_decoding=True, num_splits=splits
            )
            self.assertLess((out_fp16 - ref_fp16).abs().max().item(), 5e-3)

        # Now verify Triton on-the-fly INT8 dequant + Split-K against PyTorch INT8 dequant reference
        k_i8, k_sc = quantize_kv_int8(k_fp16, scale_dtype=torch.float16)
        v_i8, v_sc = quantize_kv_int8(v_fp16, scale_dtype=torch.float16)
        ref_i8 = _paged_decode_attention(
            q, k_i8, v_i8, bt, ctx_lens, None, scale, k_scales=k_sc, v_scales=v_sc
        )
        for splits in (1, 4, 8):
            out_i8 = triton_paged_decode_attention(
                q,
                k_i8,
                v_i8,
                bt,
                ctx_lens,
                scale,
                k_scales=k_sc,
                v_scales=v_sc,
                use_flash_decoding=True,
                num_splits=splits,
            )
            self.assertLess((out_i8 - ref_i8).abs().max().item(), 5e-3)

    @unittest.skipUnless(
        TRITON_AVAILABLE and torch.cuda.is_available(),
        "Requires Triton and CUDA",
    )
    def test_e2e_triton_int8_flash_decode_engine(self) -> None:
        cfg = ModelConfig.tiny_test()
        specs = [
            ("e0", [11, 12, 13, 14, 15, 16, 17, 18], 24),
            ("e1", [11, 12, 13, 14, 31, 32, 33], 18),
        ]

        # 1. FP16 CUDA: Triton FlashDecoding (Split-K) matches 1-stage Triton and PyTorch FP16
        model_fp16 = DecoderCausalLM.from_random(cfg, device="cuda", dtype=torch.float16, seed=88)
        reqs_pt_fp16 = [
            GenerationRequest(rid, list(p), SamplingParams(max_new_tokens=n, ignore_eos=True))
            for rid, p, n in specs
        ]
        reqs_tr_fp16 = [
            GenerationRequest(rid, list(p), SamplingParams(max_new_tokens=n, ignore_eos=True))
            for rid, p, n in specs
        ]
        reqs_tr_1s_fp16 = [
            GenerationRequest(rid, list(p), SamplingParams(max_new_tokens=n, ignore_eos=True))
            for rid, p, n in specs
        ]
        PagedLLMEngine(model_fp16, num_blocks=64, block_size=4, kv_quant="none", use_triton=False).generate(reqs_pt_fp16)
        m_fp = PagedLLMEngine(
            model_fp16, num_blocks=64, block_size=4, kv_quant="none", use_triton=True, use_flash_decoding=True
        ).generate(reqs_tr_fp16)
        PagedLLMEngine(
            model_fp16, num_blocks=64, block_size=4, kv_quant="none", use_triton=True, use_flash_decoding=False
        ).generate(reqs_tr_1s_fp16)

        self.assertEqual(m_fp.engine_name, "PagedTritonEngine")
        for r1, r2, r3 in zip(reqs_pt_fp16, reqs_tr_fp16, reqs_tr_1s_fp16):
            self.assertEqual(r1.output_token_ids, r2.output_token_ids)
            self.assertEqual(r2.output_token_ids, r3.output_token_ids)

        # 2. FP32 CUDA: PyTorch INT8 vs Triton INT8 + FlashDecoding exact greedy parity
        model_fp32 = DecoderCausalLM.from_random(cfg, device="cuda", dtype=torch.float32, seed=88)
        reqs_pt_i8 = [
            GenerationRequest(rid, list(p), SamplingParams(max_new_tokens=n, ignore_eos=True))
            for rid, p, n in specs
        ]
        reqs_tr_i8 = [
            GenerationRequest(rid, list(p), SamplingParams(max_new_tokens=n, ignore_eos=True))
            for rid, p, n in specs
        ]
        PagedLLMEngine(
            model_fp32, num_blocks=64, block_size=4, kv_dtype=torch.float32, kv_quant="int8", use_triton=False
        ).generate(reqs_pt_i8)
        m_i8 = PagedLLMEngine(
            model_fp32,
            num_blocks=64,
            block_size=4,
            kv_dtype=torch.float32,
            kv_quant="int8",
            use_triton=True,
            use_flash_decoding=True,
        ).generate(reqs_tr_i8)

        self.assertEqual(m_i8.engine_name, "PagedTritonInt8Engine")
        self.assertLess(m_i8.kv_pool_allocated_mb, m_fp.kv_pool_allocated_mb * 1.1)
        for r1, r2 in zip(reqs_pt_i8, reqs_tr_i8):
            self.assertEqual(r1.output_token_ids, r2.output_token_ids)

        # 3. Verify FP16 INT8 and Hadamard INT8 pools allocate < 60% of FP16 unquantized pool
        eng_fp16 = PagedLLMEngine(model_fp16, num_blocks=64, block_size=16, kv_quant="none", use_triton=True)
        eng_int8 = PagedLLMEngine(model_fp16, num_blocks=64, block_size=16, kv_quant="int8", use_triton=True)
        eng_had = PagedLLMEngine(model_fp16, num_blocks=64, block_size=16, kv_quant="int8_had", use_triton=True)
        self.assertLess(eng_int8.kv_pool.allocated_bytes(), eng_fp16.kv_pool.allocated_bytes() * 0.55)
        self.assertLess(eng_had.kv_pool.allocated_bytes(), eng_fp16.kv_pool.allocated_bytes() * 0.60)

        # 4. Verify int8_had parity across PyTorch and Triton + CUDA Graph
        reqs_pt_had = [
            GenerationRequest(rid, list(p), SamplingParams(max_new_tokens=n, ignore_eos=True))
            for rid, p, n in specs
        ]
        reqs_tr_had = [
            GenerationRequest(rid, list(p), SamplingParams(max_new_tokens=n, ignore_eos=True))
            for rid, p, n in specs
        ]
        PagedLLMEngine(
            model_fp32, num_blocks=64, block_size=16, kv_dtype=torch.float32, kv_quant="int8_had", use_triton=False
        ).generate(reqs_pt_had)
        PagedLLMEngine(
            model_fp32,
            num_blocks=64,
            block_size=16,
            kv_dtype=torch.float32,
            kv_quant="int8_had",
            use_triton=True,
            use_flash_decoding=True,
            use_cuda_graph=True,
        ).generate(reqs_tr_had)
        for r1, r2 in zip(reqs_pt_had, reqs_tr_had):
            self.assertEqual(r1.output_token_ids, r2.output_token_ids)

        # 5. Verify FP16 CUDA int8_had fused Hadamard kernel + folded o_proj + FULL/Piecewise CUDA Graphs
        cfg_fp16 = ModelConfig(
            vocab_size=256,
            hidden_size=256,
            intermediate_size=512,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=256,
        )
        model_had16 = DecoderCausalLM.from_random(cfg_fp16, device="cuda", dtype=torch.float16, seed=55)
        reqs_had16_pt = [
            GenerationRequest(rid, list(p), SamplingParams(max_new_tokens=n, ignore_eos=True))
            for rid, p, n in specs
        ]
        reqs_had16_tr = [
            GenerationRequest(rid, list(p), SamplingParams(max_new_tokens=n, ignore_eos=True))
            for rid, p, n in specs
        ]
        PagedLLMEngine(
            model_had16,
            num_blocks=64,
            block_size=16,
            max_num_seqs=2,
            kv_dtype=torch.float16,
            kv_quant="int8_had",
            use_triton=False,
        ).generate(reqs_had16_pt)
        eng_had16 = PagedLLMEngine(
            model_had16,
            num_blocks=64,
            block_size=16,
            max_num_seqs=2,
            kv_dtype=torch.float16,
            kv_quant="int8_had",
            use_triton=True,
            use_flash_decoding=True,
            use_cuda_graph=True,
        )
        eng_had16.generate(reqs_had16_tr)
        self.assertTrue(eng_had16._had_folded_triton)
        self.assertGreaterEqual(len(eng_had16._piecewise_graphs), 1)
        for r1, r2 in zip(reqs_had16_pt, reqs_had16_tr):
            self.assertEqual(r1.output_token_ids, r2.output_token_ids)


if __name__ == "__main__":
    unittest.main()
