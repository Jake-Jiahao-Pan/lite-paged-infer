import random
import unittest

import torch

from lite_paged_infer.engine.paged_engine import PagedLLMEngine
from lite_paged_infer.engine.request import GenerationRequest, SamplingParams
from lite_paged_infer.kernels import (
    TRITON_AVAILABLE,
    triton_fused_add_rms_norm,
    triton_fused_add_rms_norm_inplace,
    triton_fused_qkv_rope_and_kv_write,
    triton_paged_decode_attention,
    triton_paged_prefill_attention,
    triton_rms_norm,
    triton_silu_and_mul,
    triton_w8a16_linear,
    quantize_weight_int8_per_channel,
)
from lite_paged_infer.kv_cache.cache_pool import (
    _paged_decode_attention,
    _paged_prefill_attention,
    quantize_kv_int8,
)
from lite_paged_infer.model.config import ModelConfig
from lite_paged_infer.model.layers import apply_rotary_emb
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

    def test_triton_paged_prefill_attention_and_prefix_int8(self) -> None:
        torch.manual_seed(7)
        num_q_heads, num_kv_heads, block_size, head_dim = 14, 2, 16, 64
        q_lens = [17, 33, 5, 64]
        prefix_lens = [0, 16, 23, 0]
        kv_lens = [q + p for q, p in zip(q_lens, prefix_lens)]
        starts = []
        acc = 0
        for q_len in q_lens:
            starts.append(acc)
            acc += q_len

        total_q = sum(q_lens)
        blocks_per_seq = [(kv + block_size - 1) // block_size for kv in kv_lens]
        num_blocks = sum(blocks_per_seq) + 8
        pool = list(range(num_blocks))
        random.Random(19).shuffle(pool)
        max_b = max(blocks_per_seq)
        bt = torch.zeros(len(q_lens), max_b, device="cuda", dtype=torch.long)
        cursor = 0
        for s, nb in enumerate(blocks_per_seq):
            bt[s, :nb] = torch.tensor(pool[cursor : cursor + nb], device="cuda", dtype=torch.long)
            cursor += nb

        q = torch.randn(total_q, num_q_heads, head_dim, device="cuda", dtype=torch.float16)
        k_cache = torch.randn(num_blocks, block_size, num_kv_heads, head_dim, device="cuda", dtype=torch.float16)
        v_cache = torch.randn(num_blocks, block_size, num_kv_heads, head_dim, device="cuda", dtype=torch.float16)
        scale = 1.0 / (head_dim**0.5)

        q_starts_t = torch.tensor(starts, device="cuda", dtype=torch.long)
        q_lens_t = torch.tensor(q_lens, device="cuda", dtype=torch.long)
        kv_lens_t = torch.tensor(kv_lens, device="cuda", dtype=torch.long)

        out_triton = triton_paged_prefill_attention(
            q, k_cache, v_cache, q_starts_t, q_lens_t, kv_lens_t, bt, max(q_lens), scale
        )
        out_ref = _paged_prefill_attention(q, k_cache, v_cache, q_lens, kv_lens, bt, None, scale)
        self.assertLess((out_triton - out_ref).abs().max().item(), 5e-3)

        k_i8, k_sc = quantize_kv_int8(k_cache, scale_dtype=torch.float16)
        v_i8, v_sc = quantize_kv_int8(v_cache, scale_dtype=torch.float16)
        out_triton_i8 = triton_paged_prefill_attention(
            q, k_i8, v_i8, q_starts_t, q_lens_t, kv_lens_t, bt, max(q_lens), scale, k_scales=k_sc, v_scales=v_sc
        )
        out_ref_i8 = _paged_prefill_attention(
            q, k_i8, v_i8, q_lens, kv_lens, bt, None, scale, k_scales=k_sc, v_scales=v_sc
        )
        self.assertLess((out_triton_i8 - out_ref_i8).abs().max().item(), 5e-3)

    def test_e2e_triton_cuda_graph_decode_matches_eager(self) -> None:
        cfg = ModelConfig(
            vocab_size=256,
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=2,
            num_attention_heads=8,
            num_key_value_heads=2,
            max_position_embeddings=256,
        )
        model = DecoderCausalLM.from_random(cfg, device="cuda", dtype=torch.float16, seed=99)
        specs = [
            ("g0", [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17], 14),
            ("g1", [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 30, 31], 22),
            ("g2", [41, 42, 43, 44, 45], 9),
            ("g3", [51, 52, 53, 54, 55, 56, 57, 58], 18),
            ("g4", [61, 62, 63], 12),
        ]

        reqs_pt = [
            GenerationRequest(rid, list(p), SamplingParams(max_new_tokens=n, ignore_eos=True))
            for rid, p, n in specs
        ]
        PagedLLMEngine(model, num_blocks=64, block_size=16, use_triton=False).generate(reqs_pt)

        reqs_eager = [
            GenerationRequest(rid, list(p), SamplingParams(max_new_tokens=n, ignore_eos=True))
            for rid, p, n in specs
        ]
        PagedLLMEngine(
            model, num_blocks=64, block_size=16, use_triton=True, use_cuda_graph=False
        ).generate(reqs_eager)

        reqs_graph = [
            GenerationRequest(rid, list(p), SamplingParams(max_new_tokens=n, ignore_eos=True))
            for rid, p, n in specs
        ]
        eng_graph = PagedLLMEngine(
            model, num_blocks=64, block_size=16, use_triton=True, use_cuda_graph=True
        )
        eng_graph.generate(reqs_graph)
        self.assertGreaterEqual(len(eng_graph._decode_graphs), 1)
        self.assertGreaterEqual(len(eng_graph._piecewise_graphs), 1)

        # Verify shared fused weight storage (zero duplicate QKV / GateUp weight buffers)
        l0 = model.model.layers[0]
        self.assertIsNotNone(l0.self_attn._qkv_weight)
        self.assertEqual(l0.self_attn.q_proj.weight.data_ptr(), l0.self_attn._qkv_weight.data_ptr())
        self.assertIsNotNone(l0.mlp._gate_up_weight)
        self.assertEqual(l0.mlp.gate_proj.weight.data_ptr(), l0.mlp._gate_up_weight.data_ptr())

        # Also test forced mixed prefill+decode steps (max_num_seqs=2) through Piecewise CUDA Graphs
        reqs_pt_mix = [
            GenerationRequest(rid, list(p), SamplingParams(max_new_tokens=n, ignore_eos=True))
            for rid, p, n in specs
        ]
        reqs_cg_mix = [
            GenerationRequest(rid, list(p), SamplingParams(max_new_tokens=n, ignore_eos=True))
            for rid, p, n in specs
        ]
        PagedLLMEngine(model, num_blocks=64, block_size=16, max_num_seqs=2, use_triton=False).generate(
            reqs_pt_mix
        )
        eng_mix = PagedLLMEngine(
            model, num_blocks=64, block_size=16, max_num_seqs=2, use_triton=True, use_cuda_graph=True
        )
        eng_mix.generate(reqs_cg_mix)
        self.assertGreaterEqual(len(eng_mix._piecewise_graphs), 1)
        for r_pt, r_cg in zip(reqs_pt_mix, reqs_cg_mix):
            self.assertEqual(r_pt.output_token_ids, r_cg.output_token_ids)

        for r_pt, r_ea, r_cg in zip(reqs_pt, reqs_eager, reqs_graph):
            self.assertEqual(r_pt.output_token_ids, r_ea.output_token_ids)
            self.assertEqual(r_ea.output_token_ids, r_cg.output_token_ids)

    def test_triton_fused_swiglu_rope_kv_write_and_inplace_norm(self) -> None:
        torch.manual_seed(11)
        x = torch.randn(16, 896, device="cuda", dtype=torch.float16)
        res = torch.randn(16, 896, device="cuda", dtype=torch.float16)
        w = torch.randn(896, device="cuda", dtype=torch.float16)
        n_ref, r_ref = triton_fused_add_rms_norm(x, res, w, 1e-6)
        res_ip = res.clone()
        n_ip, r_ip = triton_fused_add_rms_norm_inplace(x, res_ip, w, 1e-6)
        self.assertEqual(r_ip.data_ptr(), res_ip.data_ptr())
        self.assertLess((n_ip - n_ref).abs().max().item(), 1e-3)
        self.assertLess((r_ip - r_ref).abs().max().item(), 1e-3)

        gu = torch.randn(16, 512, device="cuda", dtype=torch.float16)
        gate, up = gu.chunk(2, dim=-1)
        silu_ref = torch.nn.functional.silu(gate) * up
        silu_tr = triton_silu_and_mul(gu)
        self.assertLess((silu_tr - silu_ref).abs().max().item(), 5e-3)

        num_tok, hq, hkv, hd = 12, 8, 2, 64
        num_blocks, blk_sz = 16, 16
        qkv = torch.randn(num_tok, (hq + 2 * hkv) * hd, device="cuda", dtype=torch.float16)
        ang = torch.randn(num_tok, hd, device="cuda")
        cos = ang.cos().half()
        sin = ang.sin().half()
        slots = torch.randperm(num_blocks * blk_sz, device="cuda", dtype=torch.long)[:num_tok]
        kc = torch.zeros(num_blocks, blk_sz, hkv, hd, device="cuda", dtype=torch.float16)
        vc = torch.zeros(num_blocks, blk_sz, hkv, hd, device="cuda", dtype=torch.float16)
        q_tr = triton_fused_qkv_rope_and_kv_write(qkv, cos, sin, slots, kc, vc, hq, hkv, hd)

        qv = qkv[:, : hq * hd].view(num_tok, hq, hd)
        kv = qkv[:, hq * hd : (hq + hkv) * hd].view(num_tok, hkv, hd)
        vv = qkv[:, (hq + hkv) * hd :].view(num_tok, hkv, hd)
        q_ref, k_ref = apply_rotary_emb(qv, kv, cos, sin)
        self.assertLess((q_tr - q_ref).abs().max().item(), 5e-3)
        self.assertLess((kc.view(-1, hkv, hd)[slots] - k_ref).abs().max().item(), 5e-3)
        self.assertLess((vc.view(-1, hkv, hd)[slots] - vv).abs().max().item(), 1e-4)

    def test_triton_w8a16_linear_and_engine_with_cuda_graph(self) -> None:
        torch.manual_seed(17)
        for m_rows, n_out, k_in, has_bias in [(6, 1152, 896, True), (64, 512, 256, False)]:
            x = torch.randn(m_rows, k_in, device="cuda", dtype=torch.float16) * 0.2
            w = torch.randn(n_out, k_in, device="cuda", dtype=torch.float16) * 0.1
            b = torch.randn(n_out, device="cuda", dtype=torch.float16) * 0.05 if has_bias else None
            w_q, w_s = quantize_weight_int8_per_channel(w)
            out_tr = triton_w8a16_linear(x, w_q, w_s, bias=b)
            out_ref = torch.nn.functional.linear(x, w_q.to(torch.float16) * w_s[:, None], b)
            self.assertLess((out_tr - out_ref).abs().max().item(), 5e-3)

        cfg = ModelConfig(
            vocab_size=256,
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=2,
            num_attention_heads=8,
            num_key_value_heads=2,
            max_position_embeddings=256,
        )
        model = DecoderCausalLM.from_random(cfg, device="cuda", dtype=torch.float16, seed=31)
        specs = [("w0", [3, 4, 5, 6, 7], 10), ("w1", [8, 9, 10, 11, 12, 13], 14)]
        reqs_w8 = [
            GenerationRequest(rid, list(p), SamplingParams(max_new_tokens=n, ignore_eos=True))
            for rid, p, n in specs
        ]
        eng_w8 = PagedLLMEngine(
            model,
            num_blocks=64,
            block_size=16,
            max_num_seqs=4,
            weight_quant="int8",
            use_triton=True,
            use_cuda_graph=True,
        )
        metrics = eng_w8.generate(reqs_w8)
        self.assertEqual(metrics.engine_name, "PagedTritonW8A16Engine")
        self.assertIsNone(model.lm_head.weight)
        self.assertIsNone(model.model.embed_tokens.weight)
        self.assertEqual(eng_w8.block_manager.allocator.num_active_blocks, 0)

    def test_async_decode_pipeline_and_speculative_triton_cuda_graph(self) -> None:
        cfg = ModelConfig(
            vocab_size=256,
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=2,
            num_attention_heads=8,
            num_key_value_heads=2,
            max_position_embeddings=256,
        )
        model = DecoderCausalLM.from_random(cfg, device="cuda", dtype=torch.float16, seed=101)
        specs = [
            ("a0", [1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3], 18),
            ("a1", [5, 6, 7, 8, 9, 5, 6, 7], 12),
            ("a2", [10, 11, 12, 13], 20),
        ]

        reqs_async = [
            GenerationRequest(rid, list(p), SamplingParams(max_new_tokens=n, ignore_eos=True))
            for rid, p, n in specs
        ]
        eng_async = PagedLLMEngine(
            model,
            num_blocks=64,
            block_size=16,
            max_num_seqs=2,
            enable_prefix_caching=False,
            use_triton=True,
            use_cuda_graph=True,
        )
        eng_async.generate(reqs_async)

        reqs_sync = [
            GenerationRequest(rid, list(p), SamplingParams(max_new_tokens=n, ignore_eos=True))
            for rid, p, n in specs
        ]
        eng_sync = PagedLLMEngine(
            model,
            num_blocks=64,
            block_size=16,
            max_num_seqs=2,
            enable_prefix_caching=False,
            use_triton=True,
            use_cuda_graph=True,
        )
        for req in reqs_sync:
            eng_sync.scheduler.add_request(req)
        step_i = 0
        while eng_sync.scheduler.has_unfinished_requests():
            eng_sync.step(seed=step_i)
            step_i += 1
        for r_a, r_s in zip(reqs_async, reqs_sync):
            self.assertEqual(r_a.output_token_ids, r_s.output_token_ids)

        reqs_spec = [
            GenerationRequest(rid, list(p), SamplingParams(max_new_tokens=n, ignore_eos=True))
            for rid, p, n in specs
        ]
        eng_spec = PagedLLMEngine(
            model,
            num_blocks=64,
            block_size=16,
            max_num_seqs=2,
            enable_prefix_caching=False,
            speculative_draft_tokens=4,
            use_triton=True,
            use_cuda_graph=True,
        )
        eng_spec.generate(reqs_spec)
        self.assertEqual(eng_spec.block_manager.allocator.num_active_blocks, 0)
        for r_a, r_sp in zip(reqs_async, reqs_spec):
            self.assertEqual(r_a.output_token_ids, r_sp.output_token_ids)


if __name__ == "__main__":
    unittest.main()
