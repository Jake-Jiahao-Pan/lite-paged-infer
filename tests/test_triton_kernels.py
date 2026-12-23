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
    triton_w8a16_fused_gate_up_silu,
    triton_lm_head_argmax,
    quantize_weight_int8_per_channel,
    quantize_weight_int4_asym_coalesced,
    dequantize_weight_int4_asym_coalesced,
    triton_w4a16_embedding,
    triton_w4a16_linear,
    triton_w4a16_lm_head_argmax,
    triton_w4a16_fused_gate_up_silu,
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

        # Verify async decode overlap when a request hits EOS mid-decode.
        eos_req_idx, eos_pos, eos_tok = 1, 0, reqs_sync[1].output_token_ids[0]
        for r_idx, r_s in enumerate(reqs_sync):
            seen: set[int] = set()
            for pos_i, tok_v in enumerate(r_s.output_token_ids):
                if pos_i >= 3 and tok_v not in seen:
                    eos_req_idx, eos_pos, eos_tok = r_idx, pos_i, tok_v
                    break
                seen.add(tok_v)
            if eos_pos >= 3:
                break
        cfg_eos = ModelConfig(
            vocab_size=256,
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=2,
            num_attention_heads=8,
            num_key_value_heads=2,
            max_position_embeddings=256,
            eos_token_id=eos_tok,
        )
        model_eos = DecoderCausalLM.from_random(cfg_eos, device="cuda", dtype=torch.float16, seed=101)
        reqs_eos_async = [
            GenerationRequest(rid, list(p), SamplingParams(max_new_tokens=n, ignore_eos=False))
            for rid, p, n in specs
        ]
        eng_eos_async = PagedLLMEngine(
            model_eos,
            num_blocks=64,
            block_size=16,
            max_num_seqs=2,
            enable_prefix_caching=True,
            use_triton=True,
            use_cuda_graph=True,
        )
        eng_eos_async.generate(reqs_eos_async)
        self.assertEqual(eng_eos_async.block_manager.allocator.num_active_blocks, 0)
        self.assertEqual(len(reqs_eos_async[eos_req_idx].output_token_ids), eos_pos + 1)

        reqs_eos_sync = [
            GenerationRequest(rid, list(p), SamplingParams(max_new_tokens=n, ignore_eos=False))
            for rid, p, n in specs
        ]
        eng_eos_sync = PagedLLMEngine(
            model_eos,
            num_blocks=64,
            block_size=16,
            max_num_seqs=2,
            enable_prefix_caching=True,
            use_triton=True,
            use_cuda_graph=True,
        )
        for req in reqs_eos_sync:
            eng_eos_sync.scheduler.add_request(req)
        s_i = 0
        while eng_eos_sync.scheduler.has_unfinished_requests():
            eng_eos_sync.step(seed=s_i)
            s_i += 1
        for r_a, r_s in zip(reqs_eos_async, reqs_eos_sync):
            self.assertEqual(r_a.output_token_ids, r_s.output_token_ids)

    def test_triton_lm_head_argmax_w8a16_splitk_and_w4a16_awq(self) -> None:
        torch.manual_seed(29)
        # 1. Fused FP16 & W8A16 LM-Head + Block-Argmax exact parity
        w_lm = torch.randn(4096, 256, device="cuda", dtype=torch.float16) * 0.1
        w_lm_q, w_lm_s = quantize_weight_int8_per_channel(w_lm)
        w_lm_deq = w_lm_q.to(torch.float16) * w_lm_s[:, None]
        for m_rows in (1, 6, 16):
            x = torch.randn(m_rows, 256, device="cuda", dtype=torch.float16) * 0.2
            ref_fp16 = torch.argmax(torch.nn.functional.linear(x, w_lm), dim=-1)
            got_fp16 = triton_lm_head_argmax(x, w_lm)
            self.assertTrue(torch.equal(ref_fp16, got_fp16))

            ref_w8 = torch.argmax(torch.nn.functional.linear(x, w_lm_deq), dim=-1)
            got_w8 = triton_lm_head_argmax(x, None, w8=w_lm_q, w8_scales=w_lm_s)
            self.assertTrue(torch.equal(ref_w8, got_w8))

        # 2. Fused W8A16 GateUp+SiLU & Split-K W8A16 (N=896, K=2048) parity
        x_d = torch.randn(6, 256, device="cuda", dtype=torch.float16) * 0.2
        w_gu = torch.randn(512, 256, device="cuda", dtype=torch.float16) * 0.1
        gu_q, gu_s = quantize_weight_int8_per_channel(w_gu)
        gu_ref = torch.nn.functional.linear(x_d, gu_q.to(torch.float16) * gu_s[:, None])
        g_r, u_r = gu_ref.chunk(2, dim=-1)
        act_ref = torch.nn.functional.silu(g_r) * u_r
        act_tr = triton_w8a16_fused_gate_up_silu(x_d, gu_q, gu_s)
        self.assertLess((act_tr - act_ref).abs().max().item(), 5e-3)

        x_sk = torch.randn(6, 2048, device="cuda", dtype=torch.float16) * 0.1
        w_sk = torch.randn(896, 2048, device="cuda", dtype=torch.float16) * 0.05
        sk_q, sk_s = quantize_weight_int8_per_channel(w_sk)
        out_sk_tr = triton_w8a16_linear(x_sk, sk_q, sk_s)
        out_sk_ref = torch.nn.functional.linear(x_sk, sk_q.to(torch.float16) * sk_s[:, None])
        self.assertLess((out_sk_tr - out_sk_ref).abs().max().item(), 5e-3)

        # 3. Coalesced W4A16 linear (BK=128 + Split-K=4), embedding, LM-Head argmax & fused GateUp+SiLU
        for m_rows in (6, 48):
            x4 = torch.randn(m_rows, 256, device="cuda", dtype=torch.float16) * 0.2
            p_gu, s_gu, m_gu, tk_gu = quantize_weight_int4_asym_coalesced(w_gu, group_size=32, tile_k=128)
            w_gu_deq = dequantize_weight_int4_asym_coalesced(p_gu, s_gu, m_gu, group_size=32, tile_k=tk_gu)
            lin_tr = triton_w4a16_linear(x4, p_gu, s_gu, m_gu, group_size=32, tile_k=tk_gu)
            lin_ref = torch.nn.functional.linear(x4, w_gu_deq)
            self.assertLess((lin_tr - lin_ref).abs().max().item(), 5e-3)

            f_tr = triton_w4a16_fused_gate_up_silu(x4, p_gu, s_gu, m_gu, group_size=32, tile_k=tk_gu)
            g4, u4 = lin_ref.chunk(2, dim=-1)
            f_ref = torch.nn.functional.silu(g4) * u4
            self.assertLess((f_tr - f_ref).abs().max().item(), 5e-3)

        # W4A16 Split-K=4 decode path (N=896, K=2048)
        p_sk4, s_sk4, m_sk4, tk_sk4 = quantize_weight_int4_asym_coalesced(w_sk, group_size=32, tile_k=128)
        w_sk4_deq = dequantize_weight_int4_asym_coalesced(p_sk4, s_sk4, m_sk4, group_size=32, tile_k=tk_sk4)
        out_sk4_tr = triton_w4a16_linear(x_sk, p_sk4, s_sk4, m_sk4, group_size=32, tile_k=tk_sk4)
        out_sk4_ref = torch.nn.functional.linear(x_sk, w_sk4_deq)
        self.assertLess((out_sk4_tr - out_sk4_ref).abs().max().item(), 5e-3)

        # W4A16 LM-Head + Block-Argmax & Tied Embedding lookup
        p_lm4, s_lm4, m_lm4, tk_lm4 = quantize_weight_int4_asym_coalesced(w_lm, group_size=32, tile_k=128)
        w_lm4_deq = dequantize_weight_int4_asym_coalesced(p_lm4, s_lm4, m_lm4, group_size=32, tile_k=tk_lm4)
        x_lm = torch.randn(6, 256, device="cuda", dtype=torch.float16) * 0.2
        ref_lm4 = torch.argmax(torch.nn.functional.linear(x_lm, w_lm4_deq), dim=-1)
        got_lm4 = triton_w4a16_lm_head_argmax(x_lm, p_lm4, s_lm4, m_lm4, group_size=32, tile_k=tk_lm4)
        self.assertTrue(torch.equal(ref_lm4, got_lm4))

        emb_ids = torch.tensor([0, 7, 1024, 4095], device="cuda", dtype=torch.long)
        emb_got = triton_w4a16_embedding(emb_ids, p_lm4, s_lm4, m_lm4, group_size=32, tile_k=tk_lm4)
        self.assertLess((emb_got - w_lm4_deq[emb_ids]).abs().max().item(), 1e-3)

        # 4. End-to-end AWQ W4A16 with full and piecewise CUDA graphs
        cfg = ModelConfig(
            vocab_size=256,
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=2,
            num_attention_heads=8,
            num_key_value_heads=2,
            max_position_embeddings=256,
        )
        calib = [[1, 2, 3, 4, 5, 6, 7, 8], [10, 11, 12, 13, 14, 15]]
        specs = [("q0", [1, 2, 3, 4, 5], 10), ("q1", [6, 7, 8, 9, 10, 11], 14)]

        m_pt = DecoderCausalLM.from_random(cfg, device="cuda", dtype=torch.float16, seed=73)
        reqs_pt = [
            GenerationRequest(rid, list(p), SamplingParams(max_new_tokens=n, ignore_eos=True))
            for rid, p, n in specs
        ]
        PagedLLMEngine(
            m_pt,
            num_blocks=64,
            block_size=16,
            max_num_seqs=2,
            weight_quant="int4_awq",
            awq_group_size=32,
            awq_calibration_tokens=calib,
            use_triton=False,
        ).generate(reqs_pt)

        m_tr = DecoderCausalLM.from_random(cfg, device="cuda", dtype=torch.float16, seed=73)
        reqs_tr = [
            GenerationRequest(rid, list(p), SamplingParams(max_new_tokens=n, ignore_eos=True))
            for rid, p, n in specs
        ]
        eng_awq = PagedLLMEngine(
            m_tr,
            num_blocks=64,
            block_size=16,
            max_num_seqs=2,
            weight_quant="int4_awq",
            awq_group_size=32,
            awq_calibration_tokens=calib,
            use_triton=True,
            use_cuda_graph=True,
        )
        metrics = eng_awq.generate(reqs_tr)
        self.assertEqual(metrics.engine_name, "PagedTritonW4AWQEngine")
        self.assertGreaterEqual(len(eng_awq._decode_graphs), 1)
        for entry in eng_awq._decode_graphs.values():
            self.assertIsNone(entry.output_logits)
        self.assertEqual(eng_awq.block_manager.allocator.num_active_blocks, 0)
        for r1, r2 in zip(reqs_pt, reqs_tr):
            self.assertEqual(r1.output_token_ids, r2.output_token_ids)
        eng_awq.close()
        self.assertEqual(len(eng_awq._decode_graphs), 0)
        self.assertIsNone(eng_awq._piecewise_workspace)

    def test_triton_fused_splitk_add_rmsnorm_and_fp16_evict_parity(self) -> None:
        from lite_paged_infer.kernels import (
            dequantize_weight_int4_asym_coalesced,
            quantize_weight_int4_asym_coalesced,
            quantize_weight_int8_per_channel,
            triton_fp16_fused_gate_up_silu,
            triton_fp16_linear_add_rmsnorm,
            triton_fp16_linear_evict,
            triton_fused_add_rms_norm,
            triton_w4a16_fused_gate_up_silu,
            triton_w4a16_linear,
            triton_w4a16_linear_add_rmsnorm,
            triton_w8a16_fused_gate_up_silu,
            triton_w8a16_linear,
            triton_w8a16_linear_add_rmsnorm,
        )

        torch.manual_seed(2026)
        # 1. FP16 evict_first + fused FP16/W8/W4 Gate+Up+SiLU across M=6 and M=32
        x_gu6 = torch.randn(6, 256, device="cuda", dtype=torch.float16) * 0.2
        w_gu = torch.randn(4096, 256, device="cuda", dtype=torch.float16) * 0.05
        out_evict = triton_fp16_linear_evict(x_gu6, w_gu)
        out_ref = torch.nn.functional.linear(x_gu6, w_gu)
        self.assertLess((out_evict - out_ref).abs().max().item(), 5e-3)

        g_ref, u_ref = out_ref.chunk(2, dim=-1)
        act_fp_ref = torch.nn.functional.silu(g_ref) * u_ref
        act_fp = triton_fp16_fused_gate_up_silu(x_gu6, w_gu)
        self.assertLess((act_fp - act_fp_ref).abs().max().item(), 5e-3)

        w8_gu, s8_gu = quantize_weight_int8_per_channel(w_gu)
        w8_gu_deq = w8_gu.to(torch.float16) * s8_gu[:, None]
        for m_rows in (6, 32):
            xm = torch.randn(m_rows, 256, device="cuda", dtype=torch.float16) * 0.2
            g8_r, u8_r = torch.nn.functional.linear(xm, w8_gu_deq).chunk(2, dim=-1)
            act_w8 = triton_w8a16_fused_gate_up_silu(xm, w8_gu, s8_gu)
            self.assertLess((act_w8 - (torch.nn.functional.silu(g8_r) * u8_r)).abs().max().item(), 5e-3)
            for gs in (32, 64):
                p4_g, s4_g, m4_g, tk4_g = quantize_weight_int4_asym_coalesced(
                    w_gu, group_size=gs, tile_k=128
                )
                w4_g_deq = dequantize_weight_int4_asym_coalesced(
                    p4_g, s4_g, m4_g, group_size=gs, tile_k=tk4_g
                )
                g4_r, u4_r = torch.nn.functional.linear(xm, w4_g_deq).chunk(2, dim=-1)
                act_w4 = triton_w4a16_fused_gate_up_silu(
                    xm, p4_g, s4_g, m4_g, group_size=gs, tile_k=tk4_g
                )
                self.assertLess((act_w4 - (torch.nn.functional.silu(g4_r) * u4_r)).abs().max().item(), 5e-3)

        # 2. Fused Split-K + in-place Add + RMSNorm across FP16, W8A16, and W4A16 (M=6 & M=32)
        for m_rows in (6, 32):
            for k_dim in (896, 2048):
                x = torch.randn(m_rows, k_dim, device="cuda", dtype=torch.float16) * 0.15
                w = torch.randn(896, k_dim, device="cuda", dtype=torch.float16) * 0.04
                res0 = torch.randn(m_rows, 896, device="cuda", dtype=torch.float16) * 0.2
                wn = torch.ones(896, device="cuda", dtype=torch.float16)

                # FP16 SK2/SK4 + Add+RMSNorm
                res_fp = res0.clone()
                norm_fp, res_fp_out = triton_fp16_linear_add_rmsnorm(x, w, res_fp, wn, eps=1e-6)
                norm_ref, res_ref = triton_fused_add_rms_norm(
                    torch.nn.functional.linear(x, w), res0.clone(), wn, eps=1e-6
                )
                self.assertLess((res_fp_out - res_ref).abs().max().item(), 5e-3)
                self.assertLess((norm_fp - norm_ref).abs().max().item(), 5e-3)

                # W8A16 SK2/SK4 + Add+RMSNorm + standalone Split-K linear
                w8, s8 = quantize_weight_int8_per_channel(w)
                w8_deq = w8.to(torch.float16) * s8[:, None]
                lin_w8 = triton_w8a16_linear(x, w8, s8)
                self.assertLess((lin_w8 - torch.nn.functional.linear(x, w8_deq)).abs().max().item(), 5e-3)
                res_w8 = res0.clone()
                norm_w8, res_w8_out = triton_w8a16_linear_add_rmsnorm(x, w8, s8, res_w8, wn, eps=1e-6)
                norm_w8_ref, res_w8_ref = triton_fused_add_rms_norm(
                    torch.nn.functional.linear(x, w8_deq), res0.clone(), wn, eps=1e-6
                )
                self.assertLess((res_w8_out - res_w8_ref).abs().max().item(), 5e-3)
                self.assertLess((norm_w8 - norm_w8_ref).abs().max().item(), 5e-3)

                # W4A16 SK4 + Add+RMSNorm (k_dim=2048 triggers SK4; k_dim=896 exercises fallback)
                p4, s4, m4, tk4 = quantize_weight_int4_asym_coalesced(w, group_size=32, tile_k=128)
                w4_deq = dequantize_weight_int4_asym_coalesced(p4, s4, m4, group_size=32, tile_k=tk4)
                res_w4 = res0.clone()
                norm_w4, res_w4_out = triton_w4a16_linear_add_rmsnorm(
                    x, p4, s4, m4, res_w4, wn, eps=1e-6, group_size=32, tile_k=tk4
                )
                norm_w4_ref, res_w4_ref = triton_fused_add_rms_norm(
                    torch.nn.functional.linear(x, w4_deq), res0.clone(), wn, eps=1e-6
                )
                self.assertLess((res_w4_out - res_w4_ref).abs().max().item(), 5e-3)
                self.assertLess((norm_w4 - norm_w4_ref).abs().max().item(), 5e-3)

        # 3. W4A16 BM=64 prefill path (M=96 >= 64)
        x_pf = torch.randn(96, 256, device="cuda", dtype=torch.float16) * 0.15
        w_pf = torch.randn(512, 256, device="cuda", dtype=torch.float16) * 0.04
        p_pf, s_pf, m_pf, tk_pf = quantize_weight_int4_asym_coalesced(w_pf, group_size=32, tile_k=128)
        w_pf_deq = dequantize_weight_int4_asym_coalesced(p_pf, s_pf, m_pf, group_size=32, tile_k=tk_pf)
        out_pf = triton_w4a16_linear(x_pf, p_pf, s_pf, m_pf, group_size=32, tile_k=tk_pf)
        self.assertLess((out_pf - torch.nn.functional.linear(x_pf, w_pf_deq)).abs().max().item(), 5e-3)


if __name__ == "__main__":
    unittest.main()
