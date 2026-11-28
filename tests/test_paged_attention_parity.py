import random
import unittest

import torch

from lite_paged_infer.kv_cache.block_manager import BlockManager
from lite_paged_infer.kv_cache.cache_pool import PagedBatchMetadata, PagedKVCachePool
from lite_paged_infer.model.config import ModelConfig
from lite_paged_infer.model.llama import DecoderCausalLM


class TestPagedAttentionParity(unittest.TestCase):
    def _run_parity(self, device: str, dtype: torch.dtype, atol: float) -> None:
        cfg = ModelConfig.tiny_test()
        model = DecoderCausalLM.from_random(cfg, device=device, dtype=dtype, seed=7)

        # Deliberately create fragmented free block ordering to test non-contiguous block tables
        bm = BlockManager(num_blocks=64, block_size=4, enable_prefix_caching=False)
        bm.allocator.free_blocks.clear()
        shuffled = list(range(64))
        random.Random(123).shuffle(shuffled)
        for bid in shuffled:
            bm.allocator.free_blocks[bid] = None

        kv_pool = PagedKVCachePool(cfg, num_blocks=64, block_size=4, device=device, dtype=dtype)

        prompts = [
            [11, 22, 33, 44, 55, 66, 77],       # 7 tokens
            [88, 99, 100, 101, 102],            # 5 tokens
            [120, 121, 122, 123, 124, 125, 126, 127, 128, 129],  # 10 tokens
        ]

        # Dense ground truth logits at last position and after 3 decode tokens
        dense_last_logits = []
        with torch.inference_mode():
            for p in prompts:
                inp = torch.tensor([p], dtype=torch.long, device=device)
                dense_last_logits.append(model(inp)[0, -1])

        # Step 1: Prefill seq 0 & seq 1 together in one ragged batch
        for idx in (0, 1):
            bm.allocate_sequence(f"seq_{idx}", prompts[idx])
        slots_0 = bm.prepare_slots("seq_0", prompts[0], len(prompts[0]))
        slots_1 = bm.prepare_slots("seq_1", prompts[1], len(prompts[1]))

        max_b = max(len(bm.get_block_ids("seq_0")), len(bm.get_block_ids("seq_1")))
        bt0 = bm.get_block_ids("seq_0") + [0] * (max_b - len(bm.get_block_ids("seq_0")))
        bt1 = bm.get_block_ids("seq_1") + [0] * (max_b - len(bm.get_block_ids("seq_1")))

        meta1 = PagedBatchMetadata(
            slot_mapping=torch.tensor(slots_0 + slots_1, dtype=torch.long, device=device),
            sample_indices=torch.tensor(
                [len(prompts[0]) - 1, len(prompts[0]) + len(prompts[1]) - 1],
                dtype=torch.long,
                device=device,
            ),
            prefill_q_lens=[len(prompts[0]), len(prompts[1])],
            prefill_kv_lens=[len(prompts[0]), len(prompts[1])],
            prefill_block_tables=torch.tensor([bt0, bt1], dtype=torch.long, device=device),
            decode_block_tables=torch.empty((0, 0), dtype=torch.long, device=device),
            decode_context_lens=torch.empty((0,), dtype=torch.long, device=device),
        )
        inp1 = torch.tensor(prompts[0] + prompts[1], dtype=torch.long, device=device)
        pos1 = torch.tensor(
            list(range(len(prompts[0]))) + list(range(len(prompts[1]))),
            dtype=torch.long,
            device=device,
        )
        paged_logits1 = model.forward_paged(inp1, pos1, kv_pool, meta1)

        self.assertLess((paged_logits1[0] - dense_last_logits[0]).abs().max().item(), atol)
        self.assertLess((paged_logits1[1] - dense_last_logits[1]).abs().max().item(), atol)

        # Step 2: Mixed batch! Prefill seq_2 (first chunk 6 tokens, then 4 tokens) + Decode seq_0 & seq_1!
        next_tok0 = int(paged_logits1[0].argmax().item())
        next_tok1 = int(paged_logits1[1].argmax().item())
        seq0_ext = prompts[0] + [next_tok0]
        seq1_ext = prompts[1] + [next_tok1]

        bm.allocate_sequence("seq_2", prompts[2])
        slots_2a = bm.prepare_slots("seq_2", prompts[2], 6)
        slots_0_dec = bm.prepare_slots("seq_0", seq0_ext, 1)
        slots_1_dec = bm.prepare_slots("seq_1", seq1_ext, 1)

        dec_bt0 = bm.get_block_ids("seq_0")
        dec_bt1 = bm.get_block_ids("seq_1")
        max_dec_b = max(len(dec_bt0), len(dec_bt1))
        meta2 = PagedBatchMetadata(
            slot_mapping=torch.tensor(slots_2a + slots_0_dec + slots_1_dec, dtype=torch.long, device=device),
            sample_indices=torch.tensor([6, 7], dtype=torch.long, device=device),
            prefill_q_lens=[6],
            prefill_kv_lens=[6],
            prefill_block_tables=torch.tensor([bm.get_block_ids("seq_2")], dtype=torch.long, device=device),
            decode_block_tables=torch.tensor(
                [dec_bt0 + [0] * (max_dec_b - len(dec_bt0)), dec_bt1 + [0] * (max_dec_b - len(dec_bt1))],
                dtype=torch.long,
                device=device,
            ),
            decode_context_lens=torch.tensor([len(seq0_ext), len(seq1_ext)], dtype=torch.long, device=device),
        )
        inp2 = torch.tensor(prompts[2][:6] + [next_tok0, next_tok1], dtype=torch.long, device=device)
        pos2 = torch.tensor(list(range(6)) + [len(prompts[0]), len(prompts[1])], dtype=torch.long, device=device)
        paged_logits2 = model.forward_paged(inp2, pos2, kv_pool, meta2)

        with torch.inference_mode():
            dense0_step2 = model(torch.tensor([seq0_ext], dtype=torch.long, device=device))[0, -1]
            dense1_step2 = model(torch.tensor([seq1_ext], dtype=torch.long, device=device))[0, -1]
        self.assertLess((paged_logits2[0] - dense0_step2).abs().max().item(), atol)
        self.assertLess((paged_logits2[1] - dense1_step2).abs().max().item(), atol)

        # Step 3: Finish chunked prefill of seq_2 (remaining 4 tokens, prefix_len=6)
        slots_2b = bm.prepare_slots("seq_2", prompts[2], 4)
        meta3 = PagedBatchMetadata(
            slot_mapping=torch.tensor(slots_2b, dtype=torch.long, device=device),
            sample_indices=torch.tensor([3], dtype=torch.long, device=device),
            prefill_q_lens=[4],
            prefill_kv_lens=[10],
            prefill_block_tables=torch.tensor([bm.get_block_ids("seq_2")], dtype=torch.long, device=device),
            decode_block_tables=torch.empty((0, 0), dtype=torch.long, device=device),
            decode_context_lens=torch.empty((0,), dtype=torch.long, device=device),
        )
        inp3 = torch.tensor(prompts[2][6:], dtype=torch.long, device=device)
        pos3 = torch.tensor(list(range(6, 10)), dtype=torch.long, device=device)
        paged_logits3 = model.forward_paged(inp3, pos3, kv_pool, meta3)
        self.assertLess((paged_logits3[0] - dense_last_logits[2]).abs().max().item(), atol)

    def test_parity_cpu_fp32(self) -> None:
        self._run_parity(device="cpu", dtype=torch.float32, atol=1e-5)

    def test_parity_cuda_fp16(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")
        self._run_parity(device="cuda", dtype=torch.float16, atol=5e-3)


if __name__ == "__main__":
    unittest.main()
