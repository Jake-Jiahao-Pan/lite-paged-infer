import unittest

from lite_paged_infer.kv_cache.block_manager import BlockManager


class TestBlockManager(unittest.TestCase):
    def test_allocate_prepare_and_free(self) -> None:
        bm = BlockManager(num_blocks=8, block_size=4, enable_prefix_caching=False)
        tokens = list(range(10))  # needs 3 blocks (4 + 4 + 2)
        self.assertTrue(bm.can_allocate_sequence(tokens))

        table = bm.allocate_sequence("seq_0", tokens)
        self.assertEqual(table.num_cached_tokens, 0)
        slots = bm.prepare_slots("seq_0", tokens, num_new_tokens=10)
        self.assertEqual(len(slots), 10)
        self.assertEqual(len(bm.get_block_ids("seq_0")), 3)
        self.assertEqual(bm.num_free_blocks, 5)

        # Append 2 tokens into remaining slots of block 2 (no extra physical block needed)
        tokens.extend([10, 11])
        self.assertTrue(bm.can_append_tokens("seq_0", 12))
        more_slots = bm.prepare_slots("seq_0", tokens, num_new_tokens=2)
        self.assertEqual(len(more_slots), 2)
        self.assertEqual(bm.num_free_blocks, 5)

        # Append 1 more token -> triggers allocation of 4th physical block
        tokens.append(12)
        self.assertTrue(bm.can_append_tokens("seq_0", 13))
        bm.prepare_slots("seq_0", tokens, num_new_tokens=1)
        self.assertEqual(bm.num_free_blocks, 4)

        bm.free_sequence("seq_0")
        self.assertEqual(bm.num_free_blocks, 8)
        self.assertEqual(bm.memory_utilization(), 0.0)

    def test_prefix_cache_sharing_and_lru_eviction(self) -> None:
        bm = BlockManager(num_blocks=6, block_size=4, enable_prefix_caching=True)
        shared_prefix = [10, 20, 30, 40, 50, 60, 70, 80]  # 2 full blocks

        # Sequence 1 populates the two prefix blocks + 1 suffix block
        seq1 = shared_prefix + [91, 92]
        bm.allocate_sequence("s1", seq1)
        bm.prepare_slots("s1", seq1, len(seq1))
        s1_blocks = list(bm.get_block_ids("s1"))
        self.assertEqual(bm.num_free_blocks, 3)

        # Sequence 2 shares the exact same 8-token prefix while s1 is still active
        seq2 = shared_prefix + [99, 100]
        bm.allocate_sequence("s2", seq2)
        self.assertEqual(bm.get_num_cached_tokens("s2"), 8)
        self.assertEqual(bm.get_block_ids("s2")[:2], s1_blocks[:2])
        self.assertEqual(bm.allocator.ref_counts[s1_blocks[0]], 2)
        self.assertEqual(bm.allocator.ref_counts[s1_blocks[1]], 2)
        bm.prepare_slots("s2", seq2, len(seq2) - 8)
        self.assertEqual(bm.num_free_blocks, 2)

        # Free both sequences; cached blocks remain searchable in LRU free pool
        bm.free_sequence("s1")
        bm.free_sequence("s2")
        self.assertEqual(bm.num_free_blocks, 6)

        # Sequence 3 resurrects the prefix blocks from the free pool
        seq3 = shared_prefix + [101]
        self.assertTrue(bm.can_allocate_sequence(seq3))
        bm.allocate_sequence("s3", seq3)
        self.assertEqual(bm.get_num_cached_tokens("s3"), 8)
        self.assertEqual(bm.get_block_ids("s3")[:2], s1_blocks[:2])
        bm.prepare_slots("s3", seq3, 1)
        self.assertEqual(bm.num_free_blocks, 3)
        bm.free_sequence("s3")

        # Exhaust all 6 blocks with completely disjoint tokens -> LRU evicts old cached blocks
        bm.allocate_sequence("s4", list(range(1000, 1024)))
        bm.prepare_slots("s4", list(range(1000, 1024)), 24)
        self.assertEqual(bm.num_free_blocks, 0)
        self.assertGreater(bm.allocator.evictions, 0)
        bm.free_sequence("s4")

        # Old prefix must now miss cleanly
        bm.allocate_sequence("s5", seq1)
        self.assertEqual(bm.get_num_cached_tokens("s5"), 0)


if __name__ == "__main__":
    unittest.main()
