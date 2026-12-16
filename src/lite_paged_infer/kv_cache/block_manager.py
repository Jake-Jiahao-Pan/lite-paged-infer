from __future__ import annotations

import hashlib
import math
import struct
from collections import OrderedDict
from dataclasses import dataclass, field


def _hash_block_tokens(parent_hash: bytes | None, token_ids: list[int]) -> bytes:
    """Compute a deterministic 128-bit rolling prefix hash for a full KV block."""
    hasher = hashlib.blake2b(digest_size=16)
    if parent_hash is not None:
        hasher.update(parent_hash)
    else:
        hasher.update(b"\x00" * 16)
    hasher.update(struct.pack(f"<{len(token_ids)}q", *token_ids))
    return hasher.digest()


@dataclass
class SequenceBlockTable:
    """Logical-to-physical block mapping and token progress for a single sequence."""

    seq_id: str
    block_ids: list[int] = field(default_factory=list)
    block_hashes: list[bytes | None] = field(default_factory=list)
    num_computed_tokens: int = 0
    num_cached_tokens: int = 0
    num_hashed_blocks: int = 0

    def reset(self) -> None:
        self.block_ids.clear()
        self.block_hashes.clear()
        self.num_computed_tokens = 0
        self.num_cached_tokens = 0
        self.num_hashed_blocks = 0


class BlockAllocator:
    """Physical KV block pool with reference counting and LRU prefix cache eviction."""

    def __init__(
        self,
        num_blocks: int,
        block_size: int,
        enable_prefix_caching: bool = True,
    ) -> None:
        if num_blocks <= 0:
            raise ValueError(f"num_blocks must be positive, got {num_blocks}")
        if block_size <= 0:
            raise ValueError(f"block_size must be positive, got {block_size}")

        self.num_blocks = num_blocks
        self.block_size = block_size
        self.enable_prefix_caching = enable_prefix_caching

        self.free_blocks: OrderedDict[int, None] = OrderedDict(
            (block_id, None) for block_id in range(num_blocks)
        )
        self.ref_counts: list[int] = [0] * num_blocks
        self.block_to_hash: dict[int, bytes] = {}
        self.hash_to_block: dict[bytes, int] = {}

        # Observability counters for memory & prefix caching benchmarks
        self.total_allocations = 0
        self.prefix_cache_lookups = 0
        self.prefix_cache_hits = 0
        self.evictions = 0

    @property
    def num_free_blocks(self) -> int:
        return len(self.free_blocks)

    @property
    def num_active_blocks(self) -> int:
        return self.num_blocks - len(self.free_blocks)

    def allocate(self) -> int:
        """Allocate one physical block from the LRU free list, evicting stale hash if needed."""
        if not self.free_blocks:
            raise RuntimeError("Out of physical KV cache blocks")
        block_id, _ = self.free_blocks.popitem(last=False)
        old_hash = self.block_to_hash.pop(block_id, None)
        if old_hash is not None:
            if self.hash_to_block.get(old_hash) == block_id:
                self.hash_to_block.pop(old_hash, None)
            self.evictions += 1
        self.ref_counts[block_id] = 1
        self.total_allocations += 1
        return block_id

    def touch(self, block_id: int) -> None:
        """Pin an existing block (increment ref_count and resurrect from free list if unpinned)."""
        if self.ref_counts[block_id] == 0:
            self.free_blocks.pop(block_id)
        self.ref_counts[block_id] += 1

    def free(self, block_id: int) -> None:
        """Decrement ref_count; return block to LRU tail when ref_count reaches 0."""
        if self.ref_counts[block_id] <= 0:
            raise RuntimeError(f"Double free detected on physical block {block_id}")
        self.ref_counts[block_id] -= 1
        if self.ref_counts[block_id] == 0:
            self.free_blocks[block_id] = None

    def lookup_cached_block(self, content_hash: bytes) -> int | None:
        if not self.enable_prefix_caching:
            return None
        self.prefix_cache_lookups += 1
        block_id = self.hash_to_block.get(content_hash)
        if block_id is not None:
            self.prefix_cache_hits += 1
        return block_id

    def register_hash(self, block_id: int, content_hash: bytes) -> None:
        """Register a fully populated block in the prefix cache if not already tracked."""
        if not self.enable_prefix_caching:
            return
        if block_id in self.block_to_hash:
            return
        if content_hash in self.hash_to_block:
            return
        self.block_to_hash[block_id] = content_hash
        self.hash_to_block[content_hash] = block_id


class BlockManager:
    """High-level logical-to-physical KV block manager supporting prefix sharing & preemption."""

    def __init__(
        self,
        num_blocks: int,
        block_size: int = 16,
        enable_prefix_caching: bool = True,
    ) -> None:
        self.block_size = block_size
        self.allocator = BlockAllocator(
            num_blocks=num_blocks,
            block_size=block_size,
            enable_prefix_caching=enable_prefix_caching,
        )
        self.tables: dict[str, SequenceBlockTable] = {}

    @property
    def num_free_blocks(self) -> int:
        return self.allocator.num_free_blocks

    @property
    def num_total_blocks(self) -> int:
        return self.allocator.num_blocks

    def _compute_prefix_plan(
        self, token_ids: list[int]
    ) -> tuple[list[int], list[bytes | None], int, int]:
        """Determine reusable cached prefix blocks and free-pool cost without mutating state."""
        total_len = len(token_ids)
        total_blocks = math.ceil(total_len / self.block_size)
        if not self.allocator.enable_prefix_caching or total_len <= 1:
            return [], [], total_blocks, total_blocks

        # Keep at least the final token uncached so a prefill forward always produces next-token logits
        # and never mutates a shared read-only prefix block.
        max_reusable_blocks = (total_len - 1) // self.block_size
        matched_blocks: list[int] = []
        matched_hashes: list[bytes | None] = []
        free_resurrections = 0
        parent_hash: bytes | None = None

        for blk_idx in range(max_reusable_blocks):
            start = blk_idx * self.block_size
            chunk = token_ids[start : start + self.block_size]
            blk_hash = _hash_block_tokens(parent_hash, chunk)
            hit_block = self.allocator.hash_to_block.get(blk_hash)
            if hit_block is None:
                break
            if self.allocator.ref_counts[hit_block] == 0:
                free_resurrections += 1
            matched_blocks.append(hit_block)
            matched_hashes.append(blk_hash)
            parent_hash = blk_hash

        fresh_blocks = total_blocks - len(matched_blocks)
        free_consumed = fresh_blocks + free_resurrections
        return matched_blocks, matched_hashes, fresh_blocks, free_consumed

    def can_allocate_sequence(self, token_ids: list[int]) -> bool:
        _, _, _, free_consumed = self._compute_prefix_plan(token_ids)
        return self.allocator.num_free_blocks >= free_consumed

    def allocate_sequence(self, seq_id: str, token_ids: list[int]) -> SequenceBlockTable:
        """Allocate initial blocks (reusing prefix cache hits) for a sequence entering RUNNING."""
        if seq_id in self.tables:
            raise ValueError(f"Sequence {seq_id} already has an allocated block table")

        table = SequenceBlockTable(seq_id=seq_id)
        if self.allocator.enable_prefix_caching and len(token_ids) > 1:
            max_reusable_blocks = (len(token_ids) - 1) // self.block_size
            parent_hash: bytes | None = None
            for blk_idx in range(max_reusable_blocks):
                start = blk_idx * self.block_size
                chunk = token_ids[start : start + self.block_size]
                blk_hash = _hash_block_tokens(parent_hash, chunk)
                hit_block = self.allocator.lookup_cached_block(blk_hash)
                if hit_block is None:
                    break
                self.allocator.touch(hit_block)
                table.block_ids.append(hit_block)
                table.block_hashes.append(blk_hash)
                parent_hash = blk_hash

        table.num_cached_tokens = len(table.block_ids) * self.block_size
        table.num_computed_tokens = table.num_cached_tokens
        table.num_hashed_blocks = len(table.block_hashes)
        self.tables[seq_id] = table
        return table

    def can_append_tokens(self, seq_id: str, target_total_tokens: int) -> bool:
        table = self.tables[seq_id]
        needed_blocks = math.ceil(target_total_tokens / self.block_size)
        additional = max(0, needed_blocks - len(table.block_ids))
        return self.allocator.num_free_blocks >= additional

    def prepare_slots(
        self,
        seq_id: str,
        all_token_ids: list[int],
        num_new_tokens: int,
        register_hashes: bool = True,
    ) -> list[int]:
        """Allocate blocks for [num_computed_tokens, target_len) and return physical slot IDs."""
        table = self.tables[seq_id]
        start_pos = table.num_computed_tokens
        target_len = start_pos + num_new_tokens
        if target_len > len(all_token_ids):
            raise ValueError(
                f"target_len ({target_len}) exceeds known token_ids ({len(all_token_ids)})"
            )

        needed_blocks = math.ceil(target_len / self.block_size)
        while len(table.block_ids) < needed_blocks:
            blk_id = self.allocator.allocate()
            table.block_ids.append(blk_id)
            table.block_hashes.append(None)

        slots = [
            table.block_ids[pos // self.block_size] * self.block_size + (pos % self.block_size)
            for pos in range(start_pos, target_len)
        ]

        prev_full_blocks = table.num_hashed_blocks
        new_full_blocks = target_len // self.block_size
        if (
            register_hashes
            and self.allocator.enable_prefix_caching
            and new_full_blocks > prev_full_blocks
        ):
            parent_hash = table.block_hashes[prev_full_blocks - 1] if prev_full_blocks > 0 else None
            for blk_idx in range(prev_full_blocks, new_full_blocks):
                start = blk_idx * self.block_size
                chunk = all_token_ids[start : start + self.block_size]
                blk_hash = _hash_block_tokens(parent_hash, chunk)
                table.block_hashes[blk_idx] = blk_hash
                self.allocator.register_hash(table.block_ids[blk_idx], blk_hash)
                parent_hash = blk_hash
            table.num_hashed_blocks = new_full_blocks

        table.num_computed_tokens = target_len
        return slots

    def prepare_next_decode_slot(self, seq_id: str) -> int:
        """Allocate slot for the next decode token without requiring all_token_ids values."""
        table = self.tables[seq_id]
        pos = table.num_computed_tokens
        needed_blocks = (pos + self.block_size) // self.block_size
        while len(table.block_ids) < needed_blocks:
            blk_id = self.allocator.allocate()
            table.block_ids.append(blk_id)
            table.block_hashes.append(None)
        table.num_computed_tokens = pos + 1
        return table.block_ids[pos // self.block_size] * self.block_size + (pos % self.block_size)

    def sync_prefix_hashes(self, seq_id: str, all_token_ids: list[int]) -> None:
        """Register hashes for any newly completed blocks once in-flight token IDs land on CPU."""
        if not self.allocator.enable_prefix_caching:
            return
        table = self.tables.get(seq_id)
        if table is None:
            return
        full_blocks = min(table.num_computed_tokens, len(all_token_ids)) // self.block_size
        if full_blocks <= table.num_hashed_blocks:
            return
        parent_hash = (
            table.block_hashes[table.num_hashed_blocks - 1] if table.num_hashed_blocks > 0 else None
        )
        for blk_idx in range(table.num_hashed_blocks, full_blocks):
            start = blk_idx * self.block_size
            chunk = all_token_ids[start : start + self.block_size]
            blk_hash = _hash_block_tokens(parent_hash, chunk)
            table.block_hashes[blk_idx] = blk_hash
            self.allocator.register_hash(table.block_ids[blk_idx], blk_hash)
            parent_hash = blk_hash
        table.num_hashed_blocks = full_blocks

    def rollback_tokens(self, seq_id: str, new_computed_tokens: int) -> None:
        """Rewind computed KV pointer after speculative draft rejection without freeing active prefix."""
        table = self.tables[seq_id]
        table.num_computed_tokens = new_computed_tokens
        needed_blocks = math.ceil(max(0, new_computed_tokens) / self.block_size)
        if not self.allocator.enable_prefix_caching:
            while len(table.block_ids) > needed_blocks:
                blk_id = table.block_ids.pop()
                table.block_hashes.pop()
                self.allocator.free(blk_id)

    def free_sequence(self, seq_id: str) -> None:
        """Release all physical blocks belonging to a finished or preempted sequence."""
        table = self.tables.pop(seq_id, None)
        if table is None:
            return
        for blk_id in table.block_ids:
            self.allocator.free(blk_id)
        table.reset()

    def get_block_ids(self, seq_id: str) -> list[int]:
        return self.tables[seq_id].block_ids

    def get_num_computed_tokens(self, seq_id: str) -> int:
        return self.tables[seq_id].num_computed_tokens

    def get_num_cached_tokens(self, seq_id: str) -> int:
        return self.tables[seq_id].num_cached_tokens

    def memory_utilization(self) -> float:
        return self.allocator.num_active_blocks / self.allocator.num_blocks
