from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Iterable

import torch

from lite_paged_infer.engine.request import (
    EngineRunMetrics,
    GenerationRequest,
    aggregate_metrics,
    sample_tokens,
)
from lite_paged_infer.engine.scheduler import (
    ContinuousBatchScheduler,
    ScheduledChunk,
    SchedulerConfig,
)
from lite_paged_infer.kv_cache.block_manager import BlockManager
from lite_paged_infer.kv_cache.cache_pool import PagedBatchMetadata, PagedKVCachePool
from lite_paged_infer.model.llama import DecoderCausalLM


def _pad_block_tables(
    tables: list[list[int]], device: torch.device
) -> torch.Tensor:
    if not tables:
        return torch.empty((0, 0), dtype=torch.long, device=device)
    max_len = max(len(t) for t in tables)
    padded = [t + [0] * (max_len - len(t)) for t in tables]
    return torch.tensor(padded, dtype=torch.long, device=device)


@dataclass
class _DecodeGraphEntry:
    bucket_size: int
    graph: torch.cuda.CUDAGraph
    input_ids: torch.Tensor
    position_ids: torch.Tensor
    slot_mapping: torch.Tensor
    decode_block_tables: torch.Tensor
    decode_context_lens: torch.Tensor
    sample_indices: torch.Tensor
    batch_meta: PagedBatchMetadata
    output_logits: torch.Tensor


class PagedLLMEngine:
    """Continuous-batching LLM inference engine backed by Paged KV Cache & Prefix Caching."""

    def __init__(
        self,
        model: DecoderCausalLM,
        num_blocks: int = 512,
        block_size: int = 16,
        max_num_seqs: int = 32,
        max_num_batched_tokens: int = 2048,
        enable_prefix_caching: bool = True,
        enable_chunked_prefill: bool = True,
        kv_dtype: torch.dtype | None = None,
        kv_quant: str = "none",
        use_triton: bool = False,
        use_flash_decoding: bool = True,
        use_cuda_graph: bool = True,
    ) -> None:
        self.model = model
        self.config = model.config
        first_param = next(model.parameters())
        self.device = first_param.device
        self.dtype = kv_dtype if kv_dtype is not None else first_param.dtype
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.kv_quant = kv_quant
        self.use_triton = use_triton
        self.use_flash_decoding = use_flash_decoding
        self.use_cuda_graph = bool(use_cuda_graph and use_triton and self.device.type == "cuda")
        if self.use_triton:
            from lite_paged_infer.kernels.triton_rmsnorm import TRITON_AVAILABLE

            if not TRITON_AVAILABLE or self.device.type != "cuda":
                raise RuntimeError("use_triton=True requires CUDA and the Triton package")

        self.kv_pool = PagedKVCachePool(
            config=self.config,
            num_blocks=num_blocks,
            block_size=block_size,
            device=self.device,
            dtype=self.dtype,
            kv_quant=kv_quant,
            extra_blocks=1 if self.use_cuda_graph else 0,
        )
        self.block_manager = BlockManager(
            num_blocks=num_blocks,
            block_size=block_size,
            enable_prefix_caching=enable_prefix_caching,
        )
        self.scheduler = ContinuousBatchScheduler(
            config=SchedulerConfig(
                max_num_seqs=max_num_seqs,
                max_num_batched_tokens=max_num_batched_tokens,
                enable_chunked_prefill=enable_chunked_prefill,
            ),
            block_manager=self.block_manager,
        )

        self._decode_graphs: dict[int, _DecodeGraphEntry] = {}
        self._cuda_graph_pool = torch.cuda.graph_pool_handle() if self.use_cuda_graph else None
        if self.use_cuda_graph:
            base_buckets = [1, 2, 4, 8, 12, 16, 24, 32, 48, 64]
            self._graph_buckets = sorted({b for b in base_buckets if b < max_num_seqs} | {max_num_seqs})
            self._graph_max_blocks = min(
                num_blocks, math.ceil(self.config.max_position_embeddings / block_size)
            )
            self._graph_rotary_limit = max(
                1, min(self.config.max_position_embeddings, num_blocks * block_size)
            )
            assert self.kv_pool.scratch_block_id is not None
            self._scratch_block_id = self.kv_pool.scratch_block_id
            self._scratch_slot = self._scratch_block_id * block_size
        else:
            self._graph_buckets = []
            self._graph_max_blocks = 0
            self._graph_rotary_limit = 0
            self._scratch_block_id = 0
            self._scratch_slot = 0

    def _build_batch(
        self, prefill_chunks: list[ScheduledChunk], decode_chunks: list[ScheduledChunk]
    ) -> tuple[torch.Tensor, torch.Tensor, PagedBatchMetadata, list[GenerationRequest]]:
        input_ids: list[int] = []
        position_ids: list[int] = []
        slot_mapping: list[int] = []
        sample_indices: list[int] = []
        sampled_requests: list[GenerationRequest] = []

        prefill_q_lens: list[int] = []
        prefill_kv_lens: list[int] = []
        prefill_tables: list[list[int]] = []

        decode_tables: list[list[int]] = []
        decode_context_lens: list[int] = []

        # Order: all prefill tokens first, then all decode tokens (contiguous slice split in attention).
        for chunk in prefill_chunks + decode_chunks:
            req = chunk.request
            all_tokens = req.all_token_ids
            start_pos = self.block_manager.get_num_computed_tokens(req.request_id)
            slots = self.block_manager.prepare_slots(req.request_id, all_tokens, chunk.num_tokens)
            end_pos = start_pos + chunk.num_tokens

            input_ids.extend(all_tokens[start_pos:end_pos])
            position_ids.extend(range(start_pos, end_pos))
            slot_mapping.extend(slots)

            if chunk.will_sample:
                sample_indices.append(len(input_ids) - 1)
                sampled_requests.append(req)

            block_ids = self.block_manager.get_block_ids(req.request_id)
            if chunk.is_prefill:
                prefill_q_lens.append(chunk.num_tokens)
                prefill_kv_lens.append(end_pos)
                prefill_tables.append(list(block_ids))
            else:
                decode_tables.append(list(block_ids))
                decode_context_lens.append(end_pos)

        max_pos_hint = max(position_ids) if position_ids else 0
        input_tensor = torch.tensor(input_ids, dtype=torch.long, device=self.device)
        pos_tensor = torch.tensor(position_ids, dtype=torch.long, device=self.device)
        meta = PagedBatchMetadata(
            slot_mapping=torch.tensor(slot_mapping, dtype=torch.long, device=self.device),
            sample_indices=torch.tensor(sample_indices, dtype=torch.long, device=self.device),
            prefill_q_lens=prefill_q_lens,
            prefill_kv_lens=prefill_kv_lens,
            prefill_block_tables=_pad_block_tables(prefill_tables, self.device),
            decode_block_tables=_pad_block_tables(decode_tables, self.device),
            decode_context_lens=torch.tensor(
                decode_context_lens, dtype=torch.long, device=self.device
            ),
            max_pos_hint=max_pos_hint,
        )
        return input_tensor, pos_tensor, meta, sampled_requests

    def _match_graph_bucket(self, batch_size: int) -> int | None:
        for b in self._graph_buckets:
            if b >= batch_size:
                return b
        return None

    def _get_or_capture_decode_graph(self, bucket_size: int) -> _DecodeGraphEntry:
        cached = self._decode_graphs.get(bucket_size)
        if cached is not None:
            return cached

        # Pre-expand rotary embedding cache on GPU outside CUDA Graph capture.
        dummy_pos = torch.tensor([self._graph_rotary_limit - 1], device=self.device, dtype=torch.long)
        self.model.model.rotary_emb.get_cos_sin(dummy_pos, max_pos_hint=self._graph_rotary_limit - 1)

        input_ids = torch.zeros((bucket_size,), dtype=torch.long, device=self.device)
        position_ids = torch.zeros((bucket_size,), dtype=torch.long, device=self.device)
        slot_mapping = torch.full(
            (bucket_size,), self._scratch_slot, dtype=torch.long, device=self.device
        )
        decode_block_tables = torch.full(
            (bucket_size, self._graph_max_blocks),
            self._scratch_block_id,
            dtype=torch.long,
            device=self.device,
        )
        decode_context_lens = torch.ones((bucket_size,), dtype=torch.long, device=self.device)
        sample_indices = torch.arange(bucket_size, dtype=torch.long, device=self.device)
        empty_long = torch.empty((0, 0), dtype=torch.long, device=self.device)

        meta = PagedBatchMetadata(
            slot_mapping=slot_mapping,
            sample_indices=sample_indices,
            prefill_q_lens=[],
            prefill_kv_lens=[],
            prefill_block_tables=empty_long,
            decode_block_tables=decode_block_tables,
            decode_context_lens=decode_context_lens,
            max_pos_hint=self._graph_rotary_limit - 1,
        )

        capture_stream = torch.cuda.Stream(device=self.device)
        torch.cuda.synchronize(self.device)
        with torch.cuda.stream(capture_stream):
            for _ in range(2):
                _ = self.model.forward_paged(
                    input_ids=input_ids,
                    position_ids=position_ids,
                    paged_pool=self.kv_pool,
                    batch_meta=meta,
                    use_triton=self.use_triton,
                    use_flash_decoding=self.use_flash_decoding,
                )
        capture_stream.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=self._cuda_graph_pool, stream=capture_stream):
            output_logits = self.model.forward_paged(
                input_ids=input_ids,
                position_ids=position_ids,
                paged_pool=self.kv_pool,
                batch_meta=meta,
                use_triton=self.use_triton,
                use_flash_decoding=self.use_flash_decoding,
            )
        capture_stream.synchronize()

        entry = _DecodeGraphEntry(
            bucket_size=bucket_size,
            graph=graph,
            input_ids=input_ids,
            position_ids=position_ids,
            slot_mapping=slot_mapping,
            decode_block_tables=decode_block_tables,
            decode_context_lens=decode_context_lens,
            sample_indices=sample_indices,
            batch_meta=meta,
            output_logits=output_logits,
        )
        self._decode_graphs[bucket_size] = entry
        return entry

    def _replay_decode_graph(
        self,
        bucket_size: int,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        meta: PagedBatchMetadata,
    ) -> torch.Tensor:
        entry = self._get_or_capture_decode_graph(bucket_size)
        real_b = meta.num_decode
        actual_blocks = meta.decode_block_tables.shape[1]

        entry.input_ids[:real_b].copy_(input_ids)
        entry.position_ids[:real_b].copy_(position_ids)
        entry.slot_mapping[:real_b].copy_(meta.slot_mapping)
        entry.decode_context_lens[:real_b].copy_(meta.decode_context_lens)
        if actual_blocks > 0:
            entry.decode_block_tables[:real_b, :actual_blocks].copy_(meta.decode_block_tables)
        if real_b < bucket_size:
            entry.input_ids[real_b:].zero_()
            entry.position_ids[real_b:].zero_()
            entry.slot_mapping[real_b:].fill_(self._scratch_slot)
            entry.decode_block_tables[real_b:, 0].fill_(self._scratch_block_id)
            entry.decode_context_lens[real_b:].fill_(1)

        entry.graph.replay()
        return entry.output_logits[:real_b]

    def step(self, seed: int = 0) -> list[GenerationRequest]:
        """Execute one continuous-batching iteration and return requests finished in this step."""
        sched_out = self.scheduler.schedule()
        if sched_out.is_empty:
            return []

        input_ids, position_ids, meta, sampled_requests = self._build_batch(
            sched_out.prefill_chunks, sched_out.decode_chunks
        )
        logits: torch.Tensor | None = None
        if (
            self.use_cuda_graph
            and not sched_out.prefill_chunks
            and meta.num_decode > 0
            and meta.decode_block_tables.shape[1] <= self._graph_max_blocks
            and (meta.max_pos_hint or 0) < self._graph_rotary_limit
        ):
            bucket = self._match_graph_bucket(meta.num_decode)
            if bucket is not None:
                logits = self._replay_decode_graph(bucket, input_ids, position_ids, meta)

        if logits is None:
            logits = self.model.forward_paged(
                input_ids=input_ids,
                position_ids=position_ids,
                paged_pool=self.kv_pool,
                batch_meta=meta,
                use_triton=self.use_triton,
                use_flash_decoding=self.use_flash_decoding,
            )
        gen = torch.Generator(device=self.device).manual_seed(seed)
        next_tokens = sample_tokens(
            logits, [req.sampling_params for req in sampled_requests], generator=gen
        )
        now = time.perf_counter()
        finished: list[GenerationRequest] = []
        for req, tok in zip(sampled_requests, next_tokens):
            if req.append_output_token(tok, timestamp=now, eos_token_id=self.config.eos_token_id):
                self.scheduler.finish_request(req)
                finished.append(req)
        return finished

    def generate(
        self, requests: Iterable[GenerationRequest], seed: int = 0
    ) -> EngineRunMetrics:
        """Run all requests through the continuous-batching loop and collect metrics."""
        req_list = list(requests)
        if not req_list:
            raise ValueError("requests must not be empty")

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)

        start_time = time.perf_counter()
        for req in req_list:
            req.arrival_time = start_time
            self.scheduler.add_request(req)

        util_samples: list[float] = []
        step_idx = 0
        while self.scheduler.has_unfinished_requests():
            self.step(seed=seed + step_idx)
            util_samples.append(self.block_manager.memory_utilization())
            step_idx += 1

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            peak_vram_mb = torch.cuda.max_memory_allocated(self.device) / (1024.0 * 1024.0)
        else:
            peak_vram_mb = 0.0

        total_time_s = time.perf_counter() - start_time
        allocator = self.block_manager.allocator
        hit_rate = (
            allocator.prefix_cache_hits / allocator.prefix_cache_lookups
            if allocator.prefix_cache_lookups > 0
            else 0.0
        )
        avg_util = sum(util_samples) / len(util_samples) if util_samples else 0.0

        if self.use_triton and self.kv_quant == "int8":
            engine_name = "PagedTritonInt8Engine"
        elif self.use_triton:
            engine_name = "PagedTritonEngine"
        elif self.kv_quant == "int8":
            engine_name = "PagedInt8Engine"
        else:
            engine_name = "PagedContinuousEngine"

        return aggregate_metrics(
            engine_name=engine_name,
            requests=req_list,
            total_time_s=total_time_s,
            peak_vram_mb=peak_vram_mb,
            kv_pool_allocated_mb=self.kv_pool.allocated_bytes() / (1024.0 * 1024.0),
            avg_kv_utilization=avg_util,
            prefix_cache_hit_rate=hit_rate,
        )
