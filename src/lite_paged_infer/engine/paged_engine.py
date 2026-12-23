from __future__ import annotations

from dataclasses import dataclass
import gc
import math
import time
from typing import Any, Iterable, Sequence

import numpy as np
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
    SchedulerOutput,
)
from lite_paged_infer.kernels import triton_patch_next_input_ids
from lite_paged_infer.kv_cache.block_manager import BlockManager
from lite_paged_infer.kv_cache.cache_pool import (
    PagedBatchMetadata,
    PagedKVCachePool,
    paged_attention_varlen,
)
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
    gpu_scalars: torch.Tensor          # [5, bucket_size] (input_ids, pos_ids, slot_map, ctx_lens, patch_src)
    host_scalars: list[torch.Tensor]   # double-buffered pinned [5, bucket_size]
    np_scalars: list[Any]
    input_ids: torch.Tensor
    position_ids: torch.Tensor
    slot_mapping: torch.Tensor
    decode_block_tables: torch.Tensor
    host_block_tables: list[torch.Tensor]  # double-buffered pinned [bucket_size, max_blocks]
    np_block_tables: list[Any]
    decode_context_lens: torch.Tensor
    patch_src_row: torch.Tensor
    sample_indices: torch.Tensor
    batch_meta: PagedBatchMetadata
    output_logits: torch.Tensor | None
    output_argmax: torch.Tensor
    prev_real_b: list[int]             # tracked per double buffer


@dataclass
class _PiecewiseWorkspace:
    max_tokens: int
    max_seqs: int
    max_blocks: int
    gpu_scalars: torch.Tensor          # [3, max_tokens]
    host_scalars: torch.Tensor         # [3, max_tokens] pinned
    np_scalars: Any
    gpu_q: torch.Tensor
    gpu_attn_out: torch.Tensor
    gpu_residual: torch.Tensor
    gpu_cos: torch.Tensor
    gpu_sin: torch.Tensor
    gpu_hidden: torch.Tensor
    gpu_sample_idx: torch.Tensor       # [max_seqs]
    host_sample_idx: torch.Tensor
    np_sample_idx: Any
    gpu_p_meta: torch.Tensor           # [3, max_seqs] (q_starts, q_lens, kv_lens)
    host_p_meta: torch.Tensor
    np_p_meta: Any
    gpu_p_bt: torch.Tensor             # [max_seqs, max_blocks]
    host_p_bt: torch.Tensor
    np_p_bt: Any
    gpu_d_bt: torch.Tensor             # [max_seqs, max_blocks]
    host_d_bt: torch.Tensor
    np_d_bt: Any
    gpu_d_ctx: torch.Tensor            # [max_seqs]
    host_d_ctx: torch.Tensor
    np_d_ctx: Any
    prev_real_t: int


@dataclass
class _PiecewiseGraphEntry:
    bucket_tokens: int
    head_graph: torch.cuda.CUDAGraph
    mid_graphs: list[torch.cuda.CUDAGraph]
    tail_graph: torch.cuda.CUDAGraph


@dataclass
class _AsyncDecodeInFlight:
    entry: _DecodeGraphEntry
    sampled_requests: list[GenerationRequest]
    real_b: int
    buf_idx: int
    event: torch.cuda.Event


@dataclass
class _SampleTarget:
    request: GenerationRequest
    start_pos: int
    count: int
    draft_tokens: list[int]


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
        weight_quant: str = "none",
        awq_group_size: int = 32,
        awq_calibration_tokens: Sequence[Sequence[int]] | None = None,
        awq_quantize_lm_head: bool = True,
        speculative_draft_tokens: int = 0,
        use_triton: bool = False,
        use_flash_decoding: bool = True,
        use_cuda_graph: bool = True,
    ) -> None:
        if weight_quant not in ("none", "int8", "int4_awq"):
            raise ValueError(
                f"Unsupported weight_quant={weight_quant!r}, expected 'none', 'int8', or 'int4_awq'"
            )
        self.model = model
        self.model.prepare_hadamard_o_proj(kv_quant == "int8_had")
        if weight_quant == "int4_awq" or self.model.weight_quant == "int4_awq":
            self.model.quantize_weights_int4_awq(
                calibration_token_ids=awq_calibration_tokens,
                group_size=awq_group_size,
                quantize_lm_head=awq_quantize_lm_head,
            )
            if next(model.parameters()).device.type == "cuda":
                torch.cuda.empty_cache()
        elif weight_quant == "int8" or self.model.weight_quant == "int8":
            self.model.quantize_weights_int8()
            if next(model.parameters()).device.type == "cuda":
                torch.cuda.empty_cache()
        else:
            self.model.pack_fused_weights()

        self.config = model.config
        first_param = next(model.parameters())
        self.device = first_param.device
        self.dtype = kv_dtype if kv_dtype is not None else first_param.dtype
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.kv_quant = kv_quant
        self.weight_quant = self.model.weight_quant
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
                speculative_draft_tokens=speculative_draft_tokens,
            ),
            block_manager=self.block_manager,
        )
        self.speculative_draft_tokens = speculative_draft_tokens
        self.speculative_drafted = 0
        self.speculative_accepted = 0
        self._step_generator = torch.Generator(device=self.device)

        assert self.config.head_dim is not None
        self._had_folded_triton = (
            kv_quant == "int8_had"
            and use_triton
            and self.model.model.activation_dtype in (torch.float16, torch.bfloat16)
            and self.config.head_dim >= 32
            and self.kv_pool.num_scale_groups > 1
        )

        self._decode_graphs: dict[int, _DecodeGraphEntry] = {}
        self._sampling_decode_graphs: dict[int, _DecodeGraphEntry] = {}
        self._piecewise_workspace: _PiecewiseWorkspace | None = None
        self._piecewise_graphs: dict[int, _PiecewiseGraphEntry] = {}
        self._cuda_graph_pool = torch.cuda.graph_pool_handle() if self.use_cuda_graph else None

        if self.use_cuda_graph:
            base_buckets = (
                [2, 4, 6, 8, 12, 16, 24, 32, 48, 64] if max_num_seqs >= 2 else [1]
            )
            self._graph_buckets = sorted({b for b in base_buckets if b < max_num_seqs} | {max_num_seqs})
            pw_enabled = (
                (kv_quant != "int8_had" or self._had_folded_triton)
                and block_size >= 16
                and (block_size & (block_size - 1) == 0)
            )
            self._piecewise_buckets = (
                [b for b in (32, 64, 128, 256, 384, 512, 1024, 1408, 1536) if b <= max_num_batched_tokens]
                if pw_enabled
                else []
            )
            self._graph_max_blocks = min(
                num_blocks, math.ceil(self.config.max_position_embeddings / block_size)
            )
            self._graph_rotary_limit = max(
                1, min(self.config.max_position_embeddings, num_blocks * block_size)
            )
            assert self.kv_pool.scratch_block_id is not None
            self._scratch_block_id = self.kv_pool.scratch_block_id
            self._scratch_slot = self._scratch_block_id * block_size
            self._async_pinned_tokens = [
                self._alloc_pinned_host((max_num_seqs,), dtype=torch.long),
                self._alloc_pinned_host((max_num_seqs,), dtype=torch.long),
            ]
            self._async_np_tokens = [t.numpy() for t in self._async_pinned_tokens]
            self._async_events = [torch.cuda.Event(), torch.cuda.Event()]
        else:
            self._graph_buckets = []
            self._piecewise_buckets = []
            self._graph_max_blocks = 0
            self._graph_rotary_limit = 0
            self._scratch_block_id = 0
            self._scratch_slot = 0
            self._async_pinned_tokens = []
            self._async_np_tokens = []
            self._async_events = []

    def _alloc_pinned_host(self, shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
        if self.device.type == "cuda":
            try:
                return torch.empty(shape, dtype=dtype, pin_memory=True)
            except RuntimeError:
                pass
        return torch.empty(shape, dtype=dtype)

    def warmup_cuda_graphs(self) -> None:
        """Pre-capture all decode and piecewise CUDA graphs outside timed serving loops."""
        if not self.use_cuda_graph:
            return
        for bucket in self._graph_buckets:
            self._get_or_capture_decode_graph(bucket)
        for t_bucket in self._piecewise_buckets:
            self._get_or_capture_piecewise_graph(t_bucket)

    def close(self) -> None:
        """Explicitly release captured CUDA graphs and private memory pools."""
        self._decode_graphs.clear()
        self._sampling_decode_graphs.clear()
        self._piecewise_graphs.clear()
        self._piecewise_workspace = None
        self._cuda_graph_pool = None
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            torch.cuda.empty_cache()

    def __enter__(self) -> "PagedLLMEngine":
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.close()

    def _prepare_chunk_inputs(
        self, chunk: ScheduledChunk
    ) -> tuple[list[int], int, list[int], list[int]]:
        req = chunk.request
        all_tokens = req.all_token_ids
        start_pos = self.block_manager.get_num_computed_tokens(req.request_id)
        if chunk.draft_tokens:
            verify_tokens = all_tokens[start_pos : start_pos + 1] + chunk.draft_tokens
            slots = self.block_manager.prepare_slots(
                req.request_id,
                all_tokens + chunk.draft_tokens,
                chunk.num_tokens,
                register_hashes=False,
            )
            return verify_tokens, start_pos, slots, chunk.draft_tokens
        end_pos = start_pos + chunk.num_tokens
        slots = self.block_manager.prepare_slots(req.request_id, all_tokens, chunk.num_tokens)
        return all_tokens[start_pos:end_pos], start_pos, slots, []

    def _build_batch(
        self, prefill_chunks: list[ScheduledChunk], decode_chunks: list[ScheduledChunk]
    ) -> tuple[torch.Tensor, torch.Tensor, PagedBatchMetadata, list[_SampleTarget]]:
        input_ids: list[int] = []
        position_ids: list[int] = []
        slot_mapping: list[int] = []
        sample_indices: list[int] = []
        sample_targets: list[_SampleTarget] = []

        prefill_q_lens: list[int] = []
        prefill_kv_lens: list[int] = []
        prefill_tables: list[list[int]] = []

        decode_tables: list[list[int]] = []
        decode_context_lens: list[int] = []

        # Order: all prefill tokens first, then all decode tokens (contiguous slice split in attention).
        for chunk in prefill_chunks + decode_chunks:
            req = chunk.request
            chunk_tokens, start_pos, slots, drafts = self._prepare_chunk_inputs(chunk)
            end_pos = start_pos + chunk.num_tokens

            input_ids.extend(chunk_tokens)
            position_ids.extend(range(start_pos, end_pos))
            slot_mapping.extend(slots)

            if chunk.will_sample:
                if drafts:
                    first_idx = len(input_ids) - chunk.num_tokens
                    sample_indices.extend(range(first_idx, len(input_ids)))
                    sample_targets.append(
                        _SampleTarget(
                            request=req,
                            start_pos=start_pos,
                            count=chunk.num_tokens,
                            draft_tokens=list(drafts),
                        )
                    )
                else:
                    sample_indices.append(len(input_ids) - 1)
                    sample_targets.append(
                        _SampleTarget(request=req, start_pos=start_pos, count=1, draft_tokens=[])
                    )

            block_ids = self.block_manager.get_block_ids(req.request_id)
            if chunk.is_prefill:
                prefill_q_lens.append(chunk.num_tokens)
                prefill_kv_lens.append(end_pos)
                prefill_tables.append(list(block_ids))
            else:
                decode_tables.append(list(block_ids))
                decode_context_lens.append(end_pos)

        max_pos_hint = max(position_ids) if position_ids else 0
        all_decode_sampled = (
            not prefill_chunks
            and len(decode_chunks) > 0
            and len(sample_indices) == len(decode_chunks)
        )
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
            all_decode_sampled=all_decode_sampled,
        )
        return input_tensor, pos_tensor, meta, sample_targets

    def _match_graph_bucket(self, batch_size: int) -> int | None:
        for b in self._graph_buckets:
            if b >= batch_size:
                return b
        return None

    def _get_or_capture_decode_graph(
        self, bucket_size: int, greedy_only: bool = True
    ) -> _DecodeGraphEntry:
        cache = self._decode_graphs if greedy_only else self._sampling_decode_graphs
        cached = cache.get(bucket_size)
        if cached is not None:
            return cached

        act_dtype = self.model.model.activation_dtype
        dummy_pos = torch.tensor([self._graph_rotary_limit - 1], device=self.device, dtype=torch.long)
        self.model.model.rotary_emb.get_cos_sin(
            dummy_pos,
            max_pos_hint=self._graph_rotary_limit - 1,
            dtype=act_dtype,
        )

        gpu_scalars = torch.zeros((5, bucket_size), dtype=torch.long, device=self.device)
        input_ids = gpu_scalars[0]
        position_ids = gpu_scalars[1]
        slot_mapping = gpu_scalars[2]
        decode_context_lens = gpu_scalars[3]
        patch_src_row = gpu_scalars[4]
        slot_mapping.fill_(self._scratch_slot)
        decode_context_lens.fill_(1)
        patch_src_row.fill_(-1)

        host_scalars: list[torch.Tensor] = []
        host_block_tables: list[torch.Tensor] = []
        for _ in range(2):
            hs = self._alloc_pinned_host((5, bucket_size), dtype=torch.long)
            hs.zero_()
            hs[2].fill_(self._scratch_slot)
            hs[3].fill_(1)
            hs[4].fill_(-1)
            host_scalars.append(hs)

            hbt = self._alloc_pinned_host((bucket_size, self._graph_max_blocks), dtype=torch.long)
            hbt.fill_(self._scratch_block_id)
            host_block_tables.append(hbt)

        decode_block_tables = torch.full(
            (bucket_size, self._graph_max_blocks),
            self._scratch_block_id,
            dtype=torch.long,
            device=self.device,
        )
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
            all_decode_sampled=True,
        )

        capture_stream = torch.cuda.Stream(device=self.device)
        torch.cuda.synchronize(self.device)
        with torch.cuda.stream(capture_stream):
            for _ in range(2):
                if greedy_only:
                    _ = self.model.forward_paged_argmax(
                        input_ids=input_ids,
                        position_ids=position_ids,
                        paged_pool=self.kv_pool,
                        batch_meta=meta,
                        use_triton=self.use_triton,
                        use_flash_decoding=self.use_flash_decoding,
                    )
                else:
                    logits_w = self.model.forward_paged(
                        input_ids=input_ids,
                        position_ids=position_ids,
                        paged_pool=self.kv_pool,
                        batch_meta=meta,
                        use_triton=self.use_triton,
                        use_flash_decoding=self.use_flash_decoding,
                    )
                    _ = torch.argmax(logits_w, dim=-1)
        capture_stream.synchronize()

        graph = torch.cuda.CUDAGraph()
        output_logits: torch.Tensor | None = None
        with torch.cuda.graph(graph, pool=self._cuda_graph_pool, stream=capture_stream):
            if greedy_only:
                output_argmax = self.model.forward_paged_argmax(
                    input_ids=input_ids,
                    position_ids=position_ids,
                    paged_pool=self.kv_pool,
                    batch_meta=meta,
                    use_triton=self.use_triton,
                    use_flash_decoding=self.use_flash_decoding,
                )
            else:
                output_logits = self.model.forward_paged(
                    input_ids=input_ids,
                    position_ids=position_ids,
                    paged_pool=self.kv_pool,
                    batch_meta=meta,
                    use_triton=self.use_triton,
                    use_flash_decoding=self.use_flash_decoding,
                )
                output_argmax = torch.argmax(output_logits, dim=-1)
        capture_stream.synchronize()

        entry = _DecodeGraphEntry(
            bucket_size=bucket_size,
            graph=graph,
            gpu_scalars=gpu_scalars,
            host_scalars=host_scalars,
            np_scalars=[t.numpy() for t in host_scalars],
            input_ids=input_ids,
            position_ids=position_ids,
            slot_mapping=slot_mapping,
            decode_block_tables=decode_block_tables,
            host_block_tables=host_block_tables,
            np_block_tables=[t.numpy() for t in host_block_tables],
            decode_context_lens=decode_context_lens,
            patch_src_row=patch_src_row,
            sample_indices=sample_indices,
            batch_meta=meta,
            output_logits=output_logits,
            output_argmax=output_argmax,
            prev_real_b=[bucket_size, bucket_size],
        )
        cache[bucket_size] = entry
        return entry

    def _run_decode_graph_fast(
        self,
        bucket_size: int,
        decode_chunks: list[ScheduledChunk],
        seed: int,
    ) -> tuple[list[int], list[GenerationRequest]]:
        all_greedy = all(c.request.sampling_params.temperature <= 0.0 for c in decode_chunks)
        entry = self._get_or_capture_decode_graph(bucket_size, greedy_only=all_greedy)
        real_b = len(decode_chunks)
        bm = self.block_manager

        np_s = entry.np_scalars[0]
        np_bt = entry.np_block_tables[0]
        sampled_requests: list[GenerationRequest] = []

        for row, chunk in enumerate(decode_chunks):
            req = chunk.request
            all_tokens = req.all_token_ids
            start_pos = bm.get_num_computed_tokens(req.request_id)
            slots = bm.prepare_slots(req.request_id, all_tokens, 1)
            np_s[0, row] = all_tokens[start_pos]
            np_s[1, row] = start_pos
            np_s[2, row] = slots[0]
            np_s[3, row] = start_pos + 1

            block_ids = bm.get_block_ids(req.request_id)
            np_bt[row, : len(block_ids)] = block_ids
            sampled_requests.append(req)

        prev_b = entry.prev_real_b[0]
        if real_b < prev_b:
            np_s[0, real_b:prev_b] = 0
            np_s[1, real_b:prev_b] = 0
            np_s[2, real_b:prev_b] = self._scratch_slot
            np_s[3, real_b:prev_b] = 1
            np_bt[real_b:prev_b, 0] = self._scratch_block_id

        rows_to_sync = max(real_b, prev_b)
        entry.prev_real_b[0] = real_b

        entry.gpu_scalars[:4].copy_(entry.host_scalars[0][:4], non_blocking=True)
        entry.decode_block_tables[:rows_to_sync].copy_(
            entry.host_block_tables[0][:rows_to_sync], non_blocking=True
        )
        entry.graph.replay()

        if all_greedy:
            next_tokens = entry.output_argmax[:real_b].tolist()
        else:
            assert entry.output_logits is not None
            self._step_generator.manual_seed(seed)
            next_tokens = sample_tokens(
                entry.output_logits[:real_b],
                [req.sampling_params for req in sampled_requests],
                generator=self._step_generator,
            )
        return next_tokens, sampled_requests

    def _can_launch_async_decode(self, sched_out: SchedulerOutput) -> bool:
        if (
            not self.use_cuda_graph
            or self.speculative_draft_tokens > 0
            or sched_out.prefill_chunks
            or not sched_out.decode_chunks
        ):
            return False
        decode_chunks = sched_out.decode_chunks
        if self._match_graph_bucket(len(decode_chunks)) is None:
            return False
        if not all(
            c.will_sample and c.request.sampling_params.temperature <= 0.0
            for c in decode_chunks
        ):
            return False
        bm = self.block_manager
        blk_sz = self.block_size
        for c in decode_chunks:
            pos = bm.get_num_computed_tokens(c.request.request_id)
            if pos >= self._graph_rotary_limit or (pos + blk_sz) // blk_sz > self._graph_max_blocks:
                return False
        return True

    def _launch_async_decode_step_from_sched(
        self, sched_out: SchedulerOutput
    ) -> _AsyncDecodeInFlight:
        decode_chunks = sched_out.decode_chunks
        bucket = self._match_graph_bucket(len(decode_chunks))
        assert bucket is not None
        entry = self._get_or_capture_decode_graph(bucket)
        buf_idx = 0
        real_b = len(decode_chunks)
        bm = self.block_manager

        np_s = entry.np_scalars[buf_idx]
        np_bt = entry.np_block_tables[buf_idx]
        sampled_requests: list[GenerationRequest] = []
        for row, chunk in enumerate(decode_chunks):
            req = chunk.request
            all_tokens = req.all_token_ids
            start_pos = bm.get_num_computed_tokens(req.request_id)
            slot = bm.prepare_next_decode_slot(req.request_id)
            bm.sync_prefix_hashes(req.request_id, all_tokens)
            np_s[0, row] = all_tokens[start_pos]
            np_s[1, row] = start_pos
            np_s[2, row] = slot
            np_s[3, row] = start_pos + 1
            np_s[4, row] = -1
            block_ids = bm.get_block_ids(req.request_id)
            np_bt[row, : len(block_ids)] = block_ids
            sampled_requests.append(req)

        prev_b = entry.prev_real_b[buf_idx]
        if real_b < prev_b:
            np_s[0, real_b:prev_b] = 0
            np_s[1, real_b:prev_b] = 0
            np_s[2, real_b:prev_b] = self._scratch_slot
            np_s[3, real_b:prev_b] = 1
            np_s[4, real_b:prev_b] = -1
            np_bt[real_b:prev_b, 0] = self._scratch_block_id
        rows_to_sync = max(real_b, prev_b)
        entry.prev_real_b[buf_idx] = real_b

        entry.gpu_scalars[:4].copy_(entry.host_scalars[buf_idx][:4], non_blocking=True)
        entry.decode_block_tables[:rows_to_sync].copy_(
            entry.host_block_tables[buf_idx][:rows_to_sync], non_blocking=True
        )
        entry.graph.replay()
        self._async_pinned_tokens[buf_idx][:real_b].copy_(
            entry.output_argmax[:real_b], non_blocking=True
        )
        ev = self._async_events[buf_idx]
        ev.record()
        return _AsyncDecodeInFlight(
            entry=entry,
            sampled_requests=sampled_requests,
            real_b=real_b,
            buf_idx=buf_idx,
            event=ev,
        )

    def _try_plan_next_async_decode(
        self, in_flight: _AsyncDecodeInFlight
    ) -> list[tuple[GenerationRequest, int]] | None:
        prev_reqs = in_flight.sampled_requests
        if len(self.scheduler.running) != len(prev_reqs):
            return None

        continuing: list[tuple[GenerationRequest, int]] = []
        for prev_row, req in enumerate(prev_reqs):
            if req.output_len + 1 < req.sampling_params.max_new_tokens:
                continuing.append((req, prev_row))

        # Wait to admit waiting requests as soon as a seq slot frees up.
        if self.scheduler.waiting and len(continuing) < self.scheduler.config.max_num_seqs:
            return None
        if not continuing:
            return None

        bucket = self._match_graph_bucket(len(continuing))
        if bucket is None:
            return None

        bm = self.block_manager
        blk_sz = self.block_size
        for req, _ in continuing:
            next_pos = bm.get_num_computed_tokens(req.request_id)
            if not bm.can_append_tokens(req.request_id, next_pos + 1):
                return None
            if next_pos >= self._graph_rotary_limit or (next_pos + blk_sz) // blk_sz > self._graph_max_blocks:
                return None
        return continuing

    def _launch_async_decode_step(
        self,
        plan: list[tuple[GenerationRequest, int]],
        prev_in_flight: _AsyncDecodeInFlight,
    ) -> _AsyncDecodeInFlight:
        bucket = self._match_graph_bucket(len(plan))
        assert bucket is not None
        entry = self._get_or_capture_decode_graph(bucket)
        buf_idx = prev_in_flight.buf_idx ^ 1
        real_b = len(plan)
        bm = self.block_manager

        np_s = entry.np_scalars[buf_idx]
        np_bt = entry.np_block_tables[buf_idx]
        sampled_requests: list[GenerationRequest] = []

        for row, (req, prev_row) in enumerate(plan):
            start_pos = bm.get_num_computed_tokens(req.request_id)
            slot = bm.prepare_next_decode_slot(req.request_id)
            np_s[0, row] = 0
            np_s[1, row] = start_pos
            np_s[2, row] = slot
            np_s[3, row] = start_pos + 1
            np_s[4, row] = prev_row
            block_ids = bm.get_block_ids(req.request_id)
            np_bt[row, : len(block_ids)] = block_ids
            sampled_requests.append(req)

        prev_b = entry.prev_real_b[buf_idx]
        if real_b < prev_b:
            np_s[0, real_b:prev_b] = 0
            np_s[1, real_b:prev_b] = 0
            np_s[2, real_b:prev_b] = self._scratch_slot
            np_s[3, real_b:prev_b] = 1
            np_s[4, real_b:prev_b] = -1
            np_bt[real_b:prev_b, 0] = self._scratch_block_id
        rows_to_sync = max(real_b, prev_b)
        entry.prev_real_b[buf_idx] = real_b

        entry.gpu_scalars.copy_(entry.host_scalars[buf_idx], non_blocking=True)
        entry.decode_block_tables[:rows_to_sync].copy_(
            entry.host_block_tables[buf_idx][:rows_to_sync], non_blocking=True
        )
        triton_patch_next_input_ids(
            entry.input_ids,
            prev_in_flight.entry.output_argmax,
            entry.patch_src_row,
            real_b,
        )
        entry.graph.replay()
        self._async_pinned_tokens[buf_idx][:real_b].copy_(
            entry.output_argmax[:real_b], non_blocking=True
        )
        ev = self._async_events[buf_idx]
        ev.record()
        return _AsyncDecodeInFlight(
            entry=entry,
            sampled_requests=sampled_requests,
            real_b=real_b,
            buf_idx=buf_idx,
            event=ev,
        )

    def _drain_async_decode_step(
        self,
        in_flight: _AsyncDecodeInFlight,
        defer_free_ids: set[str] | None = None,
    ) -> list[GenerationRequest]:
        in_flight.event.synchronize()
        next_tokens = self._async_np_tokens[in_flight.buf_idx][: in_flight.real_b].tolist()
        now = time.perf_counter()
        deferred_eos: list[GenerationRequest] = []
        eos_id = self.config.eos_token_id
        for req, tok in zip(in_flight.sampled_requests, next_tokens):
            if req.append_output_token(tok, timestamp=now, eos_token_id=eos_id):
                if defer_free_ids is not None and req.request_id in defer_free_ids:
                    deferred_eos.append(req)
                else:
                    self.scheduler.finish_request(req)
        if self.block_manager.allocator.enable_prefix_caching:
            for req in in_flight.sampled_requests:
                if not req.is_finished:
                    self.block_manager.sync_prefix_hashes(req.request_id, req.all_token_ids)
        return deferred_eos

    def _match_piecewise_bucket(self, num_tokens: int) -> int | None:
        for b in self._piecewise_buckets:
            if b >= num_tokens:
                return b
        return None

    def _ensure_pw_workspace(self) -> _PiecewiseWorkspace:
        if self._piecewise_workspace is not None:
            return self._piecewise_workspace

        core = self.model.model
        act_dtype = core.activation_dtype
        assert self.config.head_dim is not None
        head_dim = self.config.head_dim
        num_q_heads = self.config.num_attention_heads
        hidden_size = self.config.hidden_size
        max_tokens = max(self._piecewise_buckets)
        max_seqs = self.scheduler.config.max_num_seqs
        max_blocks = self._graph_max_blocks

        dummy_pos = torch.tensor([self._graph_rotary_limit - 1], device=self.device, dtype=torch.long)
        core.rotary_emb.get_cos_sin(
            dummy_pos, max_pos_hint=self._graph_rotary_limit - 1, dtype=act_dtype
        )

        gpu_scalars = torch.zeros((3, max_tokens), dtype=torch.long, device=self.device)
        gpu_scalars[2].fill_(self._scratch_slot)
        host_scalars = self._alloc_pinned_host((3, max_tokens), dtype=torch.long)
        host_scalars.zero_()
        host_scalars[2].fill_(self._scratch_slot)

        gpu_sample_idx = torch.zeros((max_tokens,), dtype=torch.long, device=self.device)
        host_sample_idx = self._alloc_pinned_host((max_tokens,), dtype=torch.long)

        gpu_p_meta = torch.zeros((3, max_seqs), dtype=torch.long, device=self.device)
        host_p_meta = self._alloc_pinned_host((3, max_seqs), dtype=torch.long)

        gpu_p_bt = torch.zeros((max_seqs, max_blocks), dtype=torch.long, device=self.device)
        host_p_bt = self._alloc_pinned_host((max_seqs, max_blocks), dtype=torch.long)

        gpu_d_bt = torch.zeros((max_seqs, max_blocks), dtype=torch.long, device=self.device)
        host_d_bt = self._alloc_pinned_host((max_seqs, max_blocks), dtype=torch.long)

        gpu_d_ctx = torch.zeros((max_seqs,), dtype=torch.long, device=self.device)
        host_d_ctx = self._alloc_pinned_host((max_seqs,), dtype=torch.long)

        ws = _PiecewiseWorkspace(
            max_tokens=max_tokens,
            max_seqs=max_seqs,
            max_blocks=max_blocks,
            gpu_scalars=gpu_scalars,
            host_scalars=host_scalars,
            np_scalars=host_scalars.numpy(),
            gpu_q=torch.zeros((max_tokens, num_q_heads, head_dim), dtype=act_dtype, device=self.device),
            gpu_attn_out=torch.zeros((max_tokens, num_q_heads, head_dim), dtype=act_dtype, device=self.device),
            gpu_residual=torch.zeros((max_tokens, hidden_size), dtype=act_dtype, device=self.device),
            gpu_cos=torch.zeros((max_tokens, head_dim), dtype=act_dtype, device=self.device),
            gpu_sin=torch.zeros((max_tokens, head_dim), dtype=act_dtype, device=self.device),
            gpu_hidden=torch.zeros((max_tokens, hidden_size), dtype=act_dtype, device=self.device),
            gpu_sample_idx=gpu_sample_idx,
            host_sample_idx=host_sample_idx,
            np_sample_idx=host_sample_idx.numpy(),
            gpu_p_meta=gpu_p_meta,
            host_p_meta=host_p_meta,
            np_p_meta=host_p_meta.numpy(),
            gpu_p_bt=gpu_p_bt,
            host_p_bt=host_p_bt,
            np_p_bt=host_p_bt.numpy(),
            gpu_d_bt=gpu_d_bt,
            host_d_bt=host_d_bt,
            np_d_bt=host_d_bt.numpy(),
            gpu_d_ctx=gpu_d_ctx,
            host_d_ctx=host_d_ctx,
            np_d_ctx=host_d_ctx.numpy(),
            prev_real_t=max_tokens,
        )
        self._piecewise_workspace = ws
        return ws

    def _get_or_capture_piecewise_graph(self, bucket_tokens: int) -> _PiecewiseGraphEntry:
        cached = self._piecewise_graphs.get(bucket_tokens)
        if cached is not None:
            return cached

        ws = self._ensure_pw_workspace()
        core = self.model.model
        num_layers = self.config.num_hidden_layers
        max_pos_hint = self._graph_rotary_limit - 1

        input_ids = ws.gpu_scalars[0, :bucket_tokens]
        position_ids = ws.gpu_scalars[1, :bucket_tokens]
        slot_mapping = ws.gpu_scalars[2, :bucket_tokens]
        q_buf = ws.gpu_q[:bucket_tokens]
        attn_buf = ws.gpu_attn_out[:bucket_tokens]
        res_buf = ws.gpu_residual[:bucket_tokens]
        cos_buf = ws.gpu_cos[:bucket_tokens]
        sin_buf = ws.gpu_sin[:bucket_tokens]
        hid_buf = ws.gpu_hidden[:bucket_tokens]
        had_folded = self._had_folded_triton

        capture_stream = torch.cuda.Stream(device=self.device)
        torch.cuda.synchronize(self.device)
        with torch.cuda.stream(capture_stream):
            for _ in range(2):
                core.forward_piecewise_head(
                    input_ids, position_ids, slot_mapping, self.kv_pool,
                    max_pos_hint, q_buf, res_buf, cos_buf, sin_buf,
                )
                for l_idx in range(num_layers - 1):
                    core.forward_piecewise_mid(
                        l_idx, attn_buf, res_buf, cos_buf, sin_buf,
                        slot_mapping, self.kv_pool, q_buf, had_folded=had_folded,
                    )
                core.forward_piecewise_tail(attn_buf, res_buf, hid_buf, had_folded=had_folded)
        capture_stream.synchronize()

        head_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(head_graph, pool=self._cuda_graph_pool, stream=capture_stream):
            core.forward_piecewise_head(
                input_ids, position_ids, slot_mapping, self.kv_pool,
                max_pos_hint, q_buf, res_buf, cos_buf, sin_buf,
            )

        mid_graphs: list[torch.cuda.CUDAGraph] = []
        for l_idx in range(num_layers - 1):
            mg = torch.cuda.CUDAGraph()
            with torch.cuda.graph(mg, pool=self._cuda_graph_pool, stream=capture_stream):
                core.forward_piecewise_mid(
                    l_idx, attn_buf, res_buf, cos_buf, sin_buf,
                    slot_mapping, self.kv_pool, q_buf, had_folded=had_folded,
                )
            mid_graphs.append(mg)

        tail_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(tail_graph, pool=self._cuda_graph_pool, stream=capture_stream):
            core.forward_piecewise_tail(attn_buf, res_buf, hid_buf, had_folded=had_folded)
        capture_stream.synchronize()

        entry = _PiecewiseGraphEntry(
            bucket_tokens=bucket_tokens,
            head_graph=head_graph,
            mid_graphs=mid_graphs,
            tail_graph=tail_graph,
        )
        self._piecewise_graphs[bucket_tokens] = entry
        return entry

    def _run_piecewise_graph(
        self,
        bucket_tokens: int,
        prefill_chunks: list[ScheduledChunk],
        decode_chunks: list[ScheduledChunk],
        seed: int,
    ) -> tuple[list[int], list[_SampleTarget]]:
        entry = self._get_or_capture_piecewise_graph(bucket_tokens)
        ws = self._piecewise_workspace
        assert ws is not None
        bm = self.block_manager

        np_s = ws.np_scalars
        np_samp = ws.np_sample_idx
        np_pm = ws.np_p_meta
        np_pbt = ws.np_p_bt
        np_dbt = ws.np_d_bt
        np_dctx = ws.np_d_ctx

        sample_targets: list[_SampleTarget] = []
        prefill_q_lens: list[int] = []
        prefill_kv_lens: list[int] = []

        cursor = 0
        n_samp = 0
        total_prefill_tokens = 0
        num_p = 0
        num_d = 0
        max_p_cols = 0
        max_d_cols = 0
        max_q_len = 0

        for chunk in prefill_chunks + decode_chunks:
            req = chunk.request
            chunk_tokens, start_pos, slots, drafts = self._prepare_chunk_inputs(chunk)
            n_tok = chunk.num_tokens
            end_pos = start_pos + n_tok

            np_s[0, cursor : cursor + n_tok] = chunk_tokens
            np_s[1, cursor : cursor + n_tok] = range(start_pos, end_pos)
            np_s[2, cursor : cursor + n_tok] = slots
            cursor += n_tok

            if chunk.will_sample:
                if drafts:
                    for s_i in range(cursor - n_tok, cursor):
                        np_samp[n_samp] = s_i
                        n_samp += 1
                    sample_targets.append(
                        _SampleTarget(
                            request=req,
                            start_pos=start_pos,
                            count=n_tok,
                            draft_tokens=list(drafts),
                        )
                    )
                else:
                    np_samp[n_samp] = cursor - 1
                    n_samp += 1
                    sample_targets.append(
                        _SampleTarget(request=req, start_pos=start_pos, count=1, draft_tokens=[])
                    )

            block_ids = bm.get_block_ids(req.request_id)
            nb = len(block_ids)
            if chunk.is_prefill:
                np_pm[0, num_p] = total_prefill_tokens
                np_pm[1, num_p] = n_tok
                np_pm[2, num_p] = end_pos
                np_pbt[num_p, :nb] = block_ids
                prefill_q_lens.append(n_tok)
                prefill_kv_lens.append(end_pos)
                total_prefill_tokens += n_tok
                if n_tok > max_q_len:
                    max_q_len = n_tok
                if nb > max_p_cols:
                    max_p_cols = nb
                num_p += 1
            else:
                np_dbt[num_d, :nb] = block_ids
                np_dctx[num_d] = end_pos
                if nb > max_d_cols:
                    max_d_cols = nb
                num_d += 1

        real_t = cursor
        clear_end = min(bucket_tokens, ws.prev_real_t)
        if real_t < clear_end:
            np_s[0, real_t:clear_end] = 0
            np_s[1, real_t:clear_end] = 0
            np_s[2, real_t:clear_end] = self._scratch_slot
        ws.prev_real_t = max(real_t, clear_end)

        ws.gpu_scalars[:, :bucket_tokens].copy_(ws.host_scalars[:, :bucket_tokens], non_blocking=True)
        if n_samp > 0:
            ws.gpu_sample_idx[:n_samp].copy_(ws.host_sample_idx[:n_samp], non_blocking=True)
        if num_p > 0:
            ws.gpu_p_meta[:, :num_p].copy_(ws.host_p_meta[:, :num_p], non_blocking=True)
            ws.gpu_p_bt[:num_p].copy_(ws.host_p_bt[:num_p], non_blocking=True)
        if num_d > 0:
            ws.gpu_d_bt[:num_d].copy_(ws.host_d_bt[:num_d], non_blocking=True)
            ws.gpu_d_ctx[:num_d].copy_(ws.host_d_ctx[:num_d], non_blocking=True)

        empty_2d = torch.empty((0, 0), dtype=torch.long, device=self.device)
        meta = PagedBatchMetadata(
            slot_mapping=ws.gpu_scalars[2, :real_t],
            sample_indices=ws.gpu_sample_idx[:n_samp],
            prefill_q_lens=prefill_q_lens,
            prefill_kv_lens=prefill_kv_lens,
            prefill_block_tables=ws.gpu_p_bt[:num_p, :max_p_cols] if num_p > 0 else empty_2d,
            decode_block_tables=ws.gpu_d_bt[:num_d, :max_d_cols] if num_d > 0 else empty_2d,
            decode_context_lens=ws.gpu_d_ctx[:num_d],
            prefill_q_starts_t=ws.gpu_p_meta[0, :num_p] if num_p > 0 else None,
            prefill_q_lens_t=ws.gpu_p_meta[1, :num_p] if num_p > 0 else None,
            prefill_kv_lens_t=ws.gpu_p_meta[2, :num_p] if num_p > 0 else None,
            max_prefill_q_len=max_q_len,
            max_pos_hint=self._graph_rotary_limit - 1,
            all_decode_sampled=False,
            total_prefill_tokens=total_prefill_tokens,
        )

        entry.head_graph.replay()
        q_slice = ws.gpu_q[:real_t]
        attn_out_slice = ws.gpu_attn_out[:real_t]
        num_layers = self.config.num_hidden_layers
        assert self.config.head_dim is not None
        scale = 1.0 / math.sqrt(self.config.head_dim)
        k_caches = self.kv_pool.k_cache
        v_caches = self.kv_pool.v_cache
        k_scales_all = self.kv_pool.k_scales
        v_scales_all = self.kv_pool.v_scales

        for l_idx in range(num_layers):
            paged_attention_varlen(
                q=q_slice,
                k_cache=k_caches[l_idx],
                v_cache=v_caches[l_idx],
                batch_meta=meta,
                scale=scale,
                use_triton=True,
                k_scales=k_scales_all[l_idx] if k_scales_all is not None else None,
                v_scales=v_scales_all[l_idx] if v_scales_all is not None else None,
                use_flash_decoding=self.use_flash_decoding,
                out=attn_out_slice,
            )
            if l_idx < num_layers - 1:
                entry.mid_graphs[l_idx].replay()
            else:
                entry.tail_graph.replay()

        if n_samp == 0:
            return [], []
        sampled_hidden = ws.gpu_hidden[meta.sample_indices]
        if all(t.request.sampling_params.temperature <= 0.0 for t in sample_targets):
            next_tokens = self.model.compute_argmax(sampled_hidden).tolist()
        else:
            logits = self.model.compute_logits(sampled_hidden)
            self._step_generator.manual_seed(seed)
            next_tokens = sample_tokens(
                logits,
                [t.request.sampling_params for t in sample_targets for _ in range(t.count)],
                generator=self._step_generator,
            )
        return next_tokens, sample_targets

    def _finalize_targets(
        self, targets: list[_SampleTarget], sampled_tokens: list[int]
    ) -> list[GenerationRequest]:
        now = time.perf_counter()
        finished: list[GenerationRequest] = []
        cursor = 0
        for tgt in targets:
            req = tgt.request
            if not tgt.draft_tokens:
                tok = sampled_tokens[cursor]
                cursor += 1
                if req.append_output_token(tok, timestamp=now, eos_token_id=self.config.eos_token_id):
                    self.scheduler.finish_request(req)
                    finished.append(req)
                continue

            preds = sampled_tokens[cursor : cursor + tgt.count]
            cursor += tgt.count
            self.speculative_drafted += len(tgt.draft_tokens)
            accepted = [preds[0]]
            for idx, draft_tok in enumerate(tgt.draft_tokens):
                if preds[idx] != draft_tok:
                    break
                accepted.append(preds[idx + 1])
            self.speculative_accepted += len(accepted) - 1
            self.block_manager.rollback_tokens(req.request_id, tgt.start_pos + len(accepted))

            for tok in accepted:
                if req.append_output_token(tok, timestamp=now, eos_token_id=self.config.eos_token_id):
                    self.scheduler.finish_request(req)
                    finished.append(req)
                    break
            if not req.is_finished:
                self.block_manager.sync_prefix_hashes(req.request_id, req.all_token_ids)
        return finished

    def _finalize_step(
        self, sampled_requests: list[GenerationRequest], next_tokens: list[int]
    ) -> list[GenerationRequest]:
        now = time.perf_counter()
        finished: list[GenerationRequest] = []
        for req, tok in zip(sampled_requests, next_tokens):
            if req.append_output_token(tok, timestamp=now, eos_token_id=self.config.eos_token_id):
                self.scheduler.finish_request(req)
                finished.append(req)
        return finished

    def _execute_scheduled_step(
        self, sched_out: SchedulerOutput, seed: int = 0
    ) -> list[GenerationRequest]:
        if self.use_cuda_graph and not sched_out.prefill_chunks and sched_out.decode_chunks:
            decode_chunks = sched_out.decode_chunks
            bucket = self._match_graph_bucket(len(decode_chunks))
            if bucket is not None:
                bm = self.block_manager
                blk_sz = self.block_size
                max_pos = 0
                max_blocks = 0
                for chunk in decode_chunks:
                    pos = bm.get_num_computed_tokens(chunk.request.request_id)
                    if pos > max_pos:
                        max_pos = pos
                    needed_b = (pos + blk_sz) // blk_sz
                    if needed_b > max_blocks:
                        max_blocks = needed_b
                if max_blocks <= self._graph_max_blocks and max_pos < self._graph_rotary_limit:
                    next_tokens, sampled_requests = self._run_decode_graph_fast(
                        bucket, decode_chunks, seed=seed
                    )
                    return self._finalize_step(sampled_requests, next_tokens)

        if self.use_cuda_graph and self._piecewise_buckets:
            all_chunks = sched_out.prefill_chunks + sched_out.decode_chunks
            total_t = sum(c.num_tokens for c in all_chunks)
            t_bucket = self._match_piecewise_bucket(total_t)
            if t_bucket is not None:
                bm = self.block_manager
                max_pos = 0
                max_blocks = 0
                blk_sz = self.block_size
                for c in all_chunks:
                    end_p = bm.get_num_computed_tokens(c.request.request_id) + c.num_tokens
                    if end_p - 1 > max_pos:
                        max_pos = end_p - 1
                    needed_b = (end_p + blk_sz - 1) // blk_sz
                    if needed_b > max_blocks:
                        max_blocks = needed_b
                if max_blocks <= self._graph_max_blocks and max_pos < self._graph_rotary_limit:
                    next_tokens, sample_targets = self._run_piecewise_graph(
                        t_bucket, sched_out.prefill_chunks, sched_out.decode_chunks, seed=seed
                    )
                    return self._finalize_targets(sample_targets, next_tokens)

        input_ids, position_ids, meta, sample_targets = self._build_batch(
            sched_out.prefill_chunks, sched_out.decode_chunks
        )
        logits = self.model.forward_paged(
            input_ids=input_ids,
            position_ids=position_ids,
            paged_pool=self.kv_pool,
            batch_meta=meta,
            use_triton=self.use_triton,
            use_flash_decoding=self.use_flash_decoding,
        )
        self._step_generator.manual_seed(seed)
        next_tokens = sample_tokens(
            logits,
            [t.request.sampling_params for t in sample_targets for _ in range(t.count)],
            generator=self._step_generator,
        )
        return self._finalize_targets(sample_targets, next_tokens)

    def step(self, seed: int = 0) -> list[GenerationRequest]:
        """Execute one continuous-batching iteration and return requests finished in this step."""
        sched_out = self.scheduler.schedule()
        if sched_out.is_empty:
            return []
        return self._execute_scheduled_step(sched_out, seed=seed)

    def generate(
        self, requests: Iterable[GenerationRequest], seed: int = 0
    ) -> EngineRunMetrics:
        """Run all requests through the continuous-batching loop with async decode overlap."""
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
        in_flight: _AsyncDecodeInFlight | None = None

        while self.scheduler.has_unfinished_requests() or in_flight is not None:
            if in_flight is not None:
                next_plan = self._try_plan_next_async_decode(in_flight)
                if next_plan:
                    new_in_flight = self._launch_async_decode_step(next_plan, prev_in_flight=in_flight)
                    defer_ids = {req.request_id for req, _ in next_plan}
                    deferred_eos = self._drain_async_decode_step(in_flight, defer_free_ids=defer_ids)
                    util_samples.append(self.block_manager.memory_utilization())
                    if deferred_eos:
                        # Rare early EOS while speculative next step was already on GPU:
                        # wait for GPU completion, free EOS blocks safely, commit non-EOS results.
                        new_in_flight.event.synchronize()
                        eos_id_set = {r.request_id for r in deferred_eos}
                        for r in deferred_eos:
                            self.scheduler.finish_request(r)
                        spec_tokens = self._async_np_tokens[new_in_flight.buf_idx][
                            : new_in_flight.real_b
                        ].tolist()
                        keep_reqs: list[GenerationRequest] = []
                        keep_toks: list[int] = []
                        for r, tok in zip(new_in_flight.sampled_requests, spec_tokens):
                            if r.request_id not in eos_id_set:
                                keep_reqs.append(r)
                                keep_toks.append(tok)
                        if keep_reqs:
                            self._finalize_step(keep_reqs, keep_toks)
                            if self.block_manager.allocator.enable_prefix_caching:
                                for r in keep_reqs:
                                    if not r.is_finished:
                                        self.block_manager.sync_prefix_hashes(
                                            r.request_id, r.all_token_ids
                                        )
                        util_samples.append(self.block_manager.memory_utilization())
                        in_flight = None
                        step_idx += 2
                        continue
                    in_flight = new_in_flight
                    step_idx += 1
                    continue
                self._drain_async_decode_step(in_flight)
                util_samples.append(self.block_manager.memory_utilization())
                in_flight = None
                continue

            sched_out = self.scheduler.schedule()
            if sched_out.is_empty:
                break
            if self._can_launch_async_decode(sched_out):
                in_flight = self._launch_async_decode_step_from_sched(sched_out)
                step_idx += 1
                continue

            self._execute_scheduled_step(sched_out, seed=seed + step_idx)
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

        if self.weight_quant == "int4_awq" and self.use_triton:
            engine_name = (
                "PagedTritonW4AWQKV8HadEngine"
                if self.kv_quant == "int8_had"
                else "PagedTritonW4AWQEngine"
            )
        elif self.weight_quant == "int8" and self.use_triton:
            engine_name = (
                "PagedTritonW8KV8HadEngine"
                if self.kv_quant == "int8_had"
                else "PagedTritonW8A16Engine"
            )
        elif self.use_triton and self.kv_quant == "int8":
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
