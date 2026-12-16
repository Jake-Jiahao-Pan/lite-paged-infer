from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any, Iterable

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
)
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
    gpu_scalars: torch.Tensor          # [4, bucket_size] contiguous int64 on device
    host_scalars: torch.Tensor         # [4, bucket_size] contiguous int64 on pinned host
    np_scalars: Any                    # numpy view of host_scalars
    input_ids: torch.Tensor
    position_ids: torch.Tensor
    slot_mapping: torch.Tensor
    decode_block_tables: torch.Tensor
    host_block_tables: torch.Tensor
    np_block_tables: Any               # numpy view of host_block_tables
    decode_context_lens: torch.Tensor
    sample_indices: torch.Tensor
    batch_meta: PagedBatchMetadata
    output_logits: torch.Tensor
    output_argmax: torch.Tensor
    prev_real_b: int


@dataclass
class _PiecewiseGraphEntry:
    bucket_tokens: int
    head_graph: torch.cuda.CUDAGraph
    mid_graphs: list[torch.cuda.CUDAGraph]
    tail_graph: torch.cuda.CUDAGraph
    gpu_scalars: torch.Tensor          # [3, bucket_tokens] (input_ids, position_ids, slot_mapping)
    host_scalars: torch.Tensor         # [3, bucket_tokens] pinned CPU
    np_scalars: Any
    gpu_q: torch.Tensor
    gpu_attn_out: torch.Tensor
    gpu_residual: torch.Tensor
    gpu_cos: torch.Tensor
    gpu_sin: torch.Tensor
    gpu_hidden: torch.Tensor
    prev_real_t: int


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
        self.model.pack_fused_weights()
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
        self._step_generator = torch.Generator(device=self.device)

        self._decode_graphs: dict[int, _DecodeGraphEntry] = {}
        self._piecewise_graphs: dict[int, _PiecewiseGraphEntry] = {}
        self._cuda_graph_pool = torch.cuda.graph_pool_handle() if self.use_cuda_graph else None
        if self.use_cuda_graph:
            base_buckets = (
                [2, 4, 6, 8, 12, 16, 24, 32, 48, 64] if max_num_seqs >= 2 else [1]
            )
            self._graph_buckets = sorted({b for b in base_buckets if b < max_num_seqs} | {max_num_seqs})
            pw_enabled = (
                kv_quant != "int8_had"
                and block_size >= 16
                and (block_size & (block_size - 1) == 0)
            )
            self._piecewise_buckets = (
                [b for b in (64, 128, 256, 384, 512) if b <= max_num_batched_tokens]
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
        else:
            self._graph_buckets = []
            self._piecewise_buckets = []
            self._graph_max_blocks = 0
            self._graph_rotary_limit = 0
            self._scratch_block_id = 0
            self._scratch_slot = 0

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

        # Pre-expand rotary embedding cache (and typed cache) on GPU outside CUDA Graph capture.
        dummy_pos = torch.tensor([self._graph_rotary_limit - 1], device=self.device, dtype=torch.long)
        self.model.model.rotary_emb.get_cos_sin(
            dummy_pos,
            max_pos_hint=self._graph_rotary_limit - 1,
            dtype=self.model.model.embed_tokens.weight.dtype,
        )

        gpu_scalars = torch.zeros((4, bucket_size), dtype=torch.long, device=self.device)
        input_ids = gpu_scalars[0]
        position_ids = gpu_scalars[1]
        slot_mapping = gpu_scalars[2]
        decode_context_lens = gpu_scalars[3]
        slot_mapping.fill_(self._scratch_slot)
        decode_context_lens.fill_(1)

        host_scalars = self._alloc_pinned_host((4, bucket_size), dtype=torch.long)
        host_scalars.zero_()
        host_scalars[2].fill_(self._scratch_slot)
        host_scalars[3].fill_(1)

        decode_block_tables = torch.full(
            (bucket_size, self._graph_max_blocks),
            self._scratch_block_id,
            dtype=torch.long,
            device=self.device,
        )
        host_block_tables = self._alloc_pinned_host(
            (bucket_size, self._graph_max_blocks), dtype=torch.long
        )
        host_block_tables.fill_(self._scratch_block_id)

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
        with torch.cuda.graph(graph, pool=self._cuda_graph_pool, stream=capture_stream):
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
            np_scalars=host_scalars.numpy(),
            input_ids=input_ids,
            position_ids=position_ids,
            slot_mapping=slot_mapping,
            decode_block_tables=decode_block_tables,
            host_block_tables=host_block_tables,
            np_block_tables=host_block_tables.numpy(),
            decode_context_lens=decode_context_lens,
            sample_indices=sample_indices,
            batch_meta=meta,
            output_logits=output_logits,
            output_argmax=output_argmax,
            prev_real_b=bucket_size,
        )
        self._decode_graphs[bucket_size] = entry
        return entry

    def _run_decode_graph_fast(
        self,
        bucket_size: int,
        decode_chunks: list[ScheduledChunk],
        seed: int,
    ) -> tuple[list[int], list[GenerationRequest]]:
        entry = self._get_or_capture_decode_graph(bucket_size)
        real_b = len(decode_chunks)
        bm = self.block_manager

        np_s = entry.np_scalars
        np_bt = entry.np_block_tables
        sampled_requests: list[GenerationRequest] = []
        all_greedy = True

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
            nb = len(block_ids)
            np_bt[row, :nb] = block_ids
            sampled_requests.append(req)
            if req.sampling_params.temperature > 0.0:
                all_greedy = False

        if real_b < entry.prev_real_b:
            np_s[0, real_b : entry.prev_real_b] = 0
            np_s[1, real_b : entry.prev_real_b] = 0
            np_s[2, real_b : entry.prev_real_b] = self._scratch_slot
            np_s[3, real_b : entry.prev_real_b] = 1
            np_bt[real_b : entry.prev_real_b, 0] = self._scratch_block_id

        rows_to_sync = max(real_b, entry.prev_real_b)
        entry.prev_real_b = real_b

        entry.gpu_scalars.copy_(entry.host_scalars, non_blocking=True)
        entry.decode_block_tables[:rows_to_sync].copy_(
            entry.host_block_tables[:rows_to_sync], non_blocking=True
        )
        entry.graph.replay()

        if all_greedy:
            next_tokens = entry.output_argmax[:real_b].tolist()
        else:
            self._step_generator.manual_seed(seed)
            next_tokens = sample_tokens(
                entry.output_logits[:real_b],
                [req.sampling_params for req in sampled_requests],
                generator=self._step_generator,
            )
        return next_tokens, sampled_requests

    def _match_piecewise_bucket(self, num_tokens: int) -> int | None:
        for b in self._piecewise_buckets:
            if b >= num_tokens:
                return b
        return None

    def _get_or_capture_piecewise_graph(self, bucket_tokens: int) -> _PiecewiseGraphEntry:
        cached = self._piecewise_graphs.get(bucket_tokens)
        if cached is not None:
            return cached

        core = self.model.model
        act_dtype = core.embed_tokens.weight.dtype
        assert self.config.head_dim is not None
        head_dim = self.config.head_dim
        num_q_heads = self.config.num_attention_heads
        hidden_size = self.config.hidden_size
        num_layers = self.config.num_hidden_layers

        dummy_pos = torch.tensor([self._graph_rotary_limit - 1], device=self.device, dtype=torch.long)
        core.rotary_emb.get_cos_sin(
            dummy_pos, max_pos_hint=self._graph_rotary_limit - 1, dtype=act_dtype
        )

        gpu_scalars = torch.zeros((3, bucket_tokens), dtype=torch.long, device=self.device)
        gpu_scalars[2].fill_(self._scratch_slot)
        host_scalars = self._alloc_pinned_host((3, bucket_tokens), dtype=torch.long)
        host_scalars.zero_()
        host_scalars[2].fill_(self._scratch_slot)

        gpu_q = torch.zeros((bucket_tokens, num_q_heads, head_dim), dtype=act_dtype, device=self.device)
        gpu_attn_out = torch.zeros((bucket_tokens, num_q_heads, head_dim), dtype=act_dtype, device=self.device)
        gpu_residual = torch.zeros((bucket_tokens, hidden_size), dtype=act_dtype, device=self.device)
        gpu_cos = torch.zeros((bucket_tokens, head_dim), dtype=act_dtype, device=self.device)
        gpu_sin = torch.zeros((bucket_tokens, head_dim), dtype=act_dtype, device=self.device)
        gpu_hidden = torch.zeros((bucket_tokens, hidden_size), dtype=act_dtype, device=self.device)

        input_ids = gpu_scalars[0]
        position_ids = gpu_scalars[1]
        slot_mapping = gpu_scalars[2]
        max_pos_hint = self._graph_rotary_limit - 1

        capture_stream = torch.cuda.Stream(device=self.device)
        torch.cuda.synchronize(self.device)
        with torch.cuda.stream(capture_stream):
            for _ in range(2):
                core.forward_piecewise_head(
                    input_ids, position_ids, slot_mapping, self.kv_pool,
                    max_pos_hint, gpu_q, gpu_residual, gpu_cos, gpu_sin,
                )
                for l_idx in range(num_layers - 1):
                    core.forward_piecewise_mid(
                        l_idx, gpu_attn_out, gpu_residual, gpu_cos, gpu_sin,
                        slot_mapping, self.kv_pool, gpu_q,
                    )
                core.forward_piecewise_tail(gpu_attn_out, gpu_residual, gpu_hidden)
        capture_stream.synchronize()

        head_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(head_graph, pool=self._cuda_graph_pool, stream=capture_stream):
            core.forward_piecewise_head(
                input_ids, position_ids, slot_mapping, self.kv_pool,
                max_pos_hint, gpu_q, gpu_residual, gpu_cos, gpu_sin,
            )

        mid_graphs: list[torch.cuda.CUDAGraph] = []
        for l_idx in range(num_layers - 1):
            mg = torch.cuda.CUDAGraph()
            with torch.cuda.graph(mg, pool=self._cuda_graph_pool, stream=capture_stream):
                core.forward_piecewise_mid(
                    l_idx, gpu_attn_out, gpu_residual, gpu_cos, gpu_sin,
                    slot_mapping, self.kv_pool, gpu_q,
                )
            mid_graphs.append(mg)

        tail_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(tail_graph, pool=self._cuda_graph_pool, stream=capture_stream):
            core.forward_piecewise_tail(gpu_attn_out, gpu_residual, gpu_hidden)
        capture_stream.synchronize()

        entry = _PiecewiseGraphEntry(
            bucket_tokens=bucket_tokens,
            head_graph=head_graph,
            mid_graphs=mid_graphs,
            tail_graph=tail_graph,
            gpu_scalars=gpu_scalars,
            host_scalars=host_scalars,
            np_scalars=host_scalars.numpy(),
            gpu_q=gpu_q,
            gpu_attn_out=gpu_attn_out,
            gpu_residual=gpu_residual,
            gpu_cos=gpu_cos,
            gpu_sin=gpu_sin,
            gpu_hidden=gpu_hidden,
            prev_real_t=bucket_tokens,
        )
        self._piecewise_graphs[bucket_tokens] = entry
        return entry

    def _run_piecewise_graph(
        self,
        bucket_tokens: int,
        prefill_chunks: list[ScheduledChunk],
        decode_chunks: list[ScheduledChunk],
        seed: int,
    ) -> tuple[list[int], list[GenerationRequest]]:
        entry = self._get_or_capture_piecewise_graph(bucket_tokens)
        np_s = entry.np_scalars
        bm = self.block_manager

        sample_indices: list[int] = []
        sampled_requests: list[GenerationRequest] = []
        prefill_q_lens: list[int] = []
        prefill_kv_lens: list[int] = []
        prefill_tables: list[list[int]] = []
        decode_tables: list[list[int]] = []
        decode_context_lens: list[int] = []

        cursor = 0
        total_prefill_tokens = 0
        for chunk in prefill_chunks + decode_chunks:
            req = chunk.request
            all_tokens = req.all_token_ids
            start_pos = bm.get_num_computed_tokens(req.request_id)
            slots = bm.prepare_slots(req.request_id, all_tokens, chunk.num_tokens)
            n_tok = chunk.num_tokens
            end_pos = start_pos + n_tok

            np_s[0, cursor : cursor + n_tok] = all_tokens[start_pos:end_pos]
            np_s[1, cursor : cursor + n_tok] = range(start_pos, end_pos)
            np_s[2, cursor : cursor + n_tok] = slots
            cursor += n_tok

            if chunk.will_sample:
                sample_indices.append(cursor - 1)
                sampled_requests.append(req)

            block_ids = bm.get_block_ids(req.request_id)
            if chunk.is_prefill:
                total_prefill_tokens += n_tok
                prefill_q_lens.append(n_tok)
                prefill_kv_lens.append(end_pos)
                prefill_tables.append(list(block_ids))
            else:
                decode_tables.append(list(block_ids))
                decode_context_lens.append(end_pos)

        real_t = cursor
        if real_t < entry.prev_real_t:
            np_s[0, real_t : entry.prev_real_t] = 0
            np_s[1, real_t : entry.prev_real_t] = 0
            np_s[2, real_t : entry.prev_real_t] = self._scratch_slot
        entry.prev_real_t = real_t

        entry.gpu_scalars.copy_(entry.host_scalars, non_blocking=True)

        meta = PagedBatchMetadata(
            slot_mapping=entry.gpu_scalars[2, :real_t],
            sample_indices=torch.tensor(sample_indices, dtype=torch.long, device=self.device),
            prefill_q_lens=prefill_q_lens,
            prefill_kv_lens=prefill_kv_lens,
            prefill_block_tables=_pad_block_tables(prefill_tables, self.device),
            decode_block_tables=_pad_block_tables(decode_tables, self.device),
            decode_context_lens=torch.tensor(decode_context_lens, dtype=torch.long, device=self.device),
            max_pos_hint=self._graph_rotary_limit - 1,
            all_decode_sampled=False,
            total_prefill_tokens=total_prefill_tokens,
        )
        meta.ensure_prefill_tensors()

        entry.head_graph.replay()
        q_slice = entry.gpu_q[:real_t]
        attn_out_slice = entry.gpu_attn_out[:real_t]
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

        if meta.sample_indices.numel() == 0:
            return [], []
        logits = self.model.compute_logits(entry.gpu_hidden[meta.sample_indices])
        if all(r.sampling_params.temperature <= 0.0 for r in sampled_requests):
            next_tokens = torch.argmax(logits, dim=-1).tolist()
        else:
            self._step_generator.manual_seed(seed)
            next_tokens = sample_tokens(
                logits,
                [req.sampling_params for req in sampled_requests],
                generator=self._step_generator,
            )
        return next_tokens, sampled_requests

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

    def step(self, seed: int = 0) -> list[GenerationRequest]:
        """Execute one continuous-batching iteration and return requests finished in this step."""
        sched_out = self.scheduler.schedule()
        if sched_out.is_empty:
            return []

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
                max_pos = max(
                    bm.get_num_computed_tokens(c.request.request_id) + c.num_tokens - 1
                    for c in all_chunks
                )
                if max_pos < self._graph_rotary_limit:
                    next_tokens, sampled_requests = self._run_piecewise_graph(
                        t_bucket, sched_out.prefill_chunks, sched_out.decode_chunks, seed=seed
                    )
                    return self._finalize_step(sampled_requests, next_tokens)

        input_ids, position_ids, meta, sampled_requests = self._build_batch(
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
            logits, [req.sampling_params for req in sampled_requests], generator=self._step_generator
        )
        return self._finalize_step(sampled_requests, next_tokens)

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
