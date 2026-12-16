from __future__ import annotations

import time
from typing import Iterable

import torch

from lite_paged_infer.engine.request import (
    EngineRunMetrics,
    GenerationRequest,
    aggregate_metrics,
    sample_tokens,
)
from lite_paged_infer.kv_cache.cache_pool import StaticKVCachePool
from lite_paged_infer.model.llama import DecoderCausalLM


class StaticBatchLLMEngine:
    """Baseline serving engine using static batching and pre-allocated dense KV buffers."""

    def __init__(
        self,
        model: DecoderCausalLM,
        max_batch_size: int = 8,
        max_model_len: int = 512,
        kv_dtype: torch.dtype | None = None,
    ) -> None:
        self.model = model
        self.model.pack_fused_weights()
        self.config = model.config
        first_param = next(model.parameters())
        self.device = first_param.device
        self.dtype = kv_dtype if kv_dtype is not None else first_param.dtype
        self.max_batch_size = max_batch_size
        self.max_model_len = max_model_len

        self.kv_pool = StaticKVCachePool(
            config=self.config,
            max_batch_size=max_batch_size,
            max_model_len=max_model_len,
            device=self.device,
            dtype=self.dtype,
        )

    def _run_static_batch(
        self, batch: list[GenerationRequest], seed: int
    ) -> list[float]:
        bsz = len(batch)
        max_prompt_len = max(req.prompt_len for req in batch)
        max_total_needed = max(req.prompt_len + req.sampling_params.max_new_tokens for req in batch)
        if max_total_needed > self.max_model_len:
            raise ValueError(
                f"StaticBatchLLMEngine max_model_len={self.max_model_len} exceeded by request "
                f"requiring {max_total_needed} tokens."
            )

        pad_id = self.config.bos_token_id
        input_ids = torch.full((bsz, max_prompt_len), pad_id, dtype=torch.long, device=self.device)
        position_ids = torch.zeros((bsz, max_prompt_len), dtype=torch.long, device=self.device)
        kv_valid_mask = torch.zeros(
            (bsz, self.max_model_len), dtype=torch.bool, device=self.device
        )
        cur_seq_lens = torch.zeros(bsz, dtype=torch.long, device=self.device)

        for i, req in enumerate(batch):
            p_len = req.prompt_len
            pad_len = max_prompt_len - p_len
            input_ids[i, pad_len:] = torch.tensor(
                req.prompt_token_ids, dtype=torch.long, device=self.device
            )
            position_ids[i, pad_len:] = torch.arange(p_len, dtype=torch.long, device=self.device)
            kv_valid_mask[i, pad_len:max_prompt_len] = True
            cur_seq_lens[i] = p_len

        slot_indices = torch.arange(bsz, dtype=torch.long, device=self.device)
        util_samples: list[float] = []

        # Step 0: Lockstep padded prefill
        logits = self.model.forward_static_cache(
            input_ids=input_ids,
            position_ids=position_ids,
            static_pool=self.kv_pool,
            slot_indices=slot_indices,
            write_start=0,
            kv_valid_mask=kv_valid_mask,
        )
        gen = torch.Generator(device=self.device).manual_seed(seed)
        next_tokens = sample_tokens(
            logits, [req.sampling_params for req in batch], generator=gen
        )
        now = time.perf_counter()
        for req, tok in zip(batch, next_tokens):
            req.append_output_token(tok, timestamp=now, eos_token_id=self.config.eos_token_id)

        total_reserved_slots = self.max_batch_size * self.max_model_len
        real_tokens = sum(req.prompt_len for req in batch)
        util_samples.append(real_tokens / total_reserved_slots)

        # Lockstep decode until ALL requests in the static batch finish (head-of-line blocking).
        write_pos = max_prompt_len
        step_idx = 1
        while not all(req.is_finished for req in batch):
            dec_input = torch.tensor(
                [[tok] for tok in next_tokens], dtype=torch.long, device=self.device
            )
            dec_pos = cur_seq_lens.unsqueeze(1)
            active_flags = [not req.is_finished for req in batch]
            active_count = sum(1 for flag in active_flags if flag)
            active_mask = torch.tensor(active_flags, dtype=torch.bool, device=self.device)
            kv_valid_mask[:, write_pos] = active_mask
            cur_seq_lens = cur_seq_lens + active_mask.long()

            logits = self.model.forward_static_cache(
                input_ids=dec_input,
                position_ids=dec_pos,
                static_pool=self.kv_pool,
                slot_indices=slot_indices,
                write_start=write_pos,
                kv_valid_mask=kv_valid_mask,
            )
            gen = torch.Generator(device=self.device).manual_seed(seed + step_idx)
            next_tokens = sample_tokens(
                logits, [req.sampling_params for req in batch], generator=gen
            )
            now = time.perf_counter()
            for req, tok in zip(batch, next_tokens):
                if not req.is_finished:
                    req.append_output_token(
                        tok, timestamp=now, eos_token_id=self.config.eos_token_id
                    )

            real_tokens += active_count
            util_samples.append(real_tokens / total_reserved_slots)
            write_pos += 1
            step_idx += 1

        return util_samples

    def generate(
        self, requests: Iterable[GenerationRequest], seed: int = 0
    ) -> EngineRunMetrics:
        req_list = list(requests)
        if not req_list:
            raise ValueError("requests must not be empty")

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)

        start_time = time.perf_counter()
        for req in req_list:
            req.arrival_time = start_time

        util_samples: list[float] = []
        for idx in range(0, len(req_list), self.max_batch_size):
            batch = req_list[idx : idx + self.max_batch_size]
            util_samples.extend(self._run_static_batch(batch, seed=seed + idx * 1000))

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            peak_vram_mb = torch.cuda.max_memory_allocated(self.device) / (1024.0 * 1024.0)
        else:
            peak_vram_mb = 0.0

        total_time_s = time.perf_counter() - start_time
        avg_util = sum(util_samples) / len(util_samples) if util_samples else 0.0

        return aggregate_metrics(
            engine_name="StaticBatchEngine",
            requests=req_list,
            total_time_s=total_time_s,
            peak_vram_mb=peak_vram_mb,
            kv_pool_allocated_mb=self.kv_pool.allocated_bytes() / (1024.0 * 1024.0),
            avg_kv_utilization=avg_util,
            prefix_cache_hit_rate=0.0,
        )
