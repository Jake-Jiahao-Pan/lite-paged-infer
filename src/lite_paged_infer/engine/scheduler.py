from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

from lite_paged_infer.engine.request import (
    GenerationRequest,
    RequestStatus,
    find_prompt_lookup_draft,
)
from lite_paged_infer.kv_cache.block_manager import BlockManager


@dataclass
class SchedulerConfig:
    """Configuration for iteration-level continuous batching."""

    max_num_seqs: int = 32
    max_num_batched_tokens: int = 2048
    enable_chunked_prefill: bool = True
    speculative_draft_tokens: int = 0


@dataclass
class ScheduledChunk:
    """One active sequence scheduled in the current forward iteration."""

    request: GenerationRequest
    num_tokens: int
    is_prefill: bool
    will_sample: bool
    draft_tokens: list[int] = field(default_factory=list)


@dataclass
class SchedulerOutput:
    """Plan produced by ContinuousBatchScheduler for a single engine step."""

    prefill_chunks: list[ScheduledChunk] = field(default_factory=list)
    decode_chunks: list[ScheduledChunk] = field(default_factory=list)
    preempted_requests: list[GenerationRequest] = field(default_factory=list)

    @property
    def is_empty(self) -> bool:
        return not self.prefill_chunks and not self.decode_chunks


class ContinuousBatchScheduler:
    """Iteration-level scheduler with FCFS admission, chunked prefill, and preemption."""

    def __init__(self, config: SchedulerConfig, block_manager: BlockManager) -> None:
        self.config = config
        self.block_manager = block_manager
        self.waiting: deque[GenerationRequest] = deque()
        self.running: list[GenerationRequest] = []

    def add_request(self, request: GenerationRequest) -> None:
        request.status = RequestStatus.WAITING
        self.waiting.append(request)

    def has_unfinished_requests(self) -> bool:
        return bool(self.waiting or self.running)

    def _preempt_request(self, req: GenerationRequest) -> None:
        self.block_manager.free_sequence(req.request_id)
        req.status = RequestStatus.PREEMPTED
        req.preemption_count += 1
        self.waiting.appendleft(req)

    def schedule(self) -> SchedulerOutput:
        """Select running decode/prefill continuation work and admit new waiting requests."""
        output = SchedulerOutput()
        token_budget = self.config.max_num_batched_tokens

        # Phase 1: Schedule currently RUNNING sequences (decode steps and chunked prefill tails).
        scheduled_running: list[GenerationRequest] = []
        deferred_running: list[GenerationRequest] = []
        idx = 0
        while idx < len(self.running):
            req = self.running[idx]
            all_tokens = req.all_token_ids
            computed = self.block_manager.get_num_computed_tokens(req.request_id)
            remaining = len(all_tokens) - computed
            if remaining <= 0:
                raise RuntimeError(f"Sequence {req.request_id} has invalid remaining={remaining}")

            is_decode = remaining == 1 and req.output_len > 0
            draft_tokens: list[int] = []
            if is_decode:
                if (
                    self.config.speculative_draft_tokens > 0
                    and req.sampling_params.temperature <= 0.0
                    and token_budget >= 2
                ):
                    rem_out = req.sampling_params.max_new_tokens - req.output_len
                    if rem_out > 1:
                        max_d = min(
                            self.config.speculative_draft_tokens,
                            rem_out - 1,
                            token_budget - 1,
                        )
                        draft_tokens = find_prompt_lookup_draft(all_tokens, max_d)
                req_tokens = 1 + len(draft_tokens)
            elif self.config.enable_chunked_prefill:
                req_tokens = min(remaining, token_budget)
            else:
                req_tokens = remaining

            if req_tokens <= 0 or req_tokens > token_budget:
                # Defer continuation to next step if token budget is temporarily saturated.
                deferred_running.append(req)
                idx += 1
                continue

            target_len = computed + req_tokens
            while not self.block_manager.can_append_tokens(req.request_id, target_len):
                if draft_tokens:
                    draft_tokens = []
                    req_tokens = 1
                    target_len = computed + 1
                    continue
                # Evict the newest lower-priority running sequence to reclaim KV blocks.
                if len(self.running) - 1 > idx:
                    victim = self.running.pop()
                    self._preempt_request(victim)
                    output.preempted_requests.append(victim)
                elif scheduled_running:
                    victim = scheduled_running.pop()
                    self._preempt_request(victim)
                    output.preempted_requests.append(victim)
                else:
                    raise RuntimeError(
                        f"KV cache capacity ({self.block_manager.num_total_blocks} blocks) "
                        f"too small to hold single sequence {req.request_id} (len={target_len})."
                    )

            is_pure_decode = is_decode and not draft_tokens
            will_sample = (computed + 1 == len(all_tokens)) if draft_tokens else (target_len == len(all_tokens))
            chunk = ScheduledChunk(
                request=req,
                num_tokens=req_tokens,
                is_prefill=not is_pure_decode,
                will_sample=will_sample,
                draft_tokens=draft_tokens,
            )
            if is_pure_decode:
                output.decode_chunks.append(chunk)
            else:
                output.prefill_chunks.append(chunk)

            token_budget -= req_tokens
            scheduled_running.append(req)
            idx += 1

        self.running = deferred_running + scheduled_running

        # Phase 2: Admit WAITING / PREEMPTED requests while seq slot and token budget remain.
        while self.waiting and len(self.running) < self.config.max_num_seqs and token_budget > 0:
            req = self.waiting[0]
            all_tokens = req.all_token_ids
            if not self.block_manager.can_allocate_sequence(all_tokens):
                break

            req_preview_cost = (
                1
                if self.config.enable_chunked_prefill
                else len(all_tokens)
            )
            if token_budget < req_preview_cost:
                break

            self.waiting.popleft()
            table = self.block_manager.allocate_sequence(req.request_id, all_tokens)
            req.status = RequestStatus.RUNNING
            req.num_cached_prefix_tokens = table.num_cached_tokens
            self.running.append(req)

            remaining = len(all_tokens) - table.num_computed_tokens
            req_tokens = (
                min(remaining, token_budget) if self.config.enable_chunked_prefill else remaining
            )
            if req_tokens <= 0:
                continue

            target_len = table.num_computed_tokens + req_tokens
            if not self.block_manager.can_append_tokens(req.request_id, target_len):
                # Roll back admission if KV blocks cannot fit even after cache matching.
                self.running.pop()
                self.block_manager.free_sequence(req.request_id)
                req.status = RequestStatus.WAITING
                self.waiting.appendleft(req)
                break

            output.prefill_chunks.append(
                ScheduledChunk(
                    request=req,
                    num_tokens=req_tokens,
                    is_prefill=True,
                    will_sample=(target_len == len(all_tokens)),
                )
            )
            token_budget -= req_tokens

        return output

    def finish_request(self, req: GenerationRequest) -> None:
        self.block_manager.free_sequence(req.request_id)
        if req in self.running:
            self.running.remove(req)
