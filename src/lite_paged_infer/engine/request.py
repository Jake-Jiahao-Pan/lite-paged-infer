from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import statistics

import torch


class RequestStatus(str, Enum):
    WAITING = "waiting"
    RUNNING = "running"
    PREEMPTED = "preempted"
    FINISHED = "finished"


@dataclass
class SamplingParams:
    """Generation sampling configuration."""

    max_new_tokens: int = 64
    temperature: float = 0.0
    top_p: float = 1.0
    ignore_eos: bool = False


@dataclass
class GenerationRequest:
    """State and lifecycle tracking for a single generation request."""

    request_id: str
    prompt_token_ids: list[int]
    sampling_params: SamplingParams = field(default_factory=SamplingParams)
    arrival_time: float = 0.0
    first_token_time: float | None = None
    finish_time: float | None = None
    output_token_ids: list[int] = field(default_factory=list)
    status: RequestStatus = RequestStatus.WAITING
    num_cached_prefix_tokens: int = 0
    preemption_count: int = 0
    _all_token_ids: list[int] = field(default_factory=list, init=False, repr=False)

    def __post_init__(self) -> None:
        self._all_token_ids = (
            list(self.prompt_token_ids)
            if not self.output_token_ids
            else (self.prompt_token_ids + self.output_token_ids)
        )

    @property
    def prompt_len(self) -> int:
        return len(self.prompt_token_ids)

    @property
    def output_len(self) -> int:
        return len(self.output_token_ids)

    @property
    def all_token_ids(self) -> list[int]:
        expected = len(self.prompt_token_ids) + len(self.output_token_ids)
        if len(self._all_token_ids) != expected:
            self._all_token_ids = (
                list(self.prompt_token_ids)
                if not self.output_token_ids
                else (self.prompt_token_ids + self.output_token_ids)
            )
        return self._all_token_ids

    @property
    def is_finished(self) -> bool:
        return self.status == RequestStatus.FINISHED

    def append_output_token(self, token_id: int, timestamp: float, eos_token_id: int) -> bool:
        """Append generated token, update timestamps, and return True if request finishes."""
        if self.first_token_time is None:
            self.first_token_time = timestamp
        self.output_token_ids.append(token_id)
        if len(self._all_token_ids) + 1 == len(self.prompt_token_ids) + len(self.output_token_ids):
            self._all_token_ids.append(token_id)
        else:
            self._all_token_ids = self.prompt_token_ids + self.output_token_ids

        hit_eos = (not self.sampling_params.ignore_eos) and (token_id == eos_token_id)
        hit_limit = self.output_len >= self.sampling_params.max_new_tokens
        if hit_eos or hit_limit:
            self.finish_time = timestamp
            self.status = RequestStatus.FINISHED
            return True
        return False


def find_prompt_lookup_draft(
    token_ids: list[int],
    max_draft_len: int,
    ngram_sizes: tuple[int, ...] = (3, 2),
) -> list[int]:
    """Find a deterministic suffix n-gram match inside prior tokens for lossless speculative drafting."""
    n_tok = len(token_ids)
    if max_draft_len <= 0 or n_tok < 3:
        return []
    for n in ngram_sizes:
        if n_tok <= n:
            continue
        needle = token_ids[n_tok - n :]
        first = needle[0]
        # Scan backwards from the most recent prior window for cache-hot recency match.
        for start in range(n_tok - n - 1, -1, -1):
            if token_ids[start] == first and token_ids[start : start + n] == needle:
                end = min(n_tok - 1, start + n + max_draft_len)
                if end > start + n:
                    return token_ids[start + n : end]
    return []


@dataclass
class RequestMetrics:
    """Per-request serving latency metrics."""

    request_id: str
    prompt_len: int
    output_len: int
    ttft_ms: float
    tpot_ms: float
    e2e_latency_ms: float
    cached_prefix_tokens: int
    preemption_count: int


@dataclass
class EngineRunMetrics:
    """Aggregated serving benchmark metrics for an engine run."""

    engine_name: str
    num_requests: int
    total_prompt_tokens: int
    total_output_tokens: int
    total_time_s: float
    output_throughput_tok_s: float
    total_throughput_tok_s: float
    ttft_mean_ms: float
    ttft_p50_ms: float
    ttft_p99_ms: float
    tpot_mean_ms: float
    tpot_p50_ms: float
    tpot_p99_ms: float
    e2e_mean_ms: float
    peak_vram_mb: float
    kv_pool_allocated_mb: float
    avg_kv_utilization: float
    prefix_cache_hit_rate: float
    num_preemptions: int
    per_request: list[RequestMetrics] = field(default_factory=list)


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    k = (len(ordered) - 1) * (pct / 100.0)
    f = int(k)
    c = min(f + 1, len(ordered) - 1)
    if f == c:
        return ordered[f]
    return ordered[f] + (ordered[c] - ordered[f]) * (k - f)


def sample_tokens(
    logits: torch.Tensor,
    params_list: list[SamplingParams],
    generator: torch.Generator | None = None,
) -> list[int]:
    """Sample next token IDs from [N, vocab_size] logits supporting greedy & top-p."""
    if logits.numel() == 0:
        return []
    if all(p.temperature <= 0.0 for p in params_list):
        return torch.argmax(logits, dim=-1).tolist()

    out_ids: list[int] = []
    for idx, params in enumerate(params_list):
        row = logits[idx]
        if params.temperature <= 0.0:
            out_ids.append(int(torch.argmax(row).item()))
            continue
        scaled = row.float() / params.temperature
        probs = torch.softmax(scaled, dim=-1)
        if 0.0 < params.top_p < 1.0:
            sorted_probs, sorted_idx = torch.sort(probs, descending=True)
            cum_probs = torch.cumsum(sorted_probs, dim=-1)
            remove_mask = (cum_probs - sorted_probs) >= params.top_p
            sorted_probs = sorted_probs.masked_fill(remove_mask, 0.0)
            sorted_probs = sorted_probs / sorted_probs.sum().clamp_min(1e-12)
            sampled = torch.multinomial(sorted_probs, num_samples=1, generator=generator)
            out_ids.append(int(sorted_idx[sampled].item()))
        else:
            sampled = torch.multinomial(probs, num_samples=1, generator=generator)
            out_ids.append(int(sampled.item()))
    return out_ids


def aggregate_metrics(
    engine_name: str,
    requests: list[GenerationRequest],
    total_time_s: float,
    peak_vram_mb: float,
    kv_pool_allocated_mb: float,
    avg_kv_utilization: float,
    prefix_cache_hit_rate: float,
) -> EngineRunMetrics:
    """Compute TTFT, TPOT, throughput, and memory metrics across finished requests."""
    req_metrics: list[RequestMetrics] = []
    ttfts: list[float] = []
    tpots: list[float] = []
    e2es: list[float] = []
    total_prompt = 0
    total_output = 0
    total_preemptions = 0

    for req in requests:
        assert req.first_token_time is not None and req.finish_time is not None
        ttft_ms = (req.first_token_time - req.arrival_time) * 1000.0
        e2e_ms = (req.finish_time - req.arrival_time) * 1000.0
        decode_steps = max(0, req.output_len - 1)
        tpot_ms = (
            ((req.finish_time - req.first_token_time) * 1000.0 / decode_steps)
            if decode_steps > 0
            else 0.0
        )
        req_metrics.append(
            RequestMetrics(
                request_id=req.request_id,
                prompt_len=req.prompt_len,
                output_len=req.output_len,
                ttft_ms=ttft_ms,
                tpot_ms=tpot_ms,
                e2e_latency_ms=e2e_ms,
                cached_prefix_tokens=req.num_cached_prefix_tokens,
                preemption_count=req.preemption_count,
            )
        )
        ttfts.append(ttft_ms)
        if decode_steps > 0:
            tpots.append(tpot_ms)
        e2es.append(e2e_ms)
        total_prompt += req.prompt_len
        total_output += req.output_len
        total_preemptions += req.preemption_count

    safe_time = max(total_time_s, 1e-9)
    return EngineRunMetrics(
        engine_name=engine_name,
        num_requests=len(requests),
        total_prompt_tokens=total_prompt,
        total_output_tokens=total_output,
        total_time_s=total_time_s,
        output_throughput_tok_s=total_output / safe_time,
        total_throughput_tok_s=(total_prompt + total_output) / safe_time,
        ttft_mean_ms=statistics.fmean(ttfts) if ttfts else 0.0,
        ttft_p50_ms=_percentile(ttfts, 50.0),
        ttft_p99_ms=_percentile(ttfts, 99.0),
        tpot_mean_ms=statistics.fmean(tpots) if tpots else 0.0,
        tpot_p50_ms=_percentile(tpots, 50.0),
        tpot_p99_ms=_percentile(tpots, 99.0),
        e2e_mean_ms=statistics.fmean(e2es) if e2es else 0.0,
        peak_vram_mb=peak_vram_mb,
        kv_pool_allocated_mb=kv_pool_allocated_mb,
        avg_kv_utilization=avg_kv_utilization,
        prefix_cache_hit_rate=prefix_cache_hit_rate,
        num_preemptions=total_preemptions,
        per_request=req_metrics,
    )
