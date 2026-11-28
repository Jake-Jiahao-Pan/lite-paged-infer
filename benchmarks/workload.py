from __future__ import annotations

import random

from lite_paged_infer.engine.request import GenerationRequest, SamplingParams


def build_skewed_requests(
    num_requests: int = 32,
    vocab_size: int = 32000,
    seed: int = 42,
    short_prompt_range: tuple[int, int] = (24, 72),
    short_out_range: tuple[int, int] = (16, 48),
    long_prompt_range: tuple[int, int] = (192, 384),
    long_out_range: tuple[int, int] = (160, 256),
    long_ratio: float = 0.25,
) -> list[GenerationRequest]:
    """Generate a bimodal/long-tail workload exposing static-batch head-of-line blocking."""
    rng = random.Random(seed)
    requests: list[GenerationRequest] = []
    for idx in range(num_requests):
        is_long = rng.random() < long_ratio
        p_lo, p_hi = long_prompt_range if is_long else short_prompt_range
        o_lo, o_hi = long_out_range if is_long else short_out_range
        p_len = rng.randint(p_lo, p_hi)
        o_len = rng.randint(o_lo, o_hi)
        prompt = [rng.randint(10, vocab_size - 1) for _ in range(p_len)]
        requests.append(
            GenerationRequest(
                request_id=f"skew_{idx}",
                prompt_token_ids=prompt,
                sampling_params=SamplingParams(
                    max_new_tokens=o_len,
                    temperature=0.0,
                    ignore_eos=True,
                ),
            )
        )
    return requests


def build_shared_prefix_requests(
    num_requests: int = 24,
    shared_prefix_len: int = 256,
    suffix_len: int = 32,
    output_len: int = 48,
    num_groups: int = 2,
    vocab_size: int = 32000,
    seed: int = 7,
) -> list[GenerationRequest]:
    """Generate requests sharing long system/RAG prompt prefixes across groups."""
    rng = random.Random(seed)
    prefixes = [
        [rng.randint(10, vocab_size - 1) for _ in range(shared_prefix_len)]
        for _ in range(num_groups)
    ]
    requests: list[GenerationRequest] = []
    for idx in range(num_requests):
        prefix = prefixes[idx % num_groups]
        suffix = [rng.randint(10, vocab_size - 1) for _ in range(suffix_len)]
        requests.append(
            GenerationRequest(
                request_id=f"apc_{idx}",
                prompt_token_ids=prefix + suffix,
                sampling_params=SamplingParams(
                    max_new_tokens=output_len,
                    temperature=0.0,
                    ignore_eos=True,
                ),
            )
        )
    return requests
