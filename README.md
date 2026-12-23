# lite-paged-infer

[![CI](https://github.com/Jake-Jiahao-Pan/lite-paged-infer/actions/workflows/ci.yml/badge.svg)](https://github.com/Jake-Jiahao-Pan/lite-paged-infer/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A single-GPU LLM inference engine written from scratch in PyTorch and Triton. It implements paged KV cache management, automatic prefix caching, continuous batching, full and piecewise CUDA graphs, weight/KV quantization (`W8A16`, folded AWQ `W4A16`, `INT8`, `INT8-Had`), prompt-lookup speculative decoding, and a zero-dependency OpenAI-compatible HTTP/SSE server.

## Overview

- **Model & loading (`src/lite_paged_infer/model/`)**: Pre-norm Llama/Qwen2 decoder with `meta`-device instantiation and chunked `.safetensors` mmap loading, zero-duplicate shared storage for packed QKV and Gate+Up weights, per-channel `W8A16` quantization, folded AWQ `W4A16` (`group_size=32`, scales folded into `post_attention_layernorm`, `gate/up_proj`, and `down_proj` offline), and offline Hadamard folding into `o_proj` for `int8_had` KV cache.
- **KV cache & scheduling (`src/lite_paged_infer/kv_cache/`, `src/lite_paged_infer/engine/`)**: Reference-counted LRU physical block pool with chained `blake2b` prefix caching, iteration-level continuous batching with chunked prefill and preemption, double-buffered async decode overlap with deferred EOS block release, greedy-path full decode CUDA graphs (`[2..64]`, sampling graphs captured lazily), shared-workspace piecewise CUDA graphs (`[32..1536]`), and prompt-lookup speculative decoding with KV slot rollback.
- **Triton kernels (`src/lite_paged_infer/kernels/`)**: Block-tiled `tl.dot` paged prefill, GQA-grouped `tl.dot` paged decode with power-of-2 Split-K FlashDecoding, fused QKV RoPE + Walsh-Hadamard + KV scatter, in-place `Add+RMSNorm`, fused `Gate+Up+SiLU` (`FP16`/`W8A16`/`W4A16`), deterministic Split-K fused with `Add+RMSNorm` (`M <= 32` across `o_proj` and `down_proj`), 2-stage fused LM-head + block-argmax (`FP16`/`W8A16`/`W4A16`), and single-kernel tied 4-bit embedding lookup.
- **Serving (`src/lite_paged_infer/server/`)**: Pure-stdlib `asyncio` HTTP/1.1 + SSE server (`lite-paged-serve`) supporting `/health`, `/v1/models`, `/v1/completions`, and `/v1/chat/completions`, online continuous batching with async CUDA-graph decode overlap, multi-character stop-string prefix holdback buffering, and client-disconnect KV reclamation.

![lite-paged-infer Architecture](docs/architecture.svg)

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for subsystem details and [docs/ROADMAP.md](docs/ROADMAP.md) for implemented components and open items.

---

## Benchmarks

All GPU benchmarks below were measured on an **NVIDIA GeForce RTX 4070 Laptop GPU (8 GB, AC power)** using `Qwen/Qwen2.5-0.5B-Instruct` (`torch 2.10.0+cu128`, `triton 3.6.0`, `transformers 4.57.6`, `vllm 0.19.0`). Raw JSON logs and plotting scripts are under [`benchmarks/results/`](benchmarks/results/).

### 1. External Baselines (`Qwen2.5-0.5B-Instruct` vs. HuggingFace & vLLM)

Measured in isolated subprocesses (`benchmarks/bench_external_baselines.py --backend all`) on a deterministic 24-request skewed workload (`2,040` prompt tokens, `1,482` output tokens: 6 long requests with `192–256` input / `128–192` output tokens and 18 short requests with `32–64` input / `16–32` output tokens, `max_num_seqs=16`, warmed up prior to timing):

![External Baselines Comparison](benchmarks/results/external_baselines.png)

| Engine / Backend | Precision & Mode | Output (tok/s) | Total (tok/s) | E2E Time (s) | TPOT P50 | TTFT P50 | Peak VRAM | vs. vLLM Graph |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `HF Transformers (batched)` | FP16, left-padded static waves | 101.15 | 240.39 | 14.65 | — | — | 1113.0 MB | 0.08x |
| `StaticBatch (ours)` | FP16, static pre-allocated KV | 128.68 | 305.82 | 11.52 | 32.19 ms | 116.56 ms | 1209.5 MB | 0.10x |
| `Paged PyTorch (ours)` | FP16, eager continuous batching | 245.80 | 584.14 | 6.03 | 28.07 ms | 213.27 ms | 1142.4 MB | 0.19x |
| `Paged Triton Eager (ours)` | FP16, Triton ops & paged attn | 373.95 | 888.70 | 3.96 | 15.54 ms | 39.67 ms | 1127.6 MB | 0.95x vs Eager |
| `vLLM (Eager, 0.19.0)` | FP16, `enforce_eager=True` | 393.34 | 934.77 | 3.77 | — | — | — | 0.30x |
| `vLLM (CUDA Graph, 0.19.0)` | FP16, `enforce_eager=False` | 1300.37 | 3090.36 | 1.14 | — | — | — | 1.00x |
| `Paged Triton + Async CUDAGraph` | FP16, async overlap + Split-K+AddNorm | 1570.05 | 3731.24 | 0.94 | 4.77 ms | 31.77 ms | 1207.4 MB | 1.21x |
| `Paged Triton + INT8-Had KV` | FP16 wt, `int8_had` KV, folded $W_O$ | 1547.14 | 3676.81 | 0.96 | 4.86 ms | 32.65 ms | 1237.0 MB | 1.19x |
| `Paged Triton W8A16 + CUDAGraph` | `int8` wt, Split-K+AddNorm, fused argmax | 2734.43 | 6498.41 | 0.54 | 2.90 ms | 30.59 ms | 604.5 MB | 2.10x |
| `Paged Triton W8A16 + INT8-Had` | `int8` wt + `int8_had` KV, CUDA graphs | 2639.53 | 6272.89 | 0.56 | 2.89 ms | 31.65 ms | 597.2 MB | 2.03x |
| `Paged Triton W4-AWQ + CUDAGraph` | AWQ `int4` g32 MLP+LM, `int8` attn | 2931.59 | 6966.97 | 0.51 | 2.81 ms | 55.56 ms* | 455.1 MB | 2.25x |

*Note: On `Qwen2.5-0.5B` with a 128-bit GDDR6 bus (~225 GB/s sustained), 75% of decode steps in this skewed workload run at $B \le 6$ and are DRAM-bandwidth and SM-occupancy bound. Isolated single-backend runs measured `1619.8 tok/s` (`0.915 s`, `4.60 ms` TPOT) for FP16 and `3017.4–3034.9 tok/s` (`0.488–0.491 s`, `2.60 ms` TPOT, `42.97 ms` TTFT after keeping prefill `BLOCK_M=32`) for `W4-AWQ`; the table above reports the single contiguous suite in [`external_baselines.json`](benchmarks/results/external_baselines.json).*

### 2. Prompt-Lookup Speculative Decoding (Context-Copying / RAG)

Measured on `Qwen2.5-0.5B-Instruct` with 4 concurrent context-copying requests, 96 output tokens, `draft_len=5`, and Piecewise-32 verification ([`speculative_benchmark.json`](benchmarks/results/speculative_benchmark.json)):

| Configuration | E2E Time (s) | Output (tok/s) | TPOT P50 | Acceptance Rate | Speedup / Parity |
| --- | ---: | ---: | ---: | ---: | --- |
| `FP16 Async + CUDAGraph` (`draft=0`) | 0.4309 | 891.23 | 4.29 ms | — | 1.00x baseline |
| `FP16 + PromptLookup` (`draft=5`) | 0.1195 | 3214.45 | 1.01 ms | 90.59% (308/340) | 3.61x (4/4 bit-exact) |
| `W8A16 + PromptLookup` (`draft=5`) | 0.0916 | 4189.99 | 0.73 ms | 90.59% (308/340) | 4.70x |
| `W4-AWQ + PromptLookup` (`draft=5`) | 0.1036 | 3706.93 | 0.79 ms | 90.59% (308/340) | 4.16x |

### 3. Triton Kernel Microbenchmarks & Ablations

Stand-alone kernel timings (`benchmarks/bench_triton_kernels.py`, [`triton_benchmark.json`](benchmarks/results/triton_benchmark.json)) and 24-layer CUDA-graph interleaved A/B timings on RTX 4070:

![Triton Kernel & Engine Speedup](benchmarks/results/triton_kernel_speedup.png)

| Kernel / Path | Shape / Config | Baseline | Triton / Fused | Speedup |
| --- | --- | ---: | ---: | ---: |
| Fused `Add+RMSNorm` | `T=8, D=1536` | 31.77 us (PyTorch) | 6.19 us | 5.13x |
| Fused `Add+RMSNorm` | `T=1024, D=1536` | 134.63 us (93.5 GB/s) | 62.95 us (199.9 GB/s) | 2.14x |
| Paged Prefill (`tl.dot`) | `B=8, Q=256, Pfx=64` | 1.144 ms (PyTorch) | 0.127 ms | 9.01x |
| Paged Prefill (`tl.dot`) | `B=16, Q=512, Pfx=128` | 2.509 ms (PyTorch) | 0.800 ms | 3.13x |
| Paged Decode (`GQA tl.dot`) | `B=16, L=1024` | 0.579 ms (36.9 MB temp) | 0.057 ms (0.25 MB temp) | 10.14x |
| Paged Decode (`GQA tl.dot`) | `B=32, L=2048` | 3.408 ms (147.6 MB temp) | 0.189 ms (0.05 MB temp) | 18.08x |
| 24-Layer `W8` / `W4` Fused `Gate+Up+SiLU` (`BN=32, s=2`) | `B=16, H=896, I=4864` | 0.918 / 0.798 ms (2-kernel) | 0.874 / 0.752 ms | 1.05x / 1.06x |
| 24-Layer `M=32` `W8` / `W4` `Down+AddNorm` (`SK=4`) | `M=32, H=896, I=4864` | 1.456 / 1.735 ms (separate) | 0.899 / 0.834 ms | 1.62x / 2.08x |
| `FP16` LM-Head Block-Argmax (`BN=128, BK=128`) | `B=6 / B=16, V=151936` | 1.958 / 2.035 ms (`BN=64`) | 1.757 / 1.676 ms | 1.11x / 1.21x |
| E2E `Qwen2.5-0.5B` (16 reqs, `conc=4/8/16`) | PyTorch vs Triton+Graph | 118.4 / 205.0 / 246.4 tok/s | 600.1 / 1066.1 / 1234.4 tok/s | 5.01x–5.20x |

### 4. Split-K FlashDecoding & Quantization Perplexity

#### Split-K FlashDecoding (`B=1..4, L=512..4096`)
![Split-K FlashDecoding and INT8 KV](benchmarks/results/int8_flash_decode.png)

| Batch & Context | Splits ($K$) | PyTorch Gather | Triton 1-Stage | Split-K FP16 | Split-K INT8 | vs. 1-Stage / PyTorch |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `B=1, L=512` | 16 | 0.132 ms | 0.034 ms | 0.013 ms | 0.014 ms | 2.49x / 9.80x |
| `B=1, L=1024` | 16 | 0.129 ms | 0.054 ms | 0.015 ms | 0.016 ms | 3.67x / 8.70x |
| `B=1, L=2048` | 16 | 0.155 ms | 0.100 ms | 0.019 ms | 0.022 ms | 5.18x / 8.02x |
| `B=1, L=4096` | 16 | 0.231 ms | 0.192 ms | 0.028 ms | 0.034 ms | 6.84x / 8.23x |
| `B=2, L=2048` | 16 | 0.213 ms | 0.101 ms | 0.024 ms | 0.027 ms | 4.27x / 8.99x |
| `B=4, L=2048` | 16 | 0.362 ms | 0.107 ms | 0.034 ms | 0.037 ms | 3.16x / 10.70x |

#### WikiText-2 Perplexity (`Qwen2.5-0.5B-Instruct`)
Evaluated on `wikitext-2-raw-v1` test split (`1,792` tokens across `8 x 256` sequences; AWQ calibrated on 8 disjoint general texts with zero WikiText overlap) and 100-step EN/ZH greedy generation ([`real_model_int8_eval.json`](benchmarks/results/real_model_int8_eval.json)):

![Real Qwen2.5 Quantization Perplexity](benchmarks/results/real_model_int8_ppl.png)

| Mode | Bits (Wt / KV) | 1-Seq KV Pool | WikiText-2 PPL | PPL Delta | Logit Cosine / KL | Notes |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `FP16` | W16 / KV16 | 3.75 MB | 21.620 | ref | ref | 1207.4 MB Peak VRAM |
| `W8A16` | W8 / KV16 | 3.75 MB | 21.526 | -0.093 (-0.43%) | 0.99926 / 0.00326 | 2734.4 tok/s, 604.5 MB VRAM |
| `INT8-Had` (`g16`) | W16 / KV8 | 2.11 MB (-43.7%) | 22.171 | +0.551 (+2.55%) | 0.99882 / 0.01017 | 100-step match: EN 42, ZH 71 |
| `W8A16 + INT8-Had` | W8 / KV8 | 2.11 MB (-43.7%) | 22.237 | +0.617 (+2.85%) | 0.99803 / 0.01355 | 2639.5 tok/s, 597.2 MB VRAM |
| `INT8` (per-head sym) | W16 / KV8 | 1.93 MB (-48.4%) | 22.948 | +1.329 (+6.15%) | 0.99486 / 0.05067 | 100-step match: EN 19, ZH 19 |
| `W4-AWQ` (`g32`) | W4+W8 / KV16 | 3.75 MB | 23.072 | +1.452 (+6.72%) | 0.98786 / 0.10057 | 2931.6 tok/s, 455.1 MB VRAM (vs uncalib sym W4 +25.95%) |

### 5. KV Memory Utilization

Static pre-allocation (`max_model_len=1024`) vs. Paged KV Cache under a 256 MB KV budget (`40–768` skewed sequences, `Qwen2.5-0.5B` KV geometry):

![KV Memory Utilization](benchmarks/results/memory_utilization.png)

| Strategy | Block Size | Max Concurrent Reqs | Physical Utilization / Logical Capacity | Waste / Sharing |
| --- | ---: | ---: | --- | --- |
| Static Pre-allocation (`max_model_len=1024`) | — | 21 | 14.0% physical | 86.0% internal waste (depends on configured `max_model_len`) |
| Paged KV Cache | 4 | 96 (4.57x) | 99.4% physical | 0.6% tail waste |
| Paged KV Cache | 16 | 92 (4.38x) | 96.7% physical | 3.3% tail waste |
| Paged + Prefix Cache (shared 256) | 16 | 198 (9.43x) | 3.24x equiv. logical token capacity (`70,778 / 21,824`) | Zero-copy prefix dedup |

Additional plots (`throughput_latency_comparison.png`, `prefix_cache_ablation.png`) are in [`benchmarks/results/`](benchmarks/results/).

---

## Verification

| Check | Scope | Result |
| --- | --- | --- |
| Unit & kernel test suite | 31 tests across `BlockManager`, `hf_loader` meta-init, Triton ops, Split-K+`Add+RMSNorm`, fused `Gate+Up+SiLU`, `W8A16`/`W4-AWQ`, async decode + early EOS, speculative rollback, and OpenAI HTTP/SSE server (CPU + CUDA) | 31/31 pass on CUDA; 16/16 non-CUDA tests pass on GitHub Actions CI |
| Synthetic HF logit parity | `Qwen2ForCausalLM` and `LlamaForCausalLM` full logits | `0.000e+00` (`cu128`) max logit diff |
| Real `Qwen2.5-0.5B-Instruct` parity | EN (`45 -> 44` tokens) & ZH (`51 -> 35` tokens) greedy generation vs HF `transformers` (`repetition_penalty=1.0`) across Static, Paged PyTorch, and Paged Triton + CUDA Graph | EN Step-0 diff `0.000e+00`, ZH `3.516e-02`; 100% exact token match ([`hf_real_parity.json`](benchmarks/results/hf_real_parity.json)) |

---

## Limitations

- **Single-GPU, single-process**: No tensor parallelism, pipeline parallelism, or multi-worker HTTP load balancing. `SamplingParams` supports greedy, `temperature`, `top_p`, and multi-character `stop` strings; non-greedy sampling falls back to lazily captured logits-returning graphs.
- **Hardware & model scale**: End-to-end benchmarks are measured on a 0.5B model on an 8 GB laptop GPU (RTX 4070 Mobile). Larger models (`7B+`) and datacenter GPUs shift the compute/bandwidth balance and tile preferences.
- **Prompt-lookup speculative fit**: Speedups depend on n-gram match rates (RAG, summarization, code editing). At high concurrency with low acceptance rates, piecewise verification is slower than async full decode graphs.
- **4-bit quantization on small models**: Quantizing both MLP and tied 152K-vocab `embed/lm_head` to 4-bit (`g32`) on a 0.5B model increases WikiText-2 PPL by `+6.72%`. Passing `awq_quantize_lm_head=False` keeps the tied vocabulary in `W8A16` for tighter accuracy, and `weight_quant="int8"` preserves baseline PPL (`-0.43%`).

---

## Quick Start

```bash
# Install
pip install -e ".[hf]"

# Run unit, parity, kernel, and OpenAI HTTP/SSE tests
PYTHONPATH=src python -m unittest discover -s tests -v

# Start the OpenAI-compatible HTTP/SSE server
PYTHONPATH=src python -m lite_paged_infer.server \
  --model-dir /path/to/Qwen2.5-0.5B-Instruct --weight-quant int8 --port 8000

# Example streaming request
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"Explain PagedAttention briefly."}],"max_tokens":64,"stream":true}'

# Real checkpoint parity check
PYTHONPATH=src:. python benchmarks/bench_parity_hf.py --model-dir /path/to/Qwen2.5-0.5B-Instruct --dtype float16

# External baselines (HF, vLLM, FP16, INT8-Had, W8A16, W4-AWQ)
PYTHONPATH=src:. python benchmarks/bench_external_baselines.py --model-dir /path/to/Qwen2.5-0.5B-Instruct

# Kernel, quantization PPL, Split-K, and speculative RAG benchmarks
PYTHONPATH=src:. python benchmarks/bench_triton_kernels.py
PYTHONPATH=src:. python benchmarks/bench_int8_and_flash_decode.py
PYTHONPATH=src:. python benchmarks/bench_real_model_int8.py --model-dir /path/to/Qwen2.5-0.5B-Instruct
PYTHONPATH=src:. python benchmarks/bench_speculative.py --model-dir /path/to/Qwen2.5-0.5B-Instruct
```

## Repository Layout

```text
lite-paged-infer/
├── src/lite_paged_infer/
│   ├── model/         # Decoder layers, safetensors meta loader, fused packing, W8A16, AWQ W4A16, Hadamard folding
│   ├── kernels/       # Triton paged prefill/decode, Split-K+AddNorm, Gate+Up+SiLU, LM-head argmax, RoPE+KV write
│   ├── kv_cache/      # BlockAllocator (LRU + blake2b APC), BlockManager (async slots + rollback), KV pools
│   ├── engine/        # ContinuousBatchScheduler, PagedLLMEngine (async decode, full & piecewise CUDA graphs, spec)
│   └── server/        # Stdlib asyncio OpenAI-compatible HTTP/1.1 + SSE server
├── tests/             # Unit, parity, Triton kernel, quantization, CUDA graph, and HTTP/SSE server tests
├── benchmarks/        # Parity, HF/vLLM baselines, kernel microbenchmarks, WikiText-2 PPL, RAG speculative, plots
└── docs/              # Architecture diagram & design notes, roadmap
```
