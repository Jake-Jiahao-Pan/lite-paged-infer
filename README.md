# lite-paged-infer

**A lightweight LLM inference engine built from scratch in pure PyTorch**, implementing **PagedAttention KV Cache Management**, **Automatic Prefix Caching (APC)**, and **Iteration-Level Continuous Batching** with **Chunked Prefill** and **Preemption**—evaluated apples-to-apples against a static-batching baseline on an **NVIDIA RTX 4070 Laptop GPU (8 GB)**.

[![Tests](https://img.shields.io/badge/tests-17%2F17%20passing-brightgreen)](#verification--numerical-parity)
[![HF Parity](https://img.shields.io/badge/HF%20logit%20parity-%3C%205e--7-blue)](#verification--numerical-parity)
[![Triton Kernels](https://img.shields.io/badge/Triton%203.6-FlashDecoding%20%2B%20INT8%20KV-purple)](#5-split-k-flashdecoding--int8-kv-cache-quantization)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.6%2B%20CUDA-ee4c2c)](#quick-start)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## Key Engineering Highlights

- **Pure PyTorch Modern Decoder Core (`src/lite_paged_infer/model/`)**: From-scratch `RMSNorm`, arbitrary-position `RotaryEmbedding` (RoPE), `SwiGLU`, and Grouped-Query Attention (`GQA`) with zero `transformers` model-class dependencies. Verified to **$< 5 \times 10^{-7}$ max logit error** against official HuggingFace `Qwen2ForCausalLM` and `LlamaForCausalLM` (`fp32`), with `safetensors` checkpoint loading via `load_hf_weights`.
- **Paged KV Cache & Rolling-Hash Prefix Caching (`src/lite_paged_infer/kv_cache/`)**:
  - Contiguous physical GPU block pool `[num_blocks, block_size, num_kv_heads, head_dim]` per layer with vectorized GPU scatter writes (`slot_mapping`) and zero-KV-copy GQA batched decode.
  - `BlockAllocator` with O(1) `OrderedDict` LRU eviction, per-block reference counting, and 128-bit `blake2b` rolling prefix hashes (`(parent_hash, block_tokens)`) for zero-copy **Automatic Prefix Caching**.
- **Iteration-Level Continuous Batching (`src/lite_paged_infer/engine/`)**:
  - `ContinuousBatchScheduler` executes mixed prefill + decode ragged batches, supports **Chunked Prefill** under configurable `max_num_batched_tokens`, reclaims blocks immediately upon EOS, and performs **preemption + deterministic recomputation** when physical blocks saturate.
  - Paired with `StaticBatchLLMEngine` (left-padded static KV pre-allocation + lockstep decode) sharing exact model weights for rigorous system ablation.

- **Custom Triton GPU Kernels (`src/lite_paged_infer/kernels/`, WSL2 Linux + CUDA)**:
  - **Fused Residual-Add + RMSNorm (`triton_fused_add_rms_norm`)**: Single-pass SRAM kernel fusing residual addition and normalization across all layer boundaries, eliminating an HBM round-trip (**2.36x–12.71x** faster than PyTorch eager, up to **184.8 GB/s**).
  - **Online-Softmax Block-Tiled PagedAttention (`triton_paged_decode_attention`)**: Reads non-contiguous physical KV blocks directly via `block_tables` without materializing `k_cache[block_tables]` gather copies (**2.57x–17.52x** kernel speedup, reducing temporary HBM workspace from **147.6 MB to 0.05 MB** at `B=32, L=2048` and boosting end-to-end `conc=8` serving throughput by **3.40x**).
  - **Two-Stage Split-K FlashDecoding (`_flash_decode_splitk_stage1/2`)**: Partitions KV blocks across GPU SMs at low batch size / long context and combines partial outputs via exact log-sum-exp (`lse`) reduction—delivering **2.54x–5.63x** speedup over 1-stage Triton (`B=1, L=512..4096`) and **up to 10.77x** over PyTorch gather.
  - **Symmetric Per-Token-Per-Head INT8 KV Cache (`kv_quant="int8"`)**: Cuts KV cache memory by **48.44%** (**2.14x** higher concurrency than FP16 Paged, **9.38x** over Static) with **on-the-fly SRAM register dequantization** in Triton and **`0.999974` logit cosine similarity** (`3e-06` KL divergence).

---

## System Architecture

```mermaid
flowchart LR
    Q[Waiting / Preempted Queue] --> S[ContinuousBatchScheduler]
    S -->|Admit / Chunk / Preempt| BM[BlockManager & Prefix Cache]
    BM -->|slot_mapping & block_tables| E[PagedLLMEngine]
    E -->|Packed Ragged Tokens| M[DecoderCausalLM]
    M <-->|Gather / Scatter KV| KVP[PagedKVCachePool]
    M -->|Sampled Logits| S
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for detailed data-flow and block-lifecycle invariants.

---

## Verification & Numerical Parity

17 unit, kernel-parity, quantization, and end-to-end tests are verified across Windows (`torch 2.6.0+cu124`, 12/12 non-Triton tests pass; Triton tests cleanly skip) and WSL2 Ubuntu-22.04 (`torch 2.10.0+cu128` + `triton 3.6.0`, all 16 CUDA/Triton tests pass):

| Check | Scope | Result |
| --- | --- | --- |
| `test_hf_qwen2_and_llama_logit_parity` | Full forward logits vs HF `Qwen2ForCausalLM` & `LlamaForCausalLM` | **Max diff `4.768e-07` (Qwen2), `4.172e-07` (Llama)** |
| `test_parity_cpu_fp32` / `test_parity_cuda_fp16` | Fragmented random physical block tables + mixed prefill/decode + chunked prefill | **Matches dense reference (`atol < 1e-5` fp32, `< 5e-3` fp16)** |
| `test_triton_kernels` | `triton_rms_norm`, `triton_fused_add_rms_norm`, `triton_paged_decode_attention` (GQA `14/2`, `8/8`, `12/2`; `bs=4,16,32`) & E2E engine parity | **All 3 suites passed (`atol < 5e-3` fp16, exact token match)** |
| `test_int8_and_flash_decode` | INT8 roundtrip & 48.4% savings, Split-K FlashDecoding (`splits=1,2,4,8,16` on FP16 & INT8), E2E FlashDecoding & INT8 engine parity | **All 4 suites passed (`atol < 5e-3`, exact token parity)** |
| `test_block_manager` | Block allocation, refcounting, APC sharing, LRU eviction | **Passed** |
| `test_engines_e2e` | Greedy token-by-token parity (`StaticBatchEngine` == `PagedContinuousEngine` == Dense ref) | **Passed on CPU & CUDA** |
| `test_preemption_and_recompute_exactness` | Forced OOM block exhaustion (12 blocks vs 18 needed) with preemption & recompute | **Passed (exact token output preserved)** |

---

## Benchmarks & Ablation Results (RTX 4070 Laptop GPU, 8 GB)

All benchmarks were executed locally on an **NVIDIA GeForce RTX 4070 Laptop GPU** (`torch==2.6.0+cu124`, `fp16`) using a `Qwen2.5-0.5B` architecture (`24L, 14 Q heads, 2 KV heads, d=896`). Raw JSON outputs are stored in [`benchmarks/results/`](benchmarks/results/).

### 1. KV Memory Utilization & Sustainable Concurrency (256 MB KV Budget)

Comparing static pre-allocation (`max_model_len = 1024`) against Paged KV Cache across block sizes (`4, 8, 16, 32`) and Automatic Prefix Caching (256-token shared system prefix) on a skewed workload (`40–768` token sequences):

![KV Memory Utilization](benchmarks/results/memory_utilization.png)

| Strategy | Block Size | Max Concurrent Requests | Effective KV Utilization | Internal Fragmentation |
| --- | --- | --- | --- | --- |
| Static Pre-allocation (`max_len=1024`) | — | 21 | 14.0% | 86.0% waste |
| **Paged KV Cache** | 4 | 96 (**4.57x**) | **99.4%** | 0.6% |
| **Paged KV Cache** | 8 | 95 (**4.52x**) | **98.4%** | 1.6% |
| **Paged KV Cache** | 16 | 92 (**4.38x**) | **96.7%** | 3.3% |
| **Paged KV Cache** | 32 | 91 (**4.33x**) | **92.8%** | 7.2% |
| **Paged + Prefix Cache (shared 256)** | 16 | **198 (9.43x)** | **324.3% effective capacity** | Zero-copy shared blocks |

### 2. Throughput & Latency: Static Batching vs. Continuous Batching

Evaluated on 24 skewed burst requests (75% short `8–20` output tokens, 25% long-tail `64–104` output tokens) across concurrency limits `1, 2, 4, 8, 16`:

![Throughput and Latency Comparison](benchmarks/results/throughput_latency_comparison.png)

| Concurrency | Engine | Output Throughput (tok/s) | TTFT P50 (ms) | TTFT P99 (ms) | Mean E2E (ms) | Peak VRAM (MB) |
| --- | --- | --- | --- | --- | --- | --- |
| 2 | Static Batch | 25.70 | 7976.4 | 19247.2 | 9517.8 | 990.5 |
| 2 | **Paged Continuous** | **53.26 (2.07x)** | **4221.0 (-47%)** | **8907.5 (-54%)** | **4790.0 (-50%)** | **985.0** |
| 4 | Static Batch | 32.00 | 7283.9 | 15432.7 | 8060.0 | 1016.3 |
| 4 | **Paged Continuous** | **41.16 (1.29x)** | **3623.3 (-50%)** | **8410.8 (-46%)** | **5369.2 (-33%)** | **996.4** |
| 8 | Static Batch | 41.60 | 5438.8 | 6864.7 | 5520.0 | 1066.7 |
| 8 | **Paged Continuous** | **51.46 (1.24x)** | **1305.0 (-76%)** | **3293.3 (-52%)** | **3048.2 (-45%)** | **1026.4** |
| 16 | Static Batch | 49.46 | 139.1 | 4996.6 | 2976.3 | 1143.3 |
| 16 | **Paged Continuous** | **82.15 (1.66x)** | 155.6 | **1211.0 (-76%)** | **1663.0 (-44%)** | **1084.2** |

> **Systems Insight**: In pure PyTorch eager execution, TPOT at concurrency 4–16 reflects both Python per-layer dispatch overhead (~24 layers) and `k_cache[decode_block_tables]` gather memory movement—directly motivating our Phase 2 custom **Triton PagedAttention & Fused RMSNorm kernels** in [docs/ROADMAP.md](docs/ROADMAP.md).

### 3. Automatic Prefix Caching (APC) Ablation

Evaluated across 8 multi-turn requests sharing a `256–2048` token system/RAG prefix (`16` new query tokens + `1` generated token):

![Prefix Caching Ablation](benchmarks/results/prefix_cache_ablation.png)

| Shared Prefix Len | APC OFF TTFT/turn (ms) | APC ON TTFT/turn (ms) | APC OFF Total tok/s | APC ON Total tok/s | Cache Block Hit Rate |
| --- | --- | --- | --- | --- | --- |
| 256 | 112.7 | **65.1 (-42.2%)** | 2421.4 | **4194.1 (+73.2%)** | 99.1% |
| 512 | 66.4 | **59.8 (-9.9%)** | 7970.5 | **8849.0 (+11.0%)** | 99.6% |
| 1024 | 74.6 | **72.5 (-2.8%)** | 13957.0 | **14349.6 (+2.8%)** | 99.8% |
| 2048 | 93.7 | **66.2 (-29.4%)** | 22034.9 | **31192.7 (+41.6%)** | 99.9% |

### 4. Triton GPU Kernels (WSL2 Ubuntu-22.04 + CUDA 12.8)

Evaluated in WSL2 (`torch==2.10.0+cu128`, `triton==3.6.0`) on the RTX 4070 Laptop GPU (`fp16`), comparing our custom **Fused Add+RMSNorm** and **Online-Softmax PagedAttention** Triton kernels (`use_triton=True`) against PyTorch eager (`use_triton=False`):

![Triton Kernel & Engine Speedup](benchmarks/results/triton_kernel_speedup.png)

| Benchmark | Config | PyTorch Baseline | Triton Kernel | Improvement |
| --- | --- | --- | --- | --- |
| **Fused Add+RMSNorm** | `T=1, D=1536` | `92.27 us` | **`7.26 us`** | **12.71x faster** |
| **Fused Add+RMSNorm** | `T=128, D=1536` | `45.07 us` (`34.9 GB/s`) | **`12.85 us` (`122.4 GB/s`)** | **3.51x faster** |
| **Fused Add+RMSNorm** | `T=1024, D=1536` | `160.82 us` (`78.2 GB/s`) | **`68.08 us` (`184.8 GB/s`)** | **2.36x faster** |
| **PagedAttention Decode** | `B=8, L=256` | `0.854 ms` (`12.75 MB` temp) | **`0.049 ms` (`0.01 MB` temp)** | **17.52x faster, -99.9% temp VRAM** |
| **PagedAttention Decode** | `B=16, L=1024` | `0.759 ms` (`36.93 MB` temp) | **`0.235 ms` (`0.03 MB` temp)** | **3.22x faster, -99.9% temp VRAM** |
| **PagedAttention Decode** | `B=32, L=2048` | `4.168 ms` (`147.63 MB` temp) | **`0.735 ms` (`0.05 MB` temp)** | **5.67x faster, -99.9% temp VRAM** |
| **E2E Engine (`Qwen2.5-0.5B`)** | `conc=8` (skewed) | `53.32 tok/s` (`100.6 ms` TPOT) | **`181.30 tok/s` (`30.9 ms` TPOT)** | **3.40x throughput, -69% TPOT** |
| **E2E Engine (`Qwen2.5-0.5B`)** | `conc=16` (skewed) | `85.35 tok/s` | **`118.24 tok/s`** | **1.39x throughput** |

### 5. Split-K FlashDecoding & INT8 KV Cache Quantization

Evaluated in WSL2 (`torch==2.10.0+cu128`, `triton==3.6.0`) on low-batch long-context decode (`B=1..4, L=512..4096`) and 256 MB KV capacity/accuracy preservation:

![Split-K FlashDecoding and INT8 KV](benchmarks/results/int8_flash_decode.png)

| Batch & Context | Splits ($K$) | PyTorch Gather | Triton 1-Stage | Triton Split-K FlashDecode | Split-K + INT8 Dequant | Speedup (vs 1-Stage / PyTorch) |
| --- | --- | --- | --- | --- | --- | --- |
| `B=1, L=512` | 9 | `0.454 ms` | `0.107 ms` | **`0.042 ms`** | `0.044 ms` | **2.54x / 10.77x** |
| `B=1, L=1024` | 9 | `0.385 ms` | `0.203 ms` | **`0.051 ms`** | `0.088 ms` | **4.01x / 7.58x** |
| `B=1, L=2048` | 9 | `0.682 ms` | `0.540 ms` | **`0.096 ms`** | **`0.084 ms`** | **5.63x / 7.11x** |
| `B=1, L=4096` | 9 | `0.706 ms` | `0.705 ms` | **`0.165 ms`** | `0.186 ms` | **4.28x / 4.28x** |
| `B=2, L=2048` | 4 | `0.511 ms` | `0.337 ms` | **`0.091 ms`** | `0.119 ms` | **3.68x / 5.59x** |

| KV Storage Mode (`Qwen2.5-0.5B`) | Bytes / Token | Max Concurrency (256 MB) | Logit Cosine Sim | Mean KL Div | Greedy Match (32 steps) |
| --- | --- | --- | --- | --- | --- |
| FP16 KV Cache | `12,288` | 92 | Reference | Reference | Reference |
| **INT8 KV + FP16 Per-Token Scale** | **`6,336 (-48.4%)`** | **197 (2.14x vs FP16)** | **`0.999974`** | **`3e-06`** | **100.0%** |

---

## Quick Start

```bash
# 1. Install in editable mode (with optional HuggingFace parity support)
pip install -e ".[hf]"

# 2. Run all unit, HF parity, and CUDA/CPU end-to-end tests
PYTHONPATH=src python -m unittest discover -s tests -v

# 3. Reproduce memory, throughput, APC, and Triton kernel benchmarks + PNG charts
PYTHONPATH="src;." python benchmarks/bench_memory.py
PYTHONPATH="src;." python benchmarks/bench_throughput.py
# Inside WSL2 / Linux with Triton installed:
PYTHONPATH="src:." python benchmarks/bench_triton_kernels.py
PYTHONPATH="src:." python benchmarks/bench_int8_and_flash_decode.py
```

On Linux / bash, use `PYTHONPATH=src:.` instead of `"src;."`. To verify against a downloaded HuggingFace Llama/Qwen2 checkpoint:

```bash
PYTHONPATH="src;." python benchmarks/bench_parity_hf.py --model-dir /path/to/Qwen2.5-0.5B-Instruct
```

---

## Project Structure

```text
lite-paged-infer/
├── src/lite_paged_infer/
│   ├── model/         # Pure PyTorch RMSNorm, RoPE, SwiGLU, GQA, DecoderCausalLM, HF loader
│   ├── kernels/       # Custom Triton Fused Add+RMSNorm & Online-Softmax PagedAttention kernels
│   ├── kv_cache/      # BlockAllocator (LRU + Prefix Hashing), BlockManager, Paged/Static KV Pools
│   └── engine/        # ContinuousBatchScheduler, PagedLLMEngine, StaticBatchLLMEngine
├── tests/             # Layer parity, block manager, PagedAttention, Triton & E2E tests
├── benchmarks/        # Skewed & shared-prefix workloads, Triton microbenchmarks, JSON & PNGs
└── docs/              # Architecture overview, 6-week roadmap & Open-Source PR sprint guide
```

## Roadmap

See [docs/ROADMAP.md](docs/ROADMAP.md) and [docs/PR_SPRINT_GUIDE.md](docs/PR_SPRINT_GUIDE.md):
- **Phase 2 (Completed)**: WSL2 **Triton** custom `Fused Add+RMSNorm` and block-tiled `PagedAttention` kernels.
- **Phase 3 (Active)**: Upstream open-source PRs to `huggingface/transformers` and `vllm-project/vllm`.
