# lite-paged-infer

**A high-performance LLM inference engine built from scratch in PyTorch and Triton**, implementing **PagedAttention KV Cache**, **Automatic Prefix Caching**, **Iteration-Level Continuous Batching**, **Fused QKV/SwiGLU/RoPE+KV-Write/In-Place Add+RMSNorm Triton Kernels**, **Hadamard Group-Wise INT8 KV Quantization (`INT8-Had`)**, and **Pinned-Staging Bucketed CUDA Graph Replay**—surpassing **HuggingFace `transformers`** (`9.13x`) and matching/exceeding **vLLM (`0.19.0`)** on real **`Qwen/Qwen2.5-0.5B-Instruct`** weights on an **NVIDIA RTX 4070 Laptop GPU (8 GB)**.

[![Tests](https://img.shields.io/badge/tests-20%2F20%20passing-brightgreen)](#verification--real-checkpoint-parity)
[![Real HF Parity](https://img.shields.io/badge/Qwen2.5--0.5B%20parity-100%25%20token%20match-blue)](#verification--real-checkpoint-parity)
[![vLLM Baseline](https://img.shields.io/badge/vs%20vLLM%200.19-105.4%25%20(1289.9%20tok%2Fs)-10b981)](#1-external-baselines-real-qwen25-05b-instruct-vs-hf--vllm)
[![Triton 3.6 + CUDAGraph](https://img.shields.io/badge/Triton%203.6-Fused%20Ops%20%2B%20CUDAGraph-purple)](#2-triton-tensor-core-kernels--cuda-graph-decode-replay)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## System Architecture

`lite-paged-infer` decouples **Block-Level Memory Management**, **Iteration-Level Scheduling**, and **Fused Triton + CUDA Graph Execution**:

![lite-paged-infer Architecture](docs/architecture.svg)

- **Fused Decoder Core (`src/lite_paged_infer/model/`)**: From-scratch `RMSNorm`, pre-typed `RotaryEmbedding` cache, `SwiGLU`, and `GQA` (`safetensors` direct-to-device loader in `hf_loader.py`). At engine initialization, `pack_fused_weights()` packs `qkv_proj` and `gate_up_proj` into contiguous single-GEMM matrices while preserving HuggingFace `state_dict` compatibility.
- **Paged KV Cache & Automatic Prefix Caching (`src/lite_paged_infer/kv_cache/`)**:
  - Physical pool `[num_blocks + extra_blocks, block_size, num_kv_heads, head_dim]` (`extra_blocks=1` isolates padded CUDA Graph writes into a scratch sink block) with in-kernel KV scatter and optional **`int8`** (per-head symmetric) or **`int8_had`** (Walsh-Hadamard orthogonal rotation + `group_size=16` INT8) storage.
  - `BlockAllocator` with O(1) `OrderedDict` LRU eviction, per-block reference counts, and chained 128-bit `blake2b` prefix block hashing for zero-copy prefix sharing.
- **Custom Triton Fused Kernels (`src/lite_paged_infer/kernels/`)**:
  - **In-Place Fused Add+RMSNorm (`triton_fused_add_rms_norm_inplace`)**: Single-pass SRAM normalization updating `residual` in-place (zero residual buffer allocation).
  - **Fused QKV RoPE + Paged KV Scatter (`triton_fused_qkv_rope_and_kv_write`)**: Rotates Q & K directly from packed `qkv_proj` output and scatters K/V (with optional FP32-scale INT8 quantization) into physical blocks in 1 kernel, collapsing RoPE + scatter ops per layer.
  - **Fused SwiGLU Activation (`triton_silu_and_mul`)**: Coalesced single-pass `silu(gate) * up` directly on packed `[T, 2 * intermediate]` output.
  - **Tensor-Core Paged Prefill (`triton_paged_prefill_attention`)** & **GQA `tl.dot` + Split-K Decode (`triton_paged_decode_attention`)**: Direct block-table `tl.dot` kernels supporting per-head and group-wise INT8 dequantization plus SM-aware Split-K FlashDecoding.
- **Pinned-Staging Bucketed CUDA Graph Replay (`src/lite_paged_infer/engine/`)**: Zero-copy pinned host scalar (`[4, B]`) and block-table staging via NumPy views + non-blocking H2D DMA, contiguous `all_decode_sampled` LM-head fast path, and in-graph `argmax` across buckets `[1, 2, 4, 6, 8, 12, 16, 24, 32, ...]`.

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for invariants and scheduling details.

---

## Verification & Real Checkpoint Parity

All **20 unit, kernel-parity, fused-op, Hadamard INT8, CUDA Graph, and E2E tests** pass cleanly with **0 skips** in WSL2 Ubuntu-22.04 (`torch 2.10.0+cu128`, `triton 3.6.0`, `transformers 4.57.6`).

| Verification Check | Scope & Target | Measured Result |
| --- | --- | --- |
| **Synthetic HF Logit Parity** | Full logits vs HF `Qwen2ForCausalLM` & `LlamaForCausalLM` | **`0.000e+00` (`cu128`) max logit diff** |
| **Real `Qwen2.5-0.5B-Instruct` Greedy Parity (`fp16`)** | EN (45 -> 44 tokens) & ZH (51 -> 35 tokens) vs HF `transformers` (`repetition_penalty=1.0`) across `Static`, `Paged PyTorch`, `Paged Triton + CUDAGraph` | **EN Step-0 diff `0.000e+00` / ZH `3.516e-02`; 100% exact token-for-token match across all 4 engines** ([`hf_real_parity.json`](benchmarks/results/hf_real_parity.json)) |
| **Fused Triton Ops & In-Place Norm** | `triton_silu_and_mul`, `triton_fused_qkv_rope_and_kv_write`, `triton_fused_add_rms_norm_inplace` | **`atol < 5e-3` (`< 1e-4` V-write)** vs PyTorch reference |
| **Triton Paged Prefill & Decode (`tl.dot`)** | Mixed `prefix_len >= 0`, GQA (`14/2`, `8/8`, `12/2`), `fp16`, `int8`, `int8_had` | **`atol < 5e-3`** + exact E2E token parity |
| **CUDA Graph & Preemption E2E** | Skewed multi-request bucket crossing (`fp16` / `int8_had`) + forced eviction (`12` vs `18` blocks) | **Exact token match with PyTorch & Eager baselines** |

---

## Benchmarks (RTX 4070 Laptop GPU, 8 GB)

Raw JSON outputs and plotting scripts reside in [`benchmarks/results/`](benchmarks/results/).

### 1. External Baselines: Real `Qwen2.5-0.5B-Instruct` vs. HF & vLLM

Measured in **isolated subprocesses** on real `Qwen/Qwen2.5-0.5B-Instruct` (`fp16`, `torch==2.10.0+cu128`, `vllm==0.19.0`) using an identical **24-request skewed real-text workload** (`2,040` prompt tokens, `1,482` generated tokens, `6` long tail requests `192–256` in / `128–192` out + `18` short requests `32–64` in / `16–32` out, `max_num_seqs=16`, warmed up before timing):

![External Baselines Comparison](benchmarks/results/external_baselines.png)

| Engine / Backend | Execution Mode | Output Throughput (tok/s) | Total Throughput (tok/s) | E2E Wall Time (s) | Relative to HF |
| --- | --- | --- | --- | --- | --- |
| `HF Transformers (batched)` | Left-padded wave batching (`use_cache=True`) | `141.33` | `335.87` | `10.49 s` | `1.00x` |
| `StaticBatch (ours)` | Fused linear + static contiguous KV | `180.31` | `428.51` | `8.22 s` | `1.28x` |
| `Paged PyTorch (ours)` | Continuous batching + PyTorch attention | `327.97` | `779.43` | `4.52 s` | `2.32x` |
| `vLLM (Eager, 0.19.0)` | `enforce_eager=True` | `413.21` | `981.99` | `3.59 s` | `2.92x` |
| **`Paged Triton Eager (ours)`** | **Fused QKV/SwiGLU/RoPE+KV + Triton attn** | **`566.56`** | **`1346.44`** | **`2.62 s`** | **`4.01x` (+37.1% vs vLLM Eager)** |
| `vLLM (CUDA Graph, 0.19.0)` | `enforce_eager=False` (`torch.compile` + FULL & PIECEWISE) | `1223.36` | `2907.33` | `1.21 s` | `8.66x` |
| **`Paged Triton + CUDAGraph (ours)`** | **Fused Triton Ops + Pinned-Staging Bucketed CUDA Graphs** | **`1289.88`** | **`3065.42`** | **`1.15 s`** | **`9.13x` (105.4% of vLLM / +5.4% faster)** |

> **Systems Takeaway**: Eliminating per-layer kernel fragmentation (`qkv_proj`, `gate_up_proj`, `triton_silu_and_mul`, `triton_fused_qkv_rope_and_kv_write`, in-place RMSNorm), tuning Split-K thresholds for medium batches, and moving batch metadata preparation to zero-copy pinned NumPy staging with in-graph `argmax` cut decode TPOT P50 to **`6.64 ms`** (`TTFT P50 = 40.19 ms`)—surpassing `vLLM 0.19.0` in both Eager (**`+37.1%`**) and CUDA Graph (**`+5.4%`**) regimes on this 24-request workload.

### 2. Triton Tensor-Core Kernels & CUDA Graph Decode Replay

Microbenchmarks (`triton.testing.do_bench`) and `Qwen2.5-0.5B` skewed serving ablation (`16` requests, `conc=4..16`, `torch==2.10.0+cu128`, `triton==3.6.0`):

![Triton Kernel & Engine Speedup](benchmarks/results/triton_kernel_speedup.png)

| Kernel / Benchmark | Config | PyTorch Baseline | Custom Triton / Graph | Measured Speedup |
| --- | --- | --- | --- | --- |
| **Fused Add+RMSNorm** | `T=8, D=1536` | `29.49 us` | **`6.44 us`** | **4.58x** |
| **Fused Add+RMSNorm** | `T=1024, D=1536` | `134.44 us` (`93.6 GB/s`) | **`62.99 us` (`199.8 GB/s`)** | **2.13x** |
| **Paged Prefill (`tl.dot`)** | `B=4, Q=128, Pfx=0` | `0.195 ms` | **`0.028 ms`** | **7.10x** |
| **Paged Prefill (`tl.dot`)** | `B=16, Q=256, Pfx=128` | `3.727 ms` | **`0.295 ms`** | **12.62x** |
| **Paged Decode (`GQA tl.dot`)** | `B=16, L=1024` | `0.578 ms` (`36.9 MB` temp) | **`0.058 ms` (`0.14 MB` temp)** | **10.04x** |
| **Paged Decode (`GQA tl.dot`)** | `B=32, L=2048` | `3.409 ms` (`147.6 MB` temp) | **`0.188 ms` (`0.05 MB` temp)** | **18.12x (-99.97% temp VRAM)** |
| **E2E (`Qwen2.5-0.5B`, skewed)** | `conc=8` | `221.1 tok/s` (`22.0 ms` TPOT) | **`937.9 tok/s` (`5.6 ms` TPOT)** | **4.24x throughput** |
| **E2E (`Qwen2.5-0.5B`, skewed)** | `conc=16` | `253.5 tok/s` (`25.8 ms` TPOT) | **`1142.5 tok/s` (`5.1 ms` TPOT)** | **4.51x throughput** |

### 3. Split-K FlashDecoding & Real-Model `INT8` vs `INT8-Had` KV Evaluation

#### Split-K FlashDecoding (`B=1..4, L=512..4096`, GQA Grid)
![Split-K FlashDecoding and INT8 KV](benchmarks/results/int8_flash_decode.png)

| Batch & Context | Splits ($K$) | PyTorch Gather | Triton 1-Stage (`GQA tl.dot`) | Split-K FlashDecode | Split-K + INT8 Dequant | Speedup (vs 1-Stage / PyTorch) |
| --- | --- | --- | --- | --- | --- | --- |
| `B=1, L=512` | 16 | `0.129 ms` | `0.031 ms` | **`0.013 ms`** | `0.014 ms` | **2.39x / 9.86x** |
| `B=1, L=1024` | 16 | `0.123 ms` | `0.054 ms` | **`0.015 ms`** | `0.016 ms` | **3.60x / 8.24x** |
| `B=1, L=2048` | 16 | `0.156 ms` | `0.100 ms` | **`0.019 ms`** | `0.022 ms` | **5.14x / 8.02x** |
| `B=1, L=4096` | 16 | `0.231 ms` | `0.193 ms` | **`0.028 ms`** | `0.034 ms` | **6.85x / 8.20x** |
| `B=2, L=2048` | 16 | `0.221 ms` | `0.102 ms` | **`0.024 ms`** | `0.027 ms` | **4.31x / 9.28x** |
| `B=4, L=2048` | 16 | `0.363 ms` | `0.105 ms` | **`0.034 ms`** | `0.037 ms` | **3.10x / 10.66x** |

#### Real `Qwen2.5-0.5B-Instruct` WikiText-2 Perplexity & 100-Step Generation (`FP16` vs. `INT8` vs. `INT8-Had`)
Measured on `wikitext-2-raw-v1` test split (`1,792` evaluated tokens across `8 x 256` sequences) and 100-step EN/ZH greedy generation ([`real_model_int8_eval.json`](benchmarks/results/real_model_int8_eval.json)):

![Real Qwen2.5 INT8 vs INT8-Had Perplexity](benchmarks/results/real_model_int8_ppl.png)

| KV Mode | 64-Block Pool VRAM | WikiText-2 PPL | PPL Delta | Logit Cosine / KL | 100-Step Greedy Match (EN / ZH) |
| --- | --- | --- | --- | --- | --- |
| **FP16 KV Cache** | `12.19 MB` | `21.617` (`NLL=3.073`) | Reference | Reference | Reference |
| **INT8 (`per-head sym`)** | **`6.28 MB (-48.5%)`** | `22.957` | `+1.340 (+6.20%)` | `0.99476` / `0.0511` | `19/100` (step 17) / `19/100` (step 19) |
| **`INT8-Had` (`Hadamard + group16`)** | **`6.86 MB (-43.7%)`** | **`22.087`** | **`+0.470 (+2.17%)`** | **`0.99895` / `0.00935`** | `27/100` (step 26) / **`71/100` (step 70)** |

> Applying an orthogonal Walsh-Hadamard transform ($H H^T = I$) plus `group_size=16` scaling cuts WikiText-2 PPL degradation by **65%** (`+6.20% -> +2.17%`), cuts KL divergence **5.47x**, and preserves **71/100** Chinese greedy steps cleanly before branching.

### 4. KV Memory Utilization & Continuous Batching Ablations

Comparing static pre-allocation (at configurable bound `max_model_len = 1024`) vs. Paged KV Cache under a `256 MB` KV budget (`40–768` skewed sequences, `Qwen2.5-0.5B` KV geometry):

![KV Memory Utilization](benchmarks/results/memory_utilization.png)

| Strategy | Block Size | Max Concurrent Requests | Physical KV Utilization / Logical Capacity | Fragmentation / Sharing |
| --- | --- | --- | --- | --- |
| Static Pre-allocation (`max_model_len=1024`) | — | 21 | 14.0% physical utilization | 86.0% waste (varies with configured `max_model_len`) |
| **Paged KV Cache** | 4 | 96 (**4.57x**) | **99.4%** physical utilization | 0.6% tail waste |
| **Paged KV Cache** | 16 | 92 (**4.38x**) | **96.7%** physical utilization | 3.3% tail waste |
| **Paged + Prefix Cache (shared 256)** | 16 | **198 (9.43x)** | **3.24x equiv. logical token capacity** (`70,778` logical / `21,824` physical) | Zero-copy prefix dedup |

Additional ablations for continuous batching (`24` skewed bursts, `conc=1..16`, [`throughput_latency_comparison.png`](benchmarks/results/throughput_latency_comparison.png)) and multi-turn Automatic Prefix Caching (`256–2048` shared prefix, up to `99.9%` block hit rate and `-42.2%` TTFT, [`prefix_cache_ablation.png`](benchmarks/results/prefix_cache_ablation.png)) are preserved in [`benchmarks/results/`](benchmarks/results/).

---

## Known Limitations & Scope

- **Engine & Benchmark Library (Not an HTTP Server)**: Focuses on core scheduling, memory management, Triton kernels, and CUDA Graph execution (`SamplingParams` supports greedy, `temperature`, and `top_p`), without an OpenAI-compatible HTTP/gRPC frontend or async request server.
- **Weight Packing Memory Overhead**: `pack_fused_weights()` keeps original `q_proj`/`k_proj`/`v_proj` and `gate_proj`/`up_proj` weights alongside packed matrices to preserve exact `state_dict()` parity (`peak_vram_mb = 1656.6 MB` vs `HF` `1113.0 MB` on `Qwen2.5-0.5B`).
- **CUDA Graph Scope**: Bucketed CUDA Graphs accelerate **decode-only** batches (`num_prefill == 0`); mixed prefill+decode steps fall back cleanly to fused eager Triton execution (`566.6 tok/s`).
- **`INT8` / `INT8-Had` Generalization**: Evaluated on `Qwen2.5-0.5B-Instruct` (24 layers); `7B/32L+` models have sharper channel outliers and deeper error accumulation, requiring asymmetric / `int4+outlier` calibration before deploying to larger checkpoints.

---

## Quick Start

```bash
# 1. Install in editable mode
pip install -e ".[hf]"

# 2. Run all 20 unit, parity, fused-op, INT8-Had, and CUDA Graph tests
PYTHONPATH=src python -m unittest discover -s tests -v

# 3. Verify real checkpoint parity (HF vs Static vs Paged vs Triton+CUDAGraph)
PYTHONPATH=src:. python benchmarks/bench_parity_hf.py --model-dir /path/to/Qwen2.5-0.5B-Instruct --dtype float16

# 4. Run full external baseline comparison (requires vLLM + transformers + Triton on Linux)
PYTHONPATH=src:. python benchmarks/bench_external_baselines.py --model-dir /path/to/Qwen2.5-0.5B-Instruct

# 5. Run kernel & INT8 / INT8-Had WikiText-2 benchmarks
PYTHONPATH=src:. python benchmarks/bench_triton_kernels.py
PYTHONPATH=src:. python benchmarks/bench_int8_and_flash_decode.py
PYTHONPATH=src:. python benchmarks/bench_real_model_int8.py --model-dir /path/to/Qwen2.5-0.5B-Instruct
```

## Project Structure

```text
lite-paged-infer/
├── src/lite_paged_infer/
│   ├── model/         # Pure PyTorch & packed-GEMM RMSNorm, RoPE, SwiGLU, GQA, HF loader
│   ├── kernels/       # Triton Fused SwiGLU, QKV RoPE+KV-Write, In-Place Add+RMSNorm, tl.dot Attention
│   ├── kv_cache/      # BlockAllocator (LRU + Blake2b APC), BlockManager, FP16/INT8/INT8-Had KV Pools
│   └── engine/        # ContinuousBatchScheduler, PagedLLMEngine (Pinned CUDAGraph), StaticBatchLLMEngine
├── tests/             # Layer/HF parity, block manager, PagedAttention, Triton, INT8-Had & CUDAGraph tests
├── benchmarks/        # HF/vLLM baselines, real INT8/INT8-Had WikiText-2 eval, kernel microbenchmarks & PNGs
└── docs/              # Architecture SVG & overview, roadmap, and Open-Source PR sprint guide
```
