# lite-paged-infer

**A lightweight LLM inference engine built from scratch in PyTorch and Triton**, implementing **PagedAttention KV Cache**, **Automatic Prefix Caching**, **Iteration-Level Continuous Batching**, **Tensor-Core (`tl.dot`) Paged Prefill & GQA Split-K Decode**, **INT8 KV Quantization**, and **Bucketed CUDA Graph Decode Replay**—benchmarked against **HuggingFace `transformers`** and **vLLM (`0.19.0`)** on real **`Qwen/Qwen2.5-0.5B-Instruct`** weights on an **NVIDIA RTX 4070 Laptop GPU (8 GB)**.

[![Tests](https://img.shields.io/badge/tests-19%2F19%20passing-brightgreen)](#verification--real-checkpoint-parity)
[![Real HF Parity](https://img.shields.io/badge/Qwen2.5--0.5B%20parity-0.000%20logit%20diff-blue)](#verification--real-checkpoint-parity)
[![vLLM Baseline](https://img.shields.io/badge/vs%20vLLM%200.19-92.9%25%20throughput-10b981)](#1-external-baselines-real-qwen25-05b-instruct-vs-hf--vllm)
[![Triton 3.6 + CUDAGraph](https://img.shields.io/badge/Triton%203.6-tl.dot%20%2B%20CUDAGraph-purple)](#2-triton-tensor-core-kernels--cuda-graph-decode-replay)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## System Architecture

`lite-paged-infer` cleanly decouples **Block-Level Memory Management**, **Iteration-Level Scheduling**, and **Custom Triton + CUDA Graph Execution**:

![lite-paged-infer Architecture](docs/architecture.svg)

- **Pure PyTorch Decoder Core (`src/lite_paged_infer/model/`)**: From-scratch `RMSNorm`, arbitrary-position `RotaryEmbedding`, `SwiGLU`, and `GQA` supporting Llama/Qwen2 architectures (`safetensors` direct-to-device loader in `hf_loader.py`).
- **Paged KV Cache & Automatic Prefix Caching (`src/lite_paged_infer/kv_cache/`)**:
  - Physical pool `[num_blocks + extra_blocks, block_size, num_kv_heads, head_dim]` (`extra_blocks=1` isolates padded CUDA Graph writes into a scratch sink block) with vectorized scatter (`slot_mapping`) and optional symmetric per-token-per-head `INT8` storage.
  - `BlockAllocator` with O(1) `OrderedDict` LRU eviction, per-block reference counts, and chained 128-bit `blake2b` prefix block hashing for zero-copy prefix sharing.
- **Custom Triton Kernels (`src/lite_paged_infer/kernels/`)**:
  - **Fused Add+RMSNorm (`triton_fused_add_rms_norm`)**: Single-pass SRAM normalization eliminating an HBM round-trip.
  - **Tensor-Core Paged Prefill (`triton_paged_prefill_attention`)**: Uses `tl.dot` directly over non-contiguous `prefill_block_tables` with shifted causal masking (`prefix_len + q_idx`) and online INT8 register dequantization.
  - **GQA-Grouped `tl.dot` + Split-K Decode (`triton_paged_decode_attention`)**: Shares each physical KV block HBM load across all `num_q_heads // num_kv_heads` query heads via `tl.dot`, paired with two-stage Split-K log-sum-exp (`lse`) FlashDecoding for low-batch long contexts.
- **Bucketed CUDA Graph Decode Replay (`src/lite_paged_infer/engine/`)**: Pre-captures decode-only forward graphs over buckets `[1, 2, 4, 8, 12, 16, 24, 32, ...]` with static input/metadata buffers and `max_pos_hint` (zero `.item()` CPU sync), falling back to eager Triton kernels on mixed prefill+decode steps.

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for invariants and scheduling details.

---

## Verification & Real Checkpoint Parity

All **19 unit, kernel-parity, quantization, CUDA Graph, and E2E tests** pass cleanly with **0 skips** in WSL2 Ubuntu-22.04 (`torch 2.10.0+cu128`, `triton 3.6.0`, `transformers 4.57.6`) and 12/12 non-Triton tests pass on Windows (`torch 2.6.0+cu124`, 7 Triton tests cleanly skipped).

| Verification Check | Scope & Target | Measured Result |
| --- | --- | --- |
| **Synthetic HF Logit Parity** | Full logits vs HF `Qwen2ForCausalLM` & `LlamaForCausalLM` (`fp32`) | **`0.000e+00` (`cu128`) / `< 5e-7` (`cu124`) max logit diff** |
| **Real `Qwen2.5-0.5B-Instruct` Greedy Parity (`fp16`)** | EN (45 -> 44 tokens) & ZH (51 -> 35 tokens) vs HF `transformers` (`repetition_penalty=1.0`) across `Static`, `Paged PyTorch`, `Paged Triton + CUDAGraph` | **`Step-0 Max Logit Diff = 0.000e+00`; 100% exact token-for-token match across all 4 engines** ([`hf_real_parity.json`](benchmarks/results/hf_real_parity.json)) |
| **Triton Paged Prefill & Decode (`tl.dot`)** | Mixed `prefix_len >= 0`, heterogeneous `q_lens`, GQA (`14/2`, `8/8`, `12/2`), `fp16` & `int8` | **`atol < 5e-3` vs PyTorch reference** |
| **CUDA Graph Decode vs Eager** | Skewed multi-request serving crossing bucket boundaries (`fp16`) | **Exact token match + captured bucket verification** |
| **Preemption & Recompute** | Forced block exhaustion (`12` blocks vs `18` needed) | **Exact token output preserved after preemption/recomputation** |

---

## Benchmarks (RTX 4070 Laptop GPU, 8 GB)

Raw JSON outputs and plotting scripts reside in [`benchmarks/results/`](benchmarks/results/).

### 1. External Baselines: Real `Qwen2.5-0.5B-Instruct` vs. HF & vLLM

Measured in **isolated subprocesses** on real `Qwen/Qwen2.5-0.5B-Instruct` (`fp16`, `torch==2.10.0+cu128`, `vllm==0.19.0`) using an identical **24-request skewed real-text workload** (`2,040` prompt tokens, `1,482` generated tokens, `6` long tail requests `192–256` in / `128–192` out + `18` short requests `32–64` in / `16–32` out, `max_num_seqs=16`, warmed up before timing):

![External Baselines Comparison](benchmarks/results/external_baselines.png)

| Engine / Backend | Execution Mode | Output Throughput (tok/s) | Total Throughput (tok/s) | E2E Wall Time (s) | Relative to HF |
| --- | --- | --- | --- | --- | --- |
| `HF Transformers (batched)` | Left-padded wave batching (`use_cache=True`) | `86.18` | `204.80` | `17.20 s` | `1.00x` |
| `StaticBatch (ours)` | Static contiguous KV + lockstep wave | `92.80` | `220.55` | `15.97 s` | `1.08x` |
| `Paged PyTorch (ours)` | Continuous batching + PyTorch attention | `165.37` | `393.00` | `8.96 s` | `1.92x` |
| `Paged Triton Eager (ours)` | Custom Triton kernels, Python per-layer dispatch | `152.64` | `362.76` | `9.71 s` | `1.77x` |
| **`Paged Triton + CUDAGraph (ours)`** | **Triton `tl.dot` kernels + Bucketed CUDA Graphs** | **`772.85`** | **`1836.69`** | **`1.92 s`** | **`8.97x` (92.9% of vLLM)** |
| `vLLM (Eager, 0.19.0)` | `enforce_eager=True` | `237.86` | `565.27` | `6.23 s` | `2.76x` |
| `vLLM (CUDA Graph, 0.19.0)` | `enforce_eager=False` (production reference) | `831.89` | `1977.00` | `1.78 s` | `9.65x` |

> **Systems Takeaway**: Eliminating KV gather copies with eager Triton kernels alone (`152.6 tok/s`, `tpot_p50 = 42.68 ms`) remains bounded by ~24-layer Python launch overhead on a `0.5B` model. Adding **Bucketed CUDA Graph Decode Replay** cuts decode TPOT P50 to **`14.09 ms`** and lifts throughput **5.06x** to **`772.85 tok/s`**—achieving **92.9% of vLLM (`0.19.0`)** on the identical workload and **3.25x** over `vLLM (Eager)`.

### 2. Triton Tensor-Core Kernels & CUDA Graph Decode Replay

Microbenchmarks (`triton.testing.do_bench`) and `Qwen2.5-0.5B` skewed serving ablation (`16` requests, `conc=4..16`, `torch==2.10.0+cu128`, `triton==3.6.0`):

![Triton Kernel & Engine Speedup](benchmarks/results/triton_kernel_speedup.png)

| Kernel / Benchmark | Config | PyTorch Baseline | Custom Triton / Graph | Measured Speedup |
| --- | --- | --- | --- | --- |
| **Fused Add+RMSNorm** | `T=8, D=1536` | `30.45 us` | **`7.15 us`** | **4.26x** |
| **Fused Add+RMSNorm** | `T=512, D=1536` | `84.73 us` (`74.3 GB/s`) | **`31.49 us` (`199.8 GB/s`)** | **2.69x** |
| **Paged Prefill (`tl.dot`)** | `B=4, Q=128, Pfx=0` | `0.184 ms` | **`0.028 ms`** | **6.68x** |
| **Paged Prefill (`tl.dot`)** | `B=16, Q=256, Pfx=128` | `2.043 ms` | **`0.294 ms`** | **6.95x** |
| **Paged Decode (`GQA tl.dot`)** | `B=16, L=1024` | `0.584 ms` (`36.9 MB` temp) | **`0.056 ms` (`0.25 MB` temp)** | **10.35x** |
| **Paged Decode (`GQA tl.dot`)** | `B=32, L=2048` | `3.409 ms` (`147.6 MB` temp) | **`0.188 ms` (`0.05 MB` temp)** | **18.13x (-99.97% temp VRAM)** |
| **E2E (`Qwen2.5-0.5B`, skewed)** | `conc=4` | `133.4 tok/s` (`22.2 ms` TPOT) | **`467.5 tok/s` (`6.2 ms` TPOT)** | **3.50x throughput** |
| **E2E (`Qwen2.5-0.5B`, skewed)** | `conc=8` | `244.0 tok/s` (`20.4 ms` TPOT) | **`658.1 tok/s` (`7.2 ms` TPOT)** | **2.70x throughput** |

### 3. Split-K FlashDecoding & Real-Model INT8 KV Cache Evaluation

#### Split-K FlashDecoding (`B=1..4, L=512..4096`)
![Split-K FlashDecoding and INT8 KV](benchmarks/results/int8_flash_decode.png)

| Batch & Context | Splits ($K$) | PyTorch Gather | Triton 1-Stage (`GQA tl.dot`) | Split-K FlashDecode | Split-K + INT8 Dequant | Speedup (vs 1-Stage / PyTorch) |
| --- | --- | --- | --- | --- | --- | --- |
| `B=1, L=512` | 9 | `0.112 ms` | `0.030 ms` | **`0.014 ms`** | `0.016 ms` | **2.16x / 7.93x** |
| `B=1, L=1024` | 9 | `0.115 ms` | `0.054 ms` | **`0.018 ms`** | `0.021 ms` | **3.05x / 6.45x** |
| `B=1, L=2048` | 9 | `0.165 ms` | `0.099 ms` | **`0.024 ms`** | `0.030 ms` | **4.21x / 7.00x** |
| `B=1, L=4096` | 9 | `0.230 ms` | `0.191 ms` | **`0.036 ms`** | `0.049 ms` | **5.38x / 6.47x** |
| `B=2, L=2048` | 4 | `0.213 ms` | `0.101 ms` | **`0.037 ms`** | `0.053 ms` | **2.71x / 5.71x** |

#### Real `Qwen2.5-0.5B-Instruct` WikiText-2 Perplexity & 100-Step Generation (`FP16` vs. `INT8`)
Measured on `wikitext-2-raw-v1` test split (`1,792` evaluated tokens across `8 x 256` sequences) and 100-step EN/ZH greedy generation ([`real_model_int8_eval.json`](benchmarks/results/real_model_int8_eval.json)):

![Real Qwen2.5 INT8 Perplexity](benchmarks/results/real_model_int8_ppl.png)

| KV Mode | Bytes / Token | 64-Block Pool VRAM | WikiText-2 PPL | Logit Cosine / KL | 100-Step Greedy Agreement (EN / ZH) |
| --- | --- | --- | --- | --- | --- |
| **FP16 KV Cache** | `12,288 B` | `12.19 MB` | `21.617` (`NLL=3.073`) | Reference | Reference |
| **INT8 KV (per-token-per-head)** | **`6,336 B (-48.4%)`** | **`6.28 MB`** | **`22.957 (+1.34 / +6.20%)`** | `0.9948` / `0.0511` | `53/100` (first diff @ step 29) / `25/100` (step 25) |

### 4. KV Memory Utilization & Continuous Batching Ablations

Comparing static pre-allocation (at configurable bound `max_model_len = 1024`) vs. Paged KV Cache under a `256 MB` KV budget (`40–768` skewed sequences, `Qwen2.5-0.5B` KV geometry):

![KV Memory Utilization](benchmarks/results/memory_utilization.png)

| Strategy | Block Size | Max Concurrent Requests | Physical KV Utilization / Logical Capacity | Fragmentation / Sharing |
| --- | --- | --- | --- | --- |
| Static Pre-allocation (`max_model_len=1024`) | — | 21 | 14.0% physical utilization | 86.0% waste (varies with configured `max_model_len`) |
| **Paged KV Cache** | 4 | 96 (**4.57x**) | **99.4%** physical utilization | 0.6% tail waste |
| **Paged KV Cache** | 16 | 92 (**4.38x**) | **96.7%** physical utilization | 3.3% tail waste |
| **Paged + Prefix Cache (shared 256)** | 16 | **198 (9.43x)** | **3.24x equiv. logical token capacity** (`70,778` logical / `21,824` physical) | Zero-copy prefix dedup |

Additional PyTorch-only ablations for continuous batching (`24` skewed bursts, `conc=1..16`, [`throughput_latency_comparison.png`](benchmarks/results/throughput_latency_comparison.png)) and multi-turn Automatic Prefix Caching (`256–2048` shared prefix, up to `99.9%` block hit rate and `-42.2%` TTFT, [`prefix_cache_ablation.png`](benchmarks/results/prefix_cache_ablation.png)) are preserved in [`benchmarks/results/`](benchmarks/results/).

---

## Known Limitations & Scope

- **Engine & Benchmark Library (Not an HTTP Server)**: Focuses on core scheduling, memory management, Triton kernels, and CUDA Graph execution (`SamplingParams` supports greedy, `temperature`, `top_k`, and `top_p`), without an OpenAI-compatible HTTP/gRPC frontend or async request server.
- **CUDA Graph Scope**: Bucketed CUDA Graphs accelerate **decode-only** batches (`num_prefill == 0`); mixed prefill+decode steps and sequences exceeding the preallocated graph block bound fall back automatically to eager Triton kernels.
- **INT8 KV Quantization Sensitivity**: Symmetric `per-token-per-head` INT8 quantization was evaluated on `Qwen2.5-0.5B-Instruct` (24 layers), where it cuts KV footprint by `48.4%` at the cost of `+1.34` WikiText-2 PPL (`+6.20%`) and greedy branching around steps 25–29. Larger `7B/32L+` models exhibit stronger channel outliers and deeper error accumulation, so group-wise / asymmetric quantization or outlier smoothing would be needed before generalizing to larger checkpoints.
- **Static Baseline Bound & Exact-Block APC**: Static pre-allocation waste (`86.0%`) reflects setting `max_model_len=1024` against a `40–768` token distribution, and Automatic Prefix Caching deduplicates only exact `block_size`-aligned prefix chunks.

---

## Quick Start

```bash
# 1. Install in editable mode
pip install -e ".[hf]"

# 2. Run all 19 unit, parity, Triton, INT8, and CUDA Graph tests
PYTHONPATH=src python -m unittest discover -s tests -v

# 3. Verify real checkpoint parity (HF vs Static vs Paged vs Triton+CUDAGraph)
PYTHONPATH=src:. python benchmarks/bench_parity_hf.py --model-dir /path/to/Qwen2.5-0.5B-Instruct --dtype float16

# 4. Run full external baseline comparison (requires vLLM + transformers + Triton on Linux)
PYTHONPATH=src:. python benchmarks/bench_external_baselines.py --model-dir /path/to/Qwen2.5-0.5B-Instruct

# 5. Run kernel & INT8 WikiText-2 benchmarks (add --plot-only on hosts with matplotlib)
PYTHONPATH=src:. python benchmarks/bench_triton_kernels.py
PYTHONPATH=src:. python benchmarks/bench_int8_and_flash_decode.py
PYTHONPATH=src:. python benchmarks/bench_real_model_int8.py --model-dir /path/to/Qwen2.5-0.5B-Instruct
```

## Project Structure

```text
lite-paged-infer/
├── src/lite_paged_infer/
│   ├── model/         # Pure PyTorch RMSNorm, RoPE, SwiGLU, GQA, DecoderCausalLM, HF loader
│   ├── kernels/       # Custom Triton Fused Add+RMSNorm, tl.dot Paged Prefill & GQA Split-K Decode
│   ├── kv_cache/      # BlockAllocator (LRU + Blake2b APC), BlockManager, Paged/Static KV Pools
│   └── engine/        # ContinuousBatchScheduler, PagedLLMEngine (CUDAGraph), StaticBatchLLMEngine
├── tests/             # Layer/HF parity, block manager, PagedAttention, Triton & CUDAGraph tests
├── benchmarks/        # HF/vLLM baselines, real INT8 WikiText-2 eval, kernel microbenchmarks & PNGs
└── docs/              # Architecture SVG & overview, roadmap, and Open-Source PR sprint guide
```
