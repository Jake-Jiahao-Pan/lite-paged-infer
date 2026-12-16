# lite-paged-infer

**A high-performance LLM inference engine built from scratch in PyTorch and Triton**, featuring **PagedAttention KV Cache**, **Automatic Prefix Caching**, **Async Overlapped Continuous Batching**, **Custom Triton W8A16 / FWHT Hadamard / RoPE+KV / SwiGLU / Add+RMSNorm Kernels**, **Zero-Duplicate Shared Weight Storage**, **Shared-Workspace FULL + PIECEWISE CUDA Graphs (`[64..1536]`)**, and **Lossless Prompt-Lookup Speculative Decoding**.

On real **`Qwen/Qwen2.5-0.5B-Instruct`** weights (`NVIDIA GeForce RTX 4070 Laptop GPU, 8 GB`, 24-request skewed workload), the engine achieves:
- **Pure Lossless `FP16` (Apples-to-Apples vs. vLLM FP16)**: **`1420.20 tok/s`** (`1.044 s` wall time, `TPOT P50 = 5.29 ms`) — **10.15x** faster than HuggingFace `transformers` (`139.97 tok/s`) and **`+10.5%` faster than `vLLM 0.19.0` CUDA Graph** (`1285.17 tok/s`), with `+15.2%` lead in Eager mode (`591.71` vs `513.71 tok/s`).
- **Triton `INT8-Had` KV + CUDA Graphs**: **`1413.52 tok/s`** (`1.048 s`) via in-kernel Walsh-Hadamard quantization + pre-folded $H_D W_O^T$ — **still `+10.0%` faster than `vLLM FP16`** while cutting KV VRAM by **`43.7%`**.
- **Triton `W8A16` + CUDA Graphs (`weight_quant="int8"`)**: **`2414.43 tok/s`** (`0.614 s`, `TPOT P50 = 3.19 ms`) and **`2369.82 tok/s`** paired with `INT8-Had KV` — **1.88x** over `vLLM FP16 CUDA Graph` while cutting total Peak VRAM by **`~50%`** (`1234 MB -> 615.3–622.6 MB`) with **0% WikiText-2 PPL loss** (`21.53` vs FP16 `21.62`).
- **Lossless Prompt-Lookup Speculative (`RAG` Context-Copying)**: **`2758.2–2802.3 tok/s`** (**`3.38x–3.43x`** speedup, `1.17–1.20 ms` TPOT P50, `90.59%` acceptance, `4/4` bit-exact output parity).

[![Tests](https://img.shields.io/badge/tests-23%2F23%20passing-brightgreen)](#verification--real-checkpoint-parity)
[![Real HF Parity](https://img.shields.io/badge/Qwen2.5--0.5B%20parity-100%25%20token%20match-blue)](#verification--real-checkpoint-parity)
[![FP16 vs vLLM](https://img.shields.io/badge/FP16%20vs%20vLLM%200.19-110.5%25%20(1420%20tok%2Fs)-10b981)](#1-external-baselines-real-qwen25-05b-instruct-vs-hf--vllm)
[![W8A16 SOTA](https://img.shields.io/badge/W8A16%20Triton-2414%20tok%2Fs%20%7C%20615%20MB%20VRAM-f59e0b)](#1-external-baselines-real-qwen25-05b-instruct-vs-hf--vllm)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## System Architecture

![lite-paged-infer Architecture](docs/architecture.svg)

- **Zero-Duplicate & W8A16 Decoder Core (`src/lite_paged_infer/model/`)**:
  - `hf_loader.py` lazily reads `.safetensors` via CPU mmap and casts tensors directly to target device/dtype without temporary GPU memory spikes.
  - `pack_fused_weights()` aliases `q/k/v` and `gate/up` `nn.Parameter.data` directly to views of contiguous packed matrices (zero duplicate FP16 buffers).
  - `quantize_weights_int8()` converts all projections and LM head to per-channel `int8` (`triton_w8a16.py`), frees FP16 tensors, and **shares quantized `embed_tokens` + tied `lm_head` storage** (`-49.5%` total Peak VRAM). `prepare_hadamard_o_proj()` pre-folds $H_D$ into `o_proj` weights so `int8_had` runs with zero runtime inverse-Hadamard matmul.
- **Custom Triton Kernels (`src/lite_paged_infer/kernels/`)**:
  - **Fused W8A16 Tensor-Core GEMM (`triton_w8a16_linear`)**: In-register `int8 -> fp16/bf16` dequantization fused into `tl.dot` with optional bias and wide `BLOCK_N=64` LM-head / `32x128` prefill tiling.
  - **Fused QKV RoPE + Hadamard + Paged KV Write (`triton_fused_qkv_rope_and_kv_write`)**: Rotates Q/K and scatters K/V into physical KV blocks in 1 kernel/layer, including `_fused_qkv_rope_had_kv_write_kernel` for quadrant-`tl.dot` Hadamard + group-16 INT8 quantization on FP16/BF16 runs. Also provides `triton_patch_next_input_ids` for GPU-resident async token handoff.
  - **In-Place Add+RMSNorm (`triton_fused_add_rms_norm_inplace`)** & **Fused SwiGLU (`triton_silu_and_mul`)**.
  - **`tl.dot` Paged Prefill & GQA Decode + Power-of-2 Split-K FlashDecode (`triton_paged_attention.py`)**: Zero-copy `out=` support, 3D/4D INT8 scales, and `{1, 2, 4, 8, 16}` power-of-2 Split-K eliminating mid-run JIT stalls.
- **Async Overlapped Decoding, Shared Piecewise Graphs & Speculative Verification (`src/lite_paged_infer/engine/`)**:
  - **Async Overlapped Decode Pipeline**: Double-buffered pinned host staging (`[2, 5, bucket]`), non-blocking `output_argmax` D2H copies, and `triton_patch_next_input_ids` launch decode step $t+1$ before step $t$ finishes, hiding CPU scheduling, block-slot prep (`prepare_next_decode_slot`), and WDDM graph launch latency behind GPU replay.
  - **Shared-Workspace FULL + PIECEWISE CUDA Graphs**: Single `_PiecewiseWorkspace` shared across buckets `[64, 128, 256, 384, 512, 1024, 1408, 1536]` with pinned zero-alloc metadata staging—accelerating large initial prefills, mixed steps, `int8_had`, and multi-token speculative verification alongside Decode graphs `[2..64]`.
  - **Lossless Prompt-Lookup Speculative (`speculative_draft_tokens > 0`)**: Suffix n-gram matching + parallel Piecewise causal verification + `BlockManager.rollback_tokens()` preserving exact bit-identical outputs.

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and [docs/ROADMAP.md](docs/ROADMAP.md) for engineering details and optimization history.

---

## Verification & Real Checkpoint Parity

All **23 unit, kernel-parity, W8A16, async-pipeline, speculative-rollback, Piecewise-Graph mixed-batch, Hadamard INT8-Had, and E2E tests** pass cleanly with **0 skips** in WSL2 Ubuntu-22.04 (`torch 2.10.0+cu128`, `triton 3.6.0`, `transformers 4.57.6`) and pass all non-Triton tests on Windows + GitHub Actions CI.

| Verification Check | Scope & Target | Measured Result |
| --- | --- | --- |
| **Synthetic HF Logit Parity** | Full logits vs HF `Qwen2ForCausalLM` & `LlamaForCausalLM` | **`0.000e+00` (`cu128`) max logit diff** |
| **Real `Qwen2.5-0.5B-Instruct` Greedy Parity (`fp16`)** | EN (45 -> 44 tokens) & ZH (51 -> 35 tokens) vs HF `transformers` (`repetition_penalty=1.0`) across `Static`, `Paged PyTorch`, `Paged Triton + CUDAGraph` | **EN Step-0 diff `0.000e+00` / ZH `3.516e-02`; 100% exact token match across all 4 engines** ([`hf_real_parity.json`](benchmarks/results/hf_real_parity.json)) |
| **Async Decode vs Sync Step & Speculative Rollback** | Multi-wave skewed serving (`max_num_seqs=2`), repetitive suffixes (`draft=4`), block leak checks | **100% exact token match** (`async == sync == spec`); **`0` leaked blocks** |
| **Triton `W8A16` & Fused `INT8-Had` CUDA Graphs** | Decode (`M=6`) & prefill (`M=64`) parity, shared tied `int8` vocab pointer checks, FP16 `int8_had` Piecewise parity | **`W8A16 atol < 5e-3`**; `lm_head.weight is None`; **100% token match on FP16 `int8_had` Piecewise** |

---

## Benchmarks (RTX 4070 Laptop GPU, 8 GB)

Raw JSON outputs and plotting scripts reside in [`benchmarks/results/`](benchmarks/results/).

### 1. External Baselines: Real `Qwen2.5-0.5B-Instruct` vs. HF & vLLM

Measured in **isolated subprocesses** on real `Qwen/Qwen2.5-0.5B-Instruct` (`torch==2.10.0+cu128`, `vllm==0.19.0`) using an identical **24-request skewed real-text workload** (`2,040` prompt tokens, `1,482` generated tokens, `6` long tail requests `192–256` in / `128–192` out + `18` short requests `32–64` in / `16–32` out, `max_num_seqs=16`, warmed up before timing):

![External Baselines Comparison](benchmarks/results/external_baselines.png)

| Engine / Backend | Precision & Mode | Output Throughput (tok/s) | Total Throughput (tok/s) | E2E Wall Time (s) | TPOT P50 | TTFT P50 | Peak VRAM | vs. vLLM Graph |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `HF Transformers (batched)` | FP16, left-padded static waves | `139.97` | `332.64` | `10.59 s` | — | — | `1113.0 MB` | `0.11x` |
| `StaticBatch (ours)` | FP16, shared fused static KV | `175.31` | `416.63` | `8.45 s` | `21.58 ms` | `118.19 ms` | `1209.5 MB` | `0.14x` |
| `Paged PyTorch (ours, FP16)` | FP16, eager continuous batching | `326.78` | `776.61` | `4.54 s` | `23.36 ms` | `66.60 ms` | `1142.4 MB` | `0.25x` |
| `vLLM (Eager, 0.19.0)` | FP16, `enforce_eager=True` | `513.71` | `1220.85` | `2.88 s` | — | — | — | `0.40x` |
| **`Paged Triton Eager (ours, FP16)`** | **FP16, Fused Triton ops & attn** | **`591.71`** | **`1406.21`** | **`2.50 s`** | `13.17 ms` | `40.96 ms` | `1129.9 MB` | **+15.2% vs vLLM Eager** |
| `vLLM (CUDA Graph, 0.19.0)` | FP16, `enforce_eager=False` | `1285.17` | `3054.23` | `1.15 s` | — | — | — | `1.00x` |
| **`Paged Triton + Async CUDAGraph (ours, FP16)`** | **FP16, Async + Shared PW (`1408`) + Decode Graphs** | **`1420.20`** | **`3375.12`** | **`1.04 s`** | **`5.29 ms`** | `34.09 ms` | `1234.0 MB` | **`1.11x (+10.5%)`** |
| **`Paged Triton + INT8-Had KV + CUDAGraph`** | **FP16 Wt + Triton `int8_had` KV + Folded $W_O$** | **`1413.52`** | **`3359.26`** | **`1.05 s`** | **`5.38 ms`** | `35.15 ms` | `1255.3 MB` | **`1.10x (+10.0%, -43.7% KV)`** |
| **`Paged Triton W8A16 + CUDAGraph (ours)`** | **`int8` Wt + Tied Embed/LM + FP16 KV** | **`2414.43`** | **`5737.94`** | **`0.61 s`** | **`3.19 ms`** | `33.77 ms` | **`622.6 MB`** | **`1.88x (-49.5% VRAM)`** |
| **`Paged Triton W8A16+INT8-Had + CUDAGraph`** | **`int8` Wt + Triton `int8_had` KV + Graphs** | **`2369.82`** | **`5631.91`** | **`0.63 s`** | **`3.29 ms`** | `34.80 ms` | **`615.3 MB`** | **`1.84x (-50.1% VRAM)`** |

> **Why Async Overlapped + `W8A16` Breaks the Memory Wall**: On the 128-bit GDDR6 RTX 4070 Laptop GPU (`256 GB/s` peak DRAM bandwidth), reading `~988 MB` of FP16 weights takes `~3.97 ms/step` (`cuBLAS` already at `~97%` bandwidth ceiling). First, **Async Double-Buffered Overlap + Large Shared Piecewise Graphs (`[64..1536]`)** removes CPU scheduling and sync bubbles, pushing **100% lossless FP16** to **`1420.20 tok/s` (`1.04 s`, `+10.5%` over `vLLM 0.19`)**. Second, **Triton `W8A16` weight-only dequant + tied INT8 vocabulary** halves DRAM weight traffic (`988 -> ~494 MB`), nearly doubling throughput to **`2414.43 tok/s` (`0.61 s`)** while halving total Peak VRAM (**`615–623 MB`**) with zero WikiText-2 PPL loss.

### 2. Lossless Prompt-Lookup Speculative Decoding (`RAG` / Context-Copying)

Measured on `Qwen2.5-0.5B-Instruct` (`4` concurrent context-copying requests, `96` output tokens, `draft_len=5`, [`speculative_benchmark.json`](benchmarks/results/speculative_benchmark.json)):

| Configuration | E2E Time (s) | Output Throughput (tok/s) | TPOT P50 | Acceptance Rate | Speedup & Output Parity |
| --- | ---: | ---: | ---: | ---: | --- |
| `FP16 Async + CUDAGraph` (`draft=0`) | `0.4705 s` | `816.18` | `4.68 ms` | — | `1.00x` Baseline |
| **`FP16 + PromptLookup` (`draft=5`)** | **`0.1392 s`** | **`2758.21`** | **`1.20 ms`** | **`90.59%` (`308/340`)** | **`3.38x` (`4/4` bit-exact)** |
| **`W8A16 + PromptLookup` (`draft=5`)** | **`0.1370 s`** | **`2802.29`** | **`1.17 ms`** | **`90.59%` (`308/340`)** | **`3.43x`** |

### 3. Triton Tensor-Core Kernels & CUDA Graph Ablation

Microbenchmarks (`triton.testing.do_bench`) and `Qwen2.5-0.5B` skewed serving ablation (`16` requests, `conc=4..16`, [`triton_benchmark.json`](benchmarks/results/triton_benchmark.json)):

![Triton Kernel & Engine Speedup](benchmarks/results/triton_kernel_speedup.png)

| Kernel / Benchmark | Config | PyTorch Baseline | Custom Triton / Graph | Measured Speedup |
| --- | --- | --- | --- | --- |
| **Fused Add+RMSNorm** | `T=8, D=1536` | `31.77 us` | **`6.19 us`** | **5.13x** |
| **Fused Add+RMSNorm** | `T=1024, D=1536` | `134.63 us` (`93.5 GB/s`) | **`62.95 us` (`199.9 GB/s`)** | **2.14x** |
| **Paged Prefill (`tl.dot`)** | `B=8, Q=256, Pfx=64` | `1.144 ms` | **`0.127 ms`** | **9.01x** |
| **Paged Prefill (`tl.dot`)** | `B=16, Q=512, Pfx=128` | `2.509 ms` | **`0.800 ms`** | **3.13x** |
| **Paged Decode (`GQA tl.dot`)** | `B=16, L=1024` | `0.579 ms` (`36.9 MB` temp) | **`0.057 ms` (`0.25 MB` temp)** | **10.14x** |
| **Paged Decode (`GQA tl.dot`)** | `B=32, L=2048` | `3.408 ms` (`147.6 MB` temp) | **`0.189 ms` (`0.05 MB` temp)** | **18.08x (-99.97% temp VRAM)** |
| **E2E (`Qwen2.5-0.5B`, skewed)** | `conc=4` | `118.4 tok/s` (`26.8 ms` TPOT) | **`600.1 tok/s` (`5.0 ms` TPOT)** | **5.07x throughput** |
| **E2E (`Qwen2.5-0.5B`, skewed)** | `conc=8` | `205.0 tok/s` (`24.5 ms` TPOT) | **`1066.1 tok/s` (`4.7 ms` TPOT)** | **5.20x throughput** |
| **E2E (`Qwen2.5-0.5B`, skewed)** | `conc=16` | `246.4 tok/s` (`23.6 ms` TPOT) | **`1234.4 tok/s` (`4.9 ms` TPOT, `1385 MB`)** | **5.01x throughput** |

### 4. Split-K FlashDecoding & Real-Model `W8A16` / `INT8` / `INT8-Had` Evaluation

#### Split-K FlashDecoding (`B=1..4, L=512..4096`, GQA Grid)
![Split-K FlashDecoding and INT8 KV](benchmarks/results/int8_flash_decode.png)

| Batch & Context | Splits ($K$) | PyTorch Gather | Triton 1-Stage (`GQA tl.dot`) | Split-K FlashDecode | Split-K + INT8 Dequant | Speedup (vs 1-Stage / PyTorch) |
| --- | --- | --- | --- | --- | --- | --- |
| `B=1, L=512` | 16 | `0.132 ms` | `0.034 ms` | **`0.013 ms`** | `0.014 ms` | **2.49x / 9.80x** |
| `B=1, L=1024` | 16 | `0.129 ms` | `0.054 ms` | **`0.015 ms`** | `0.016 ms` | **3.67x / 8.70x** |
| `B=1, L=2048` | 16 | `0.155 ms` | `0.100 ms` | **`0.019 ms`** | `0.022 ms` | **5.18x / 8.02x** |
| `B=1, L=4096` | 16 | `0.231 ms` | `0.192 ms` | **`0.028 ms`** | `0.034 ms` | **6.84x / 8.23x** |
| `B=2, L=2048` | 16 | `0.213 ms` | `0.101 ms` | **`0.024 ms`** | `0.027 ms` | **4.27x / 8.99x** |
| `B=4, L=2048` | 16 | `0.362 ms` | `0.107 ms` | **`0.034 ms`** | `0.037 ms` | **3.16x / 10.70x** |

#### Real `Qwen2.5-0.5B-Instruct` WikiText-2 Perplexity Across `FP16`, `W8A16`, `INT8`, and `INT8-Had`
Measured on `wikitext-2-raw-v1` test split (`1,792` evaluated tokens across `8 x 256` sequences) and 100-step EN/ZH greedy generation ([`real_model_int8_eval.json`](benchmarks/results/real_model_int8_eval.json)):

![Real Qwen2.5 Quantization Perplexity](benchmarks/results/real_model_int8_ppl.png)

| Quantization Mode | Weights / KV Bits | 1-Seq KV Pool | WikiText-2 PPL | PPL Delta | Logit Cosine / KL | 100-Step Match / Notes |
| --- | --- | --- | --- | --- | --- | --- |
| **FP16 Baseline** | `W16 / KV16` | `3.75 MB` | `21.620` (`NLL=3.074`) | Reference | Reference | Reference |
| **`W8A16` (Per-Channel Wt)** | `W8 / KV16` | `3.75 MB` | **`21.526`** | **`-0.093 (-0.43%)`** | **`0.99926` / `0.00326`** | Zero PPL degradation; `-49.5%` Peak VRAM |
| **`INT8-Had` (`Hadamard + g16`)** | `W16 / KV8` | **`2.11 MB (-43.7%)`** | **`22.171`** | **`+0.551 (+2.55%)`** | `0.99882` / `0.01017` | 100-step EN `42/100`, ZH `67/100` (64-blk `6.86 MB`) |
| **`W8A16 + INT8-Had`** | `W8 / KV8` | **`2.11 MB (-43.7%)`** | **`22.237`** | `+0.617 (+2.85%)` | `0.99803` / `0.01355` | `615.3 MB` Peak VRAM & `2369.8 tok/s` |
| **`INT8` (`per-head sym KV`)** | `W16 / KV8` | `1.93 MB (-48.4%)` | `22.948` | `+1.329 (+6.15%)` | `0.99486` / `0.05067` | 100-step EN `19/100`, ZH `20/100` (64-blk `6.28 MB`) |

### 5. KV Memory Utilization & Continuous Batching Ablations

Comparing static pre-allocation (`max_model_len = 1024`) vs. Paged KV Cache under a `256 MB` KV budget (`40–768` skewed sequences, `Qwen2.5-0.5B` KV geometry):

![KV Memory Utilization](benchmarks/results/memory_utilization.png)

| Strategy | Block Size | Max Concurrent Requests | Physical KV Utilization / Logical Capacity | Fragmentation / Sharing |
| --- | --- | --- | --- | --- |
| Static Pre-allocation (`max_model_len=1024`) | — | 21 | 14.0% physical utilization | 86.0% waste (varies with configured `max_model_len`) |
| **Paged KV Cache** | 4 | 96 (**4.57x**) | **99.4%** physical utilization | 0.6% tail waste |
| **Paged KV Cache** | 16 | 92 (**4.38x**) | **96.7%** physical utilization | 3.3% tail waste |
| **Paged + Prefix Cache (shared 256)** | 16 | **198 (9.43x)** | **3.24x equiv. logical token capacity** (`70,778` logical / `21,824` physical) | Zero-copy prefix dedup |

Additional ablations for continuous batching (`throughput_latency_comparison.png`) and multi-turn Automatic Prefix Caching (`prefix_cache_ablation.png`) are preserved in [`benchmarks/results/`](benchmarks/results/).

---

## Known Limitations & Scope

- **Engine & Benchmark Library**: Focuses on core scheduling, KV/weight memory management, Triton kernels, and CUDA Graph execution (`SamplingParams` supports greedy, `temperature`, and `top_p`), without an OpenAI-compatible HTTP/SSE server.
- **Workload Fit for Prompt-Lookup Speculative**: `speculative_draft_tokens > 0` provides `3.3x+` lossless speedups on context-copying / RAG / structured prompts (`90%+` draft acceptance), whereas at high concurrent decode (`conc=16`) with low match rates routing batches through Piecewise verification rather than async Full Decode Graphs reduces throughput.
- **Weight & KV Quantization Scope**: `W8A16` per-channel INT8 weight quantization preserves WikiText-2 PPL (`-0.43%`) on `Qwen2.5-0.5B-Instruct`, whereas prototyping uncalibrated symmetric `W4A16` (`group_size=64`) degraded PPL (`31.92` vs `25.34` on `1792` tokens) and was excluded pending AWQ/GPTQ activation-aware calibration. On `7B/32L+` checkpoints, larger outliers similarly warrant group-wise or calibration smoothing.

---

## Quick Start

```bash
# 1. Install in editable mode
pip install -e ".[hf]"

# 2. Run all 23 unit, parity, W8A16, async pipeline, speculative & CUDA Graph tests
PYTHONPATH=src python -m unittest discover -s tests -v

# 3. Verify real checkpoint parity (HF vs Static vs Paged vs Triton+CUDAGraph)
PYTHONPATH=src:. python benchmarks/bench_parity_hf.py --model-dir /path/to/Qwen2.5-0.5B-Instruct --dtype float16

# 4. Run full 10-way external comparison (HF, vLLM 0.19, FP16 Async, INT8-Had, W8A16)
PYTHONPATH=src:. python benchmarks/bench_external_baselines.py --model-dir /path/to/Qwen2.5-0.5B-Instruct

# 5. Run kernel, real-model PPL, Split-K, and RAG speculative benchmarks
PYTHONPATH=src:. python benchmarks/bench_triton_kernels.py
PYTHONPATH=src:. python benchmarks/bench_int8_and_flash_decode.py
PYTHONPATH=src:. python benchmarks/bench_real_model_int8.py --model-dir /path/to/Qwen2.5-0.5B-Instruct
PYTHONPATH=src:. python benchmarks/bench_speculative.py --model-dir /path/to/Qwen2.5-0.5B-Instruct
```

## Project Structure

```text
lite-paged-infer/
├── src/lite_paged_infer/
│   ├── model/         # Shared-storage fused QKV/SwiGLU, W8A16 weight conversion, Hadamard folding, HF loader
│   ├── kernels/       # Triton W8A16 tl.dot, Fused SwiGLU, QKV RoPE+Had+KV-Write, Add+RMSNorm, Paged Attn
│   ├── kv_cache/      # BlockAllocator (LRU + Blake2b APC), BlockManager (async slots + rollback), KV Pools
│   └── engine/        # ContinuousBatchScheduler, Async/Piecewise/Speculative PagedLLMEngine, StaticBatch
├── tests/             # 23 parity, block manager, Triton, W8A16, INT8-Had, async & speculative tests
├── benchmarks/        # HF/vLLM 10-way baselines, real WikiText-2 PPL, Split-K, speculative RAG & PNGs
└── docs/              # Architecture SVG & overview, roadmap, and Open-Source PR sprint guide
```
