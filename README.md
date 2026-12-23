# lite-paged-infer

**A high-performance LLM inference engine & OpenAI-compatible serving server built from scratch in PyTorch and Triton**, featuring **PagedAttention KV Cache**, **Automatic Prefix Caching**, **EOS-Safe Async Overlapped Continuous Batching**, **Zero-Dependency Async HTTP/SSE Serving (`/v1/completions`, `/v1/chat/completions`, `/health`)**, **Greedy-Native Fused LM-Head + Block-Argmax CUDA Graphs**, **Custom Triton `FP16`/`W8A16`/`W4-AWQ` Split-K + Fused `Add+RMSNorm` Epilogue, L2-Streaming `evict_first`, FWHT Hadamard, RoPE+KV, and SwiGLU Kernels**, **Zero-Duplicate Shared Weight Storage**, **Shared-Workspace FULL + PIECEWISE CUDA Graphs (`[32..1536]`)**, and **Lossless Prompt-Lookup Speculative Decoding**.

On real **`Qwen/Qwen2.5-0.5B-Instruct`** weights (`NVIDIA GeForce RTX 4070 Laptop GPU, 8 GB`, 24-request skewed workload, single-run isolated subprocesses):
- **Pure Lossless `FP16` (Apples-to-Apples vs. vLLM 0.19.0 FP16)**: **`1570.05 tok/s`** (`0.944 s`, `TPOT P50 = 4.77 ms` in contiguous suite; **`1619.79 tok/s` / `0.915 s` / `TPOT P50 = 4.60 ms`** isolated, `Peak VRAM = 1207.4 MB`) via L2-streaming `evict_first` wide-N decode + fused `Split-K + Add+RMSNorm` — **`+20.7%` to `+24.6%` faster than `vLLM 0.19.0` CUDA Graph** (`1300.37 tok/s`) and **`15.5x`** faster than HuggingFace `transformers`.
- **Triton `INT8-Had` KV + CUDA Graphs (`FP16` Wt)**: **`1547.14 tok/s`** (`0.958 s`, `TPOT P50 = 4.86 ms`) via in-kernel Walsh-Hadamard quantization + pre-folded $H_D W_O^T$ — **`+19.0%` faster than `vLLM FP16`** while cutting KV VRAM by **`43.7%`**.
- **Triton `W8A16` + Split-K Fused `Add+RMSNorm` + CUDA Graphs (`weight_quant="int8"`)**: **`2734.43 tok/s`** (`0.542 s`, `TPOT P50 = 2.90 ms`, **`604.5 MB` Peak VRAM**) and **`2639.53 tok/s`** paired with `INT8-Had KV` (**`597.2 MB` Peak VRAM**) — **`2.10x`** over `vLLM 0.19.0 FP16 CUDA Graph` while cutting total Peak VRAM by **`~50%`** with **0% WikiText-2 PPL loss** (`21.53` vs FP16 `21.62`, `-0.43%`).
- **Triton True-Folded AWQ `W4A16` + Split-K=4 Fused `Add+RMSNorm` + CUDA Graphs (`weight_quant="int4_awq"`)**: **`2931.59 tok/s`** contiguous / **`3017.36–3034.87 tok/s`** (`0.488–0.491 s`, `TPOT P50 = 2.60 ms`, `TTFT P50 = 42.97 ms`) isolated — **`2.25x–2.32x`** over `vLLM 0.19.0` while slashing total Peak VRAM by **`-62.3%`** down to **`455.05 MB`** (strictly zero-leakage calibration; WikiText-2 PPL `23.07` vs `21.62`).
- **Lossless Prompt-Lookup Speculative (`RAG` Context-Copying, Piecewise-32 Bucket)**: **`3214.45 tok/s`** (`FP16`, `1.01 ms` TPOT, `3.61x`, `4/4` bit-exact), **`4189.99 tok/s`** (`W8A16`, **`0.73 ms` TPOT P50**, **`4.70x`**), and **`3706.93 tok/s`** (`W4-AWQ`, **`0.79 ms` TPOT P50**, **`4.16x`**) at `90.59%` draft acceptance.

[![Tests](https://img.shields.io/badge/tests-29%2F29%20passing-brightgreen)](#verification--real-checkpoint-parity)
[![Real HF Parity](https://img.shields.io/badge/Qwen2.5--0.5B%20parity-100%25%20token%20match-blue)](#verification--real-checkpoint-parity)
[![FP16 vs vLLM](https://img.shields.io/badge/FP16%20Triton-1570--1620%20tok%2Fs%20(%2B21%25%20vs%20vLLM)-10b981)](#1-external-baselines-real-qwen25-05b-instruct-vs-hf--vllm)
[![W8A16 SOTA](https://img.shields.io/badge/W8A16%20Triton-2734%20tok%2Fs%20%7C%204190%20RAG%20Spec-f59e0b)](#1-external-baselines-real-qwen25-05b-instruct-vs-hf--vllm)
[![W4-AWQ SOTA](https://img.shields.io/badge/W4--AWQ%20Triton-3035%20tok%2Fs%20%7C%20455%20MB%20VRAM-9333ea)](#1-external-baselines-real-qwen25-05b-instruct-vs-hf--vllm)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## System Architecture

![lite-paged-infer Architecture](docs/architecture.svg)

- **Zero-Duplicate, `W8A16` & True-Folded AWQ `W4A16` Decoder Core (`src/lite_paged_infer/model/`)**:
  - `hf_loader.py` lazily reads `.safetensors` via CPU mmap and casts tensors directly to target device/dtype without temporary GPU memory spikes.
  - `pack_fused_weights()` aliases `q/k/v` and `gate/up` `nn.Parameter.data` directly to views of contiguous packed matrices (zero duplicate FP16 buffers).
  - `quantize_weights_int8()` converts all projections and tied `embed_tokens`/`lm_head` to per-channel `int8` (`triton_w8a16.py`), freeing FP16 tensors (`-50%` Peak VRAM). `prepare_hadamard_o_proj()` pre-folds $H_D$ into `o_proj` weights so `int8_had` eliminates runtime inverse-Hadamard matmul.
  - `awq.py` + `quantize_weights_int4_awq()` performs activation-salience $\alpha$-grid search (`calibrate_awq_mlp_scales` over general non-WikiText calibration prompts) and **folds scales directly into `post_attention_layernorm.weight`, `gate/up_proj`, and `down_proj`** with **zero runtime scaling overhead**, packing MLP + tied `embed/lm_head` into coalesced `uint8` 4-bit nibbles with transposed `[G, N]` scales/mins (`-62.3%` Peak VRAM -> **`455 MB`**).
- **Custom Triton Kernels (`src/lite_paged_infer/kernels/`)**:
  - **Coalesced `W4A16` BK=128 + Deterministic Split-K=4 + Tied Embedding (`triton_w4a16.py`)**: Split-half coalesced `uint8` nibble unpacking with 1D cache-line transposed `[G, N]` scales/mins, `eviction_policy="evict_first"`, deterministic `Split-K=4` on small-$N$ large-$K$ decode (`down_proj`, saturating all 36 SMs for **`1.045 ms`** across 24 layers), fused `triton_w4a16_lm_head_argmax` (**`0.340 ms`** vs `1.064 ms` cuBLAS FP16), and single-kernel CUDA-Graph-safe `triton_w4a16_embedding`.
  - **Fused `FP16` / `W8A16` / `W4A16` Split-K + In-Place `Add+RMSNorm` Epilogue & L2-Streaming `FP16` (`triton_w8a16.py`, `triton_w4a16.py`)**: Fuses Stage-2 Split-K reduction directly into in-place residual addition and RMSNorm (`o_proj` `SK=2` + `down_proj` `SK=4`), eliminating up to **48 kernel launches and 48 `[B, H]` HBM round-trips per decode step**, alongside L2-streaming `evict_first` `FP16` decode GEMM (`1.39x` over cuBLAS on `B=6` `Gate+Up`) and 2-stage `triton_lm_head_argmax` (`-26 MB` VRAM).
  - **Fused QKV RoPE + Hadamard + Paged KV Write (`triton_fused_qkv_rope_and_kv_write`)**: Rotates Q/K and scatters K/V into physical KV blocks in 1 kernel/layer, including `_fused_qkv_rope_had_kv_write_kernel` for quadrant-`tl.dot` Hadamard + group-16 INT8 quantization on FP16/BF16 runs, plus `triton_patch_next_input_ids` for GPU-resident async token handoff.
  - **In-Place Add+RMSNorm (`triton_fused_add_rms_norm_inplace`)**, **Fused SwiGLU (`triton_silu_and_mul`)**, and **`tl.dot` Paged Prefill & GQA Decode + Power-of-2 Split-K FlashDecode (`triton_paged_attention.py`)**.
- **EOS-Safe Async Overlapped Decoding, Shared Piecewise Graphs (`[32..1536]`) & OpenAI HTTP/SSE Server (`src/lite_paged_infer/engine/`, `src/lite_paged_infer/server/`)**:
  - **EOS-Safe Async Overlapped Decode Pipeline & Context-Managed Graph Pools**: Double-buffered pinned host staging (`[2, 5, bucket]`), non-blocking `output_argmax` D2H copies, `triton_patch_next_input_ids`, deferred block release (`defer_free_ids`) on early EOS (`ignore_eos=False`), and explicit `engine.close()` / `with PagedLLMEngine(...)` CUDA graph pool reclamation.
  - **Greedy-Native Full Decode + Shared-Workspace Piecewise CUDA Graphs**: Full Decode graphs (`[2..64]`) capture `forward_paged_argmax` with zero `[B, V]` logits allocation (`_sampling_decode_graphs` captured lazily only when `temperature > 0`), paired with ONE shared `_PiecewiseWorkspace` across buckets **`[32..1536]`** (cutting speculative verification padding in half).
  - **Zero-Dependency OpenAI-Compatible Async HTTP/SSE Server (`lite-paged-serve`)**: Pure-stdlib `asyncio` HTTP/1.1 + SSE server driving online iteration-level continuous batching (`GET /health`, `GET /v1/models`, `POST /v1/completions`, `POST /v1/chat/completions`), supporting real-time SSE token streaming (`stream=true`), multi-character stop-string prefix holdback buffering, and client-disconnect KV block reclamation.
  - **Lossless Prompt-Lookup Speculative (`speculative_draft_tokens > 0`)**: Suffix n-gram matching + parallel Piecewise-32 causal verification + `BlockManager.rollback_tokens()` preserving bit-identical outputs.

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and [docs/ROADMAP.md](docs/ROADMAP.md) for engineering details and optimization history.

---

## Verification & Real Checkpoint Parity

All **29 unit, kernel-parity, `FP16`/`W8A16`/`W4-AWQ` Split-K+`Add+RMSNorm`, L2-streaming `evict_first`, EOS-safe async-pipeline, speculative-rollback, Piecewise-Graph mixed-batch, Hadamard `INT8-Had`, OpenAI HTTP/SSE server (concurrent streaming + stop-prefix holdback), and E2E tests** pass cleanly with **0 skips** in WSL2 Ubuntu-22.04 (`torch 2.10.0+cu128`, `triton 3.6.0`, `transformers 4.57.6`) and pass all 15 non-CUDA tests cleanly on CPU-only GitHub Actions CI.

| Verification Check | Scope & Target | Measured Result |
| --- | --- | --- |
| **Synthetic HF Logit Parity** | Full logits vs HF `Qwen2ForCausalLM` & `LlamaForCausalLM` | **`0.000e+00` (`cu128`) max logit diff** |
| **Real `Qwen2.5-0.5B-Instruct` Greedy Parity (`fp16`)** | EN (45 -> 44 tokens) & ZH (51 -> 35 tokens) vs HF `transformers` (`repetition_penalty=1.0`) across `Static`, `Paged PyTorch`, `Paged Triton + CUDAGraph` | **EN Step-0 diff `0.000e+00` / ZH `3.516e-02`; 100% exact token match across all 4 engines** ([`hf_real_parity.json`](benchmarks/results/hf_real_parity.json)) |
| **EOS-Safe Async Decode & Speculative Rollback** | Multi-wave skewed serving (`max_num_seqs=2`), both `ignore_eos=True` and early mid-decode EOS (`ignore_eos=False`), repetitive suffixes (`draft=4`) | **100% exact token match** (`async == sync == spec`); **`0` leaked blocks** |
| **Fused Split-K+`Add+RMSNorm`, `evict_first`, `W8A16` & `W4-AWQ`** | `FP16`/`W8`/`W4` Split-K+`Add+RMSNorm` (`K=896, 2048`), `FP16` `evict_first`, LM-Head Block-Argmax, W4 tied embedding, E2E AWQ CUDA Graph + `engine.close()` | **Exact argmax match; all fused kernels `atol < 5e-3` (`emb < 1e-3`); 100% E2E AWQ match; `output_logits is None`** |
| **OpenAI HTTP/SSE Continuous-Batching Server** | Real localhost TCP tests (`/health`, `/v1/models`, 4-way concurrent `/v1/completions`, SSE streaming parity, `/v1/chat/completions` + multi-char `stop` holdback) + live `Qwen2.5-0.5B` W8A16 SSE | **Exact streamed == non-streamed text parity; zero stop-prefix leakage; `0` leaked KV blocks; APC cache hits verified** |

---

## Benchmarks (RTX 4070 Laptop GPU, 8 GB, AC Power)

Raw JSON outputs and plotting scripts reside in [`benchmarks/results/`](benchmarks/results/).

### 1. External Baselines: Real `Qwen2.5-0.5B-Instruct` vs. HF & vLLM

Measured in **isolated subprocesses** in a single contiguous `--backend all` run on real `Qwen/Qwen2.5-0.5B-Instruct` (`torch==2.10.0+cu128`, `vllm==0.19.0`) using an identical **24-request skewed real-text workload** (`2,040` prompt tokens, `1,482` generated tokens, `6` long tail requests `192–256` in / `128–192` out + `18` short requests `32–64` in / `16–32` out, `max_num_seqs=16`, warmed up before timing):

![External Baselines Comparison](benchmarks/results/external_baselines.png)

| Engine / Backend | Precision & Mode | Output Throughput (tok/s) | Total Throughput (tok/s) | E2E Wall Time (s) | TPOT P50 | TTFT P50 | Peak VRAM | vs. vLLM Graph |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `HF Transformers (batched)` | FP16, left-padded static waves | `101.15` | `240.39` | `14.65 s` | — | — | `1113.0 MB` | `0.08x` |
| `StaticBatch (ours)` | FP16, shared fused static KV | `128.68` | `305.82` | `11.52 s` | `32.19 ms` | `116.56 ms` | `1209.5 MB` | `0.10x` |
| `Paged PyTorch (ours, FP16)` | FP16, eager continuous batching | `245.80` | `584.14` | `6.03 s` | `28.07 ms` | `213.27 ms` | `1142.4 MB` | `0.19x` |
| `Paged Triton Eager (ours, FP16)` | FP16, Fused Triton ops & attn | `373.95` | `888.70` | `3.96 s` | `15.54 ms` | `39.67 ms` | `1127.6 MB` | `0.95x` vs vLLM Eager |
| `vLLM (Eager, 0.19.0)` | FP16, `enforce_eager=True` | `393.34` | `934.77` | `3.77 s` | — | — | — | `0.30x` |
| `vLLM (CUDA Graph, 0.19.0)` | FP16, `enforce_eager=False` | `1300.37` | `3090.36` | `1.14 s` | — | — | — | `1.00x` |
| **`Paged Triton + Async CUDAGraph (ours, FP16)`** | **FP16, Async + `evict_first` + Split-K+AddNorm** | **`1570.05`** *(1619.8 isolated)* | **`3731.24`** | **`0.94 s`** *(0.915 s)* | **`4.77 ms`** *(4.60 ms)* | `31.77 ms` | **`1207.4 MB`** | **`1.21x (+20.7% / +24.6% iso)`** |
| **`Paged Triton + INT8-Had KV + CUDAGraph`** | **FP16 Wt + Triton `int8_had` KV + Folded $W_O$** | **`1547.14`** | **`3676.81`** | **`0.96 s`** | **`4.86 ms`** | `32.65 ms` | `1237.0 MB` | **`1.19x (+19.0%, -43.7% KV)`** |
| **`Paged Triton W8A16 + CUDAGraph (ours)`** | **`int8` Wt + Split-K+AddNorm + Fused Argmax** | **`2734.43`** | **`6498.41`** | **`0.54 s`** | **`2.90 ms`** | **`30.59 ms`** | **`604.5 MB`** | **`2.10x (-49.9% VRAM)`** |
| **`Paged Triton W8A16+INT8-Had + CUDAGraph`** | **`int8` Wt + Triton `int8_had` KV + Graphs** | **`2639.53`** | **`6272.89`** | **`0.56 s`** | **`2.89 ms`** | `31.65 ms` | **`597.2 MB`** | **`2.03x (-50.5% VRAM)`** |
| **`Paged Triton W4-AWQ + CUDAGraph (ours)`** | **AWQ `int4` g32 MLP+LM + Split-K+AddNorm** | **`2931.59`** *(3017.4–3034.9 iso)* | **`6966.97`** *(7212.4 iso)* | **`0.51 s`** *(0.488 s)* | **`2.81 ms`** *(2.60 ms)* | `42.97 ms` *(iso)* | **`455.1 MB`** | **`2.25x–2.33x (-62.3% VRAM)`** |

> **Why L2-Streaming `evict_first` + Fused Split-K `Add+RMSNorm` + `W8A16` / `W4-AWQ` Shatters the Memory Wall**: On the 128-bit GDDR6 RTX 4070 Laptop GPU (`~225 GB/s` sustained DRAM bandwidth), small-batch skewed decode (`75%` of steps at `B <= 6`) is strictly memory-bandwidth and CTA-occupancy bound.
> 1. **Pure Lossless `FP16`**: Custom L2-streaming `triton_fp16_linear_evict` (`1.39x` over cuBLAS on `B=6` `Gate+Up`) + fused `Split-K + Add+RMSNorm` on `down_proj` (`SK=4`, `1.32x`) and `o_proj` (`SK=2`, `1.13x`) + Greedy-Native Fused LM-Head Argmax breaks sub-second E2E latency at **`1570.1–1619.8 tok/s` (`0.915–0.944 s`, `4.60–4.77 ms` TPOT)** — **`+20.7%` to `+24.6%` faster than `vLLM 0.19.0 FP16 CUDA Graph`** with 100% exact HF token match.
> 2. **`W8A16` (`-0.43%` PPL)**: Adding deterministic Split-K + Fused `Add+RMSNorm` to both `o_proj` (`SK=2`, `1.59x` at `B=6`) and `down_proj` (`SK=4`, `1.24x`) eliminates 48 kernel launches and 48 `[B, H]` HBM round-trips per step, lifting zero-PPL-loss `W8A16` from `2523` to **`2734.4 tok/s` (`0.542 s`, `2.10x` vs `vLLM 0.19.0`)** at **`604.5 MB` Peak VRAM**.
> 3. **True-Folded AWQ `W4A16` (`g32`)**: Fusing `Split-K=4` `down_proj` + `W8 SK=2` `o_proj` directly into in-place `Add+RMSNorm` + Fused W4 LM-Head Argmax delivers **`2931.6–3034.9 tok/s` (`0.488–0.505 s`, `2.25x–2.33x` vs `vLLM 0.19.0`)** at just **`455.05 MB` Peak VRAM (`-62.3%`)**.

### 2. Lossless Prompt-Lookup Speculative Decoding (`RAG` / Context-Copying)

Measured on `Qwen2.5-0.5B-Instruct` (`4` concurrent context-copying requests, `96` output tokens, `draft_len=5`, Piecewise-32 verification bucket, [`speculative_benchmark.json`](benchmarks/results/speculative_benchmark.json)):

| Configuration | E2E Time (s) | Output Throughput (tok/s) | TPOT P50 | Acceptance Rate | Speedup & Output Parity |
| --- | ---: | ---: | ---: | ---: | --- |
| `FP16 Async + CUDAGraph` (`draft=0`) | `0.4309 s` | `891.23` | `4.29 ms` | — | `1.00x` Baseline |
| **`FP16 + PromptLookup` (`draft=5`)** | **`0.1195 s`** | **`3214.45`** | **`1.01 ms`** | **`90.59%` (`308/340`)** | **`3.61x` (`4/4` bit-exact)** |
| **`W8A16 + PromptLookup` (`draft=5`)** | **`0.0916 s`** | **`4189.99`** | **`0.73 ms`** | **`90.59%` (`308/340`)** | **`4.70x` (`0.73 ms` TPOT)** |
| **`W4-AWQ + PromptLookup` (`draft=5`)** | **`0.1036 s`** | **`3706.93`** | **`0.79 ms`** | **`90.59%` (`308/340`)** | **`4.16x` (`0.79 ms` TPOT)** |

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
| **Fused LM-Head + Argmax (`B=6`)** | `V=151936, K=896` | `1.064 ms` (`cuBLAS FP16`) | **`1.038 ms` (FP16) / `0.528 ms` (W8) / `0.340 ms` (W4)** | **1.03x / 2.02x / 3.13x** |
| **24-Layer MLP (`B=6`, Qwen2.5-0.5B)** | `H=896, I=4864` | `~2.65 ms` (`cuBLAS FP16`) | **`1.359 ms` (W8) / `1.045 ms` (W4 Split-K=4)** | **1.95x / 2.54x** |
| **E2E (`Qwen2.5-0.5B`, skewed)** | `conc=4 / 8 / 16` | `118.4 / 205.0 / 246.4 tok/s` | **`600.1 / 1066.1 / 1234.4 tok/s`** | **5.01x–5.20x throughput** |

### 4. Split-K FlashDecoding & Real-Model `W8A16` / `W4-AWQ` / `INT8` / `INT8-Had` Evaluation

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

#### Real `Qwen2.5-0.5B-Instruct` WikiText-2 Perplexity Across `FP16`, `W8A16`, `W4-AWQ`, `INT8`, and `INT8-Had`
Measured on `wikitext-2-raw-v1` test split (`1,792` evaluated tokens across `8 x 256` sequences; AWQ calibrated strictly on 8 disjoint general texts with **zero WikiText overlap**) and 100-step EN/ZH greedy generation ([`real_model_int8_eval.json`](benchmarks/results/real_model_int8_eval.json)):

![Real Qwen2.5 Quantization Perplexity](benchmarks/results/real_model_int8_ppl.png)

| Quantization Mode | Weights / KV Bits | 1-Seq KV Pool | WikiText-2 PPL | PPL Delta | Logit Cosine / KL | 100-Step Match / Notes |
| --- | --- | --- | --- | --- | --- | --- |
| **FP16 Baseline** | `W16 / KV16` | `3.75 MB` | `21.620` (`NLL=3.074`) | Reference | Reference | Reference (`1207.4 MB` Peak VRAM) |
| **`W8A16` (Per-Channel Wt)** | `W8 / KV16` | `3.75 MB` | **`21.526`** | **`-0.093 (-0.43%)`** | **`0.99926` / `0.00326`** | Zero PPL loss; `2523.4 tok/s`, `604.5 MB` VRAM |
| **`INT8-Had` (`Hadamard + g16`)** | `W16 / KV8` | **`2.11 MB (-43.7%)`** | **`22.171`** | **`+0.551 (+2.55%)`** | `0.99882` / `0.01017` | 100-step EN `42/100`, ZH `71/100` (64-blk `6.86 MB`) |
| **`W8A16 + INT8-Had`** | `W8 / KV8` | **`2.11 MB (-43.7%)`** | **`22.237`** | `+0.617 (+2.85%)` | `0.99803` / `0.01355` | `597.2 MB` Peak VRAM & `2523.6 tok/s` |
| **`INT8` (`per-head sym KV`)** | `W16 / KV8` | `1.93 MB (-48.4%)` | `22.948` | `+1.329 (+6.15%)` | `0.99486` / `0.05067` | 100-step EN `19/100`, ZH `19/100` (64-blk `6.28 MB`) |
| **`W4-AWQ` (`g32` MLP+LM, `W8` Attn)** | `W4+W8 / KV16` | `3.75 MB` | **`23.072`** | `+1.452 (+6.72%)` | `0.98786` / `0.10057` | Zero-leakage calib; **`3018.4 tok/s`, `455.1 MB` VRAM** *(vs uncalib sym W4 `+25.95%`)* |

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

- **Single-GPU Scope**: Focuses on single-GPU scheduling, KV/weight memory management, Triton kernels, CUDA Graph execution, and single-process OpenAI-compatible HTTP/SSE serving (`SamplingParams` supports greedy, `temperature`, `top_p`, and multi-character `stop` sequences), without multi-GPU tensor parallelism or multi-worker HTTP load balancing.
- **Workload Fit for Prompt-Lookup Speculative**: `speculative_draft_tokens > 0` provides `3.6x–4.7x` lossless speedups on context-copying / RAG / structured prompts (`90%+` draft acceptance), whereas at high concurrent decode (`conc=16`) with low match rates routing batches through Piecewise verification rather than async Full Decode Graphs reduces throughput.
- **Small-Model `W4-AWQ` Sensitivity**: On the compact `0.5B` model, quantizing both MLP and tied 152K-vocab `embed/lm_head` to 4-bit (`g32`) achieves `2932–3035 tok/s` at `455 MB` VRAM with `+6.72%` WikiText-2 PPL (down from `+25.95%` uncalibrated symmetric W4); setting `awq_quantize_lm_head=False` keeps tied vocab in `W8A16` for tighter PPL (`~+2.7%` raw) at a modest VRAM/latency trade-off, while `weight_quant="int8"` (`W8A16`) delivers `2734 tok/s` with `-0.43%` PPL.

---

## Quick Start

```bash
# 1. Install in editable mode
pip install -e ".[hf]"

# 2. Run all 29 unit, parity, Split-K+AddNorm, W8A16, W4-AWQ, OpenAI HTTP/SSE & CUDA Graph tests
PYTHONPATH=src python -m unittest discover -s tests -v

# 3. Launch the zero-dependency OpenAI-compatible continuous-batching HTTP/SSE server
PYTHONPATH=src python -m lite_paged_infer.server \
  --model-dir /path/to/Qwen2.5-0.5B-Instruct --weight-quant int8 --port 8000
# Query with standard OpenAI clients or curl (supports stream=true SSE & /health metrics):
# curl http://127.0.0.1:8000/v1/chat/completions -H "Content-Type: application/json" \
#   -d '{"messages":[{"role":"user","content":"Explain PagedAttention briefly."}],"max_tokens":64,"stream":true}'

# 4. Verify real checkpoint parity (HF vs Static vs Paged vs Triton+CUDAGraph)
PYTHONPATH=src:. python benchmarks/bench_parity_hf.py --model-dir /path/to/Qwen2.5-0.5B-Instruct --dtype float16

# 5. Run full 11-way external comparison (HF, vLLM 0.19, FP16 Async, INT8-Had, W8A16, W4-AWQ)
PYTHONPATH=src:. python benchmarks/bench_external_baselines.py --model-dir /path/to/Qwen2.5-0.5B-Instruct

# 6. Run kernel, real-model PPL, Split-K, and RAG speculative benchmarks
PYTHONPATH=src:. python benchmarks/bench_triton_kernels.py
PYTHONPATH=src:. python benchmarks/bench_int8_and_flash_decode.py
PYTHONPATH=src:. python benchmarks/bench_real_model_int8.py --model-dir /path/to/Qwen2.5-0.5B-Instruct
PYTHONPATH=src:. python benchmarks/bench_speculative.py --model-dir /path/to/Qwen2.5-0.5B-Instruct
```

## Project Structure

```text
lite-paged-infer/
├── src/lite_paged_infer/
│   ├── model/         # Shared-storage fused QKV/SwiGLU, W8A16 & True-Folded AWQ W4A16, Hadamard folding, HF loader
│   ├── kernels/       # Triton FP16/W8/W4 Split-K+AddNorm, evict_first, LM-Head Argmax, QKV RoPE+Had, SwiGLU, Paged Attn
│   ├── kv_cache/      # BlockAllocator (LRU + Blake2b APC), BlockManager (async slots + rollback), KV Pools
│   ├── engine/        # ContinuousBatchScheduler, EOS-Safe Async / Greedy-Native / Piecewise-32 / Speculative PagedLLMEngine
│   └── server/        # Zero-dependency asyncio OpenAI-compatible HTTP/1.1 + SSE continuous-batching server
├── tests/             # 29 parity, block manager, Triton, Split-K+AddNorm, W8/W4, OpenAI SSE server & speculative tests
├── benchmarks/        # HF/vLLM 11-way baselines, real WikiText-2 PPL, Split-K, speculative RAG & PNGs
└── docs/              # Architecture SVG & overview, roadmap, and Open-Source PR sprint guide
```
