# 6-Week Engineering & Open-Source PR Roadmap

This roadmap turns `lite-paged-infer` from a clean core engine into a standout AI Systems portfolio project for graduate school applications and MLSys/Infra interviews.

## Phase 1: Core Engine & GPU Benchmarks (Completed)
- [x] Pure PyTorch Decoder-only model (`RMSNorm`, `RoPE`, `GQA`, `SwiGLU`) with $< 10^{-5}$ logit parity against HuggingFace `Qwen2ForCausalLM` and `LlamaForCausalLM`
- [x] `BlockAllocator` with reference counting, LRU eviction, and rolling-hash Automatic Prefix Caching
- [x] `ContinuousBatchScheduler` with mixed prefill+decode batches, chunked prefill, and preemption/recomputation
- [x] Fair apples-to-apples `StaticBatchLLMEngine` baseline & RTX 4070 benchmark/ablation suite

## Phase 2: Real Checkpoints, CI & Triton GPU Kernels (Completed)
- [x] **GitHub Actions CI**: Added `.github/workflows/ci.yml` running the unit & parity test suite on every push
- [x] **WSL2 + Triton Custom Kernels**:
  1. Implemented **Fused Add+RMSNorm** Triton kernel (`src/lite_paged_infer/kernels/triton_rmsnorm.py`) achieving **2.36x–12.71x** latency speedup and up to **184.8 GB/s** effective bandwidth
  2. Implemented **Block-Tiled Online-Softmax PagedAttention** Triton kernel (`src/lite_paged_infer/kernels/triton_paged_attention.py`) achieving **2.57x–17.52x** kernel speedup, cutting temporary KV gather VRAM from **147.6 MB to 0.05 MB**, and reaching **3.40x** end-to-end throughput (`181.3 tok/s` vs `53.3 tok/s` at `conc=8`)
  3. Implemented **Two-Stage Split-K FlashDecoding** (with exact log-sum-exp reduction, **2.54x–5.63x** speedup over 1-stage Triton at `B=1`) and **Symmetric Per-Token-Per-Head INT8 KV Cache Quantization** with on-the-fly Triton register dequantization (**48.44% KV memory saved**, **2.14x** concurrency, `0.999974` cosine similarity)
- [ ] **Optional Real Checkpoint Parity**: Download `Qwen/Qwen2.5-0.5B-Instruct` and verify via `benchmarks/bench_parity_hf.py --model-dir <path>`

## Phase 3: Open-Source Contributions (Active — See `docs/PR_SPRINT_GUIDE.md`)
Use the codebase intuition built in Phases 1–2 to land 1–2 real PRs in mainstream repositories:
- **Target 1 (`vllm-project/vllm`)**: Look at `good first issue` / `v1` scheduler & prefix-cache test coverage issues (`vllm/v1/core/kv_cache_manager.py`, block pool edge cases, metric logging).
- **Target 2 (`huggingface/transformers`)**: Look at cache / attention edge-case issues (`DynamicCache`, `StaticCache`, GQA/RoPE validation).
- **Target 3 (`sgl-project/sglang`)**: RadixAttention / prefix cache edge-case tests or doc/benchmark improvements.

Link merged PRs directly on your GitHub Profile README alongside this repository.
