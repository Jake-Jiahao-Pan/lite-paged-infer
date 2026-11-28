# 6-Week Engineering & Open-Source PR Roadmap

This roadmap turns `lite-paged-infer` from a clean core engine into a standout AI Systems portfolio project for graduate school applications and MLSys/Infra interviews.

## Phase 1: Core Engine & GPU Benchmarks (Completed)
- [x] Pure PyTorch Decoder-only model (`RMSNorm`, `RoPE`, `GQA`, `SwiGLU`) with $< 10^{-5}$ logit parity against HuggingFace `Qwen2ForCausalLM` and `LlamaForCausalLM`
- [x] `BlockAllocator` with reference counting, LRU eviction, and rolling-hash Automatic Prefix Caching
- [x] `ContinuousBatchScheduler` with mixed prefill+decode batches, chunked prefill, and preemption/recomputation
- [x] Fair apples-to-apples `StaticBatchLLMEngine` baseline & RTX 4070 benchmark/ablation suite

## Phase 2: Real Checkpoints, CI & Triton GPU Kernels (Weeks 2–4)
- [ ] **Real Checkpoint Parity**: Download `Qwen/Qwen2.5-0.5B-Instruct` or `HuggingFaceTB/SmolLM2-360M-Instruct` and verify identical generation via `benchmarks/bench_parity_hf.py --model-dir <path>`
- [ ] **GitHub Actions CI**: Add `.github/workflows/ci.yml` running `unittest` / `pytest` on CPU on every push so the README carries a live green passing badge
- [ ] **WSL2 + Triton Custom Kernels**:
  1. Write a **Fused RMSNorm + Residual Add** Triton kernel in WSL2 Ubuntu-22.04 and benchmark kernel latency vs `torch.compile` and PyTorch eager
  2. Write a **Block-Tiled PagedAttention Triton Kernel** (online softmax over `block_tables` without materializing intermediate `k_cache[block_tables]` gather tensors) and measure peak VRAM & decode TPOT improvements

## Phase 3: Open-Source Contributions (Weeks 5–6)
Use the codebase intuition built in Phases 1–2 to land 1–2 real PRs in mainstream repositories:
- **Target 1 (`vllm-project/vllm`)**: Look at `good first issue` / `v1` scheduler & prefix-cache test coverage issues (`vllm/v1/core/kv_cache_manager.py`, block pool edge cases, metric logging).
- **Target 2 (`huggingface/transformers`)**: Look at cache / attention edge-case issues (`DynamicCache`, `StaticCache`, GQA/RoPE validation).
- **Target 3 (`sgl-project/sglang`)**: RadixAttention / prefix cache edge-case tests or doc/benchmark improvements.

Link merged PRs directly on your GitHub Profile README alongside this repository.
