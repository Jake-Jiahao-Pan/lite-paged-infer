# Engineering & Open-Source PR Roadmap

This roadmap tracks the evolution of `lite-paged-infer` from a pure PyTorch paged-KV prototype into a verified, benchmarked ML Systems project.

## Phase 1: Core Engine & PyTorch Baselines (Completed)
- [x] Pure PyTorch Decoder-only model (`RMSNorm`, `RoPE`, `GQA`, `SwiGLU`) with `0.000` (`cu128`) / `< 5e-7` (`cu124`) logit parity against HuggingFace `Qwen2ForCausalLM` and `LlamaForCausalLM`
- [x] `BlockAllocator` with reference counting, LRU eviction, and rolling-hash Automatic Prefix Caching
- [x] `ContinuousBatchScheduler` with mixed prefill+decode batches, chunked prefill, and preemption/recomputation
- [x] `StaticBatchLLMEngine` baseline & memory/concurrency ablation suite on RTX 4070 Laptop GPU

## Phase 2: Custom Triton Kernels, CUDA Graphs & External Baselines (Completed)
- [x] **GitHub Actions CI**: Automated `.github/workflows/ci.yml` unit and parity checks on every push
- [x] **Fused Add+RMSNorm Triton Kernel** (`src/lite_paged_infer/kernels/triton_rmsnorm.py`): Up to **4.26x** latency reduction (`199.8 GB/s` at `T=512`)
- [x] **Tensor-Core (`tl.dot`) Paged Prefill & GQA Decode + Split-K FlashDecoding** (`src/lite_paged_infer/kernels/triton_paged_attention.py`):
  - Block-tiled `tl.dot` paged prefill reading `prefill_block_tables` directly (**2.44x–6.95x** speedup over PyTorch gather + SDPA)
  - GQA-grouped `tl.dot` decode sharing KV loads across query heads (**7.47x–18.13x** speedup over PyTorch gather; `0.188 ms` at `B=32, L=2048` with `0.05 MB` workspace)
  - Two-stage Split-K FlashDecoding with exact LSE reduction (**2.16x–5.38x** over 1-stage Triton at `B=1, L=512..4096`)
- [x] **Bucketed CUDA Graph Decode Replay** (`PagedLLMEngine`, scratch sink block + `max_pos_hint`): Cuts decode TPOT P50 to **6.23–14.09 ms** and boosts end-to-end throughput **5.06x** over eager Triton
- [x] **Real `Qwen2.5-0.5B-Instruct` Verification & External Baselines**:
  - 100% EN/ZH token-for-token match vs HF `transformers` (`hf_real_parity.json`)
  - Real `wikitext-2-raw-v1` `FP16` vs `INT8` vs `INT8-Had` (Hadamard + `group_size=16`) evaluation (`INT8-Had` reduces PPL delta from `+1.34 / +6.20%` down to `+0.47 / +2.17%` while saving `43.7%` KV VRAM, `real_model_int8_eval.json`)
  - Isolated 24-request external benchmark with zero-duplicate weight sharing, fused QKV/SwiGLU/RoPE+KV-Write, Full Decode + Piecewise Mixed CUDA Graphs & pinned staging: **`1370.01 tok/s` (`1.08 s`, `1256.5 MB` peak VRAM)** vs HF Batched (`147.16 tok/s`), StaticBatch (`164.18 tok/s`), vLLM Eager (`304.10 tok/s`, ours Eager **`555.77 tok/s`**), and **`vLLM 0.19.0 CUDA Graph` (`1203.12 tok/s`, `1.23 s`)**

## Phase 3: Open-Source Contributions & Future Extensions (Active)
Use the scheduler, KV cache, and Triton kernel experience built in Phases 1–2 to contribute upstream (see [PR_SPRINT_GUIDE.md](PR_SPRINT_GUIDE.md)):
- **Target 1 (`vllm-project/vllm`)**: `v1/core` KV cache manager edge cases, prefix caching test coverage, and scheduler invariants
- **Target 2 (`huggingface/transformers`)**: `DynamicCache` / `StaticCache` GQA and RoPE validation fixes
- **Potential Engine Extensions**: Full fused Hadamard Triton kernel (`int8_had` in Piecewise Graphs), INT4 group-wise KV quantization for `7B+` models, and an OpenAI-compatible async HTTP server
