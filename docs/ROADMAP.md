# Engineering & Open-Source PR Roadmap

This roadmap tracks the evolution of `lite-paged-infer` from a PyTorch paged-KV prototype into a benchmarked ML Systems inference engine.

## Phase 1: Core Engine & PyTorch Baselines (Completed)
- [x] Pure PyTorch Decoder-only model (`RMSNorm`, `RoPE`, `GQA`, `SwiGLU`) with `0.000` (`cu128`) logit parity against HuggingFace `Qwen2ForCausalLM` and `LlamaForCausalLM`
- [x] `BlockAllocator` with reference counting, LRU eviction, and rolling-hash Automatic Prefix Caching
- [x] `ContinuousBatchScheduler` with mixed prefill+decode batches, chunked prefill, and preemption/recomputation
- [x] `StaticBatchLLMEngine` baseline & memory/concurrency ablation suite on RTX 4070 Laptop GPU

## Phase 2: Custom Triton Kernels, CUDA Graphs & External Baselines (Completed)
- [x] **GitHub Actions CI**: Automated `.github/workflows/ci.yml` unit and parity checks on every push
- [x] **Fused Add+RMSNorm (`triton_rmsnorm.py`)**, **SwiGLU (`triton_silu_and_mul`)**, and **QKV RoPE+KV-Write (`triton_fused_qkv_rope_and_kv_write`)**: Up to **5.13x** Add+Norm speedup (`199.9 GB/s`)
- [x] **Tensor-Core (`tl.dot`) Paged Prefill & GQA Decode + Power-of-2 Split-K FlashDecoding (`triton_paged_attention.py`)**:
  - Block-tiled `tl.dot` paged prefill (**3.13x–9.01x** over PyTorch gather + SDPA)
  - GQA-grouped `tl.dot` decode (**7.53x–18.08x** over PyTorch gather; `0.189 ms` at `B=32, L=2048` with `0.05 MB` temp workspace)
  - Two-stage Split-K FlashDecoding (`splits in {1,2,4,8,16}` for zero mid-run JIT stalls; **2.49x–6.84x** over 1-stage Triton at `B=1, L=512..4096`)
- [x] **Shared-Workspace FULL + PIECEWISE CUDA Graphs (`[2..16]` decode, `[64..1536]` mixed/prefill)** & **Zero-Duplicate Fused Weights**
- [x] **Real `Qwen2.5-0.5B-Instruct` Verification & External Baselines vs. HF & vLLM 0.19.0**:
  - 100% EN/ZH exact greedy parity vs HF `transformers` (`hf_real_parity.json`)
  - Real `wikitext-2-raw-v1` evaluation (`real_model_int8_eval.json`) across `FP16`, `INT8`, `INT8-Had`, `W8A16`, and `W8A16 + INT8-Had`

## Phase 3: Async Pipelining, W8A16, Native Triton INT8-Had & Speculative Decoding (Completed)
- [x] **Async Overlapped Double-Buffered Decode Pipeline + In-Graph Token Patching (`triton_patch_next_input_ids`)**: Overlaps CPU scheduling, slot preparation, and WDDM graph dispatch behind GPU replay, pushing lossless **FP16** throughput to **`1420.20 tok/s` (`1.044 s`)** (`+10.5%` faster than `vLLM 0.19.0 CUDA Graph` at `1285.17 tok/s`)
- [x] **Fused Triton `W8A16` Linear + Tied INT8 Embedding/LM-Head (`triton_w8a16.py`)**: Per-channel `int8` weight-only `tl.dot` kernel freeing FP16 weight buffers and sharing tied vocab storage—hitting **`2414.43 tok/s` (`0.614 s`)**, cutting total Peak VRAM to **`622.6 MB` (`-49.5%`)** with `-0.43%` lower WikiText-2 PPL (`21.53` vs FP16 `21.62`)
- [x] **In-Kernel Triton Hadamard + Pre-Folded `o_proj` (`int8_had`)**: Enables FULL & Piecewise CUDA Graphs for `int8_had` (`1413.52 tok/s` standalone FP16+Had; `2369.82 tok/s` at **`615.3 MB`** peak VRAM with `W8A16+INT8-Had`)
- [x] **Lossless Prompt-Lookup Speculative Decoding (`speculative_draft_tokens`)**: Suffix n-gram drafting + Piecewise CUDA Graph verification with KV slot rollback (`3.38x–3.43x` speedup on RAG context-copying at `90.6%` acceptance and `4/4` bit-exact parity)

## Phase 4: Upstream PR Sprint & Future Extensions (Active)
Use the scheduler, KV cache, and Triton kernel foundation to contribute upstream (see [PR_SPRINT_GUIDE.md](PR_SPRINT_GUIDE.md)):
- **Target 1 (`vllm-project/vllm`)**: `v1/core` KV cache manager edge cases, prefix caching test coverage, and scheduler invariants
- **Target 2 (`huggingface/transformers`)**: `DynamicCache` / `StaticCache` GQA and RoPE validation fixes
- **Potential Future Extensions**: AWQ/GPTQ-calibrated `W4A16` (addressing uncalibrated 0.5B `INT4` perplexity sensitivity), continuous multi-tenant HTTP/SSE frontend, and BF16 multi-GPU tensor parallelism
