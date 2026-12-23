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
  - Real `wikitext-2-raw-v1` evaluation (`real_model_int8_eval.json`) across `FP16`, `INT8`, `INT8-Had`, `W8A16`, `W8A16 + INT8-Had`, and `W4-AWQ`

## Phase 3: Async Pipelining, `W8A16`, Native Triton `INT8-Had` & Speculative Decoding (Completed)
- [x] **Async Overlapped Double-Buffered Decode Pipeline + In-Graph Token Patching (`triton_patch_next_input_ids`)**
- [x] **Fused Triton `W8A16` Linear + Tied INT8 Embedding/LM-Head (`triton_w8a16.py`)**
- [x] **In-Kernel Triton Hadamard + Pre-Folded `o_proj` (`int8_had`)**
- [x] **Lossless Prompt-Lookup Speculative Decoding (`speculative_draft_tokens`)**

## Phase 4: Greedy-Native Fused LM-Head Argmax, EOS-Safe Async & True-Folded AWQ `W4A16` (Completed)
- [x] **Unified Fused `FP16` / `W8A16` / `W4A16` LM-Head + Block-Argmax & Greedy-Native CUDA Graphs**: Eliminates `[B, 151936]` HBM logit materialization on greedy decode (`-26.6 MB` VRAM; `0.340 ms` W4 / `0.528 ms` W8 / `1.038 ms` FP16 vs `1.064 ms` cuBLAS FP16), lifting `FP16` isolated to **`1504.4 tok/s` (`0.985 s`)**, `INT8-Had` to **`1540.7 tok/s` (`0.962 s`)**, and `W8A16` to **`2523.4 tok/s` (`0.587 s`, `597–605 MB` VRAM)**
- [x] **EOS-Safe Async Decode Overlap**: Deferred block release (`defer_free_ids`) enables async pipelining under `ignore_eos=False` with 100% exact token parity and zero leaked blocks
- [x] **True-Folded AWQ `W4A16` + Transposed `[G, N]` Scales + Deterministic `Split-K=4` (`triton_w4a16.py`, `awq.py`)**: Zero-overhead folded AWQ calibration (`g32`) + 1D coalesced scales/mins + `Split-K=4` `down_proj` (`1.045 ms` across 24 layers) + single-kernel tied 4-bit embedding breaks **`3018.40 tok/s` (`0.491 s`, `2.26x` vs vLLM 0.19, `20.16x` vs HF)** at **`455.05 MB` Peak VRAM (`-62.3%`)** with `23.07` WikiText-2 PPL (strictly zero-leakage calibration)
- [x] **Sub-1ms TPOT Speculative RAG (`bench_speculative.py`)**: `3370.6 tok/s` (`W8A16`, `0.95 ms` TPOT, `3.82x`) and `3180.3 tok/s` (`W4-AWQ`, `0.95 ms` TPOT, `3.61x`)

## Phase 5: Split-K Fused `Add+RMSNorm`, L2-Streaming `FP16`, OpenAI SSE Server & Upstream PR (Completed)
- [x] **Unified Split-K + In-Place `Add+RMSNorm` Epilogue (`FP16`, `W8A16`, `W4-AWQ`) & L2-Streaming `FP16` (`evict_first`)**: Eliminates up to 48 kernel launches and 48 `[B, H]` HBM round-trips per decode step across `o_proj` (`SK=2`) and `down_proj` (`SK=4`), lifting pure lossless `FP16` to **`1570.1–1619.8 tok/s` (`0.915–0.944 s`, `+20.7%–24.6%` vs `vLLM 0.19.0`)** and zero-PPL-loss `W8A16` to **`2734.4 tok/s` (`0.542 s`, `2.10x` vs `vLLM 0.19.0`)**
- [x] **Piecewise-32 Speculative Verification Bucket & `PagedLLMEngine.close()`**: Halves verification padding on 4-way RAG speculative decoding, lifting `W8A16 + PromptLookup` to **`4189.99 tok/s` (`0.73 ms` TPOT, `4.70x`)**, `W4-AWQ + PromptLookup` to **`3706.93 tok/s` (`0.79 ms` TPOT, `4.16x`)**, and `FP16 + PromptLookup` to **`3214.45 tok/s` (`1.01 ms` TPOT, `3.61x`, `4/4` bit-exact)**
- [x] **Zero-Dependency OpenAI-Compatible Async Continuous-Batching HTTP/SSE Server (`lite-paged-serve`)**: Full `/health`, `/v1/models`, `/v1/completions`, and `/v1/chat/completions` support with real-time token SSE streaming, multi-character stop-string prefix holdback buffering, client-disconnect KV reclamation, and 29/29 passing tests
- [x] **Upstream Open-Source Contribution**: Submitted [`huggingface/transformers#52347`](https://github.com/huggingface/transformers/pull/52347) fixing a fatal `KeyError` race in async continuous batching when cancelled or offloaded pending-fork requests remain in `scheduler._requests_to_fork`, with deterministic cancel/soft-reset/CPU-offload regression tests
- **Potential Future Extensions**: BF16 multi-GPU tensor parallelism, FP8 KV/weight kernels on Hopper/Blackwell, and 7B/32L+ AWQ/Marlin benchmarks
