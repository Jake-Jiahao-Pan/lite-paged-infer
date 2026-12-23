# Architecture Overview

`lite-paged-infer` separates **Model Execution**, **KV Memory Management**, and **EOS-Safe Async Iteration-Level Scheduling** into cleanly decoupled subsystems, matching the design pattern of production serving engines like vLLM and SGLang.

![lite-paged-infer Architecture](architecture.svg)

## 1. Zero-Duplicate, `W8A16` & True-Folded AWQ `W4A16` Decoder Core (`src/lite_paged_infer/model/`)
- **Host-Mmap Lazy Safetensors Loader (`hf_loader.py`)**: Streams tensors via read-only CPU mmap and casts BF16/FP32 directly onto the target CUDA device without temporary double-GPU-buffer spikes during load.
- **`RMSNorm` & `RotaryEmbedding`**: Float32 variance accumulation for `fp16`/`bf16` stability; precomputed `(cos, sin)` tables cached in the model activation dtype (`_cos_typed`, `_sin_typed`).
- **Shared Fused Weights (`CausalSelfAttention` & `SwiGLU`)**: `pack_fused_weights()` concatenates `q/k/v` and `gate/up` projections and aliases `nn.Parameter.data` directly to contiguous views (preserving HF `state_dict()` parity with zero duplicate weight VRAM).
- **`W8A16` Weight-Only Quantization (`quantize_weights_int8()`)**: Converts fused QKV, O, GateUp, Down, and tied `embed_tokens`/`lm_head` weights into symmetric per-channel `int8` (`weight_quant="int8"`), freeing FP16 buffers in-place and cutting total serving Peak VRAM from `1207.4 MB` down to **`597.2–604.5 MB`**.
- **True-Folded AWQ `W4A16` (`awq.py`, `quantize_weights_int4_awq()`)**: Captures MLP input & `down_proj` activation salience on disjoint calibration texts (`DEFAULT_AWQ_CALIB_TEXTS`), runs $\alpha$-grid MSE search, and folds optimal channel scales directly into `post_attention_layernorm.weight`, `gate/up_proj`, and `down_proj` with **zero runtime scaling overhead**. Packs MLP + optional tied `embed_tokens`/`lm_head` into split-half coalesced `uint8` 4-bit nibbles with transposed `[G, N]` scales/mins (`weight_quant="int4_awq"`), cutting total Peak VRAM to **`455.05 MB` (`-62.3%`)**.
- **Zero-Overhead Hadamard Folding (`prepare_hadamard_o_proj()`)**: Pre-multiplies $H_D$ into `o_proj` weights before execution (and before W8A16 quantization when combined) so `int8_had` eliminates runtime inverse Hadamard matrix multiplies after attention.

## 2. Paged KV Cache & Prefix Cache (`src/lite_paged_infer/kv_cache/`)
- **`BlockAllocator` & `BlockManager`**:
  - `OrderedDict` LRU free pool with reference counts and chained 128-bit `blake2b` Automatic Prefix Caching (APC).
  - Fast-path `prepare_next_decode_slot()` + `sync_prefix_hashes()` lets async decode overlap schedule step $t+1$ before step $t$ token IDs return to CPU; `rollback_tokens()` cleanly rewinds computed lengths after speculative draft rejection.
- **`PagedKVCachePool`**: Contiguous `[num_blocks + extra_blocks, block_size, num_kv_heads, head_dim]` slabs supporting `fp16`, `int8` (symmetric per-head), and `int8_had` (Walsh-Hadamard rotation + `group_size=16` scales).

## 3. Custom Triton Fused Kernels (`src/lite_paged_infer/kernels/`)
- **Coalesced `W4A16` BK=128 + Deterministic Split-K=4 + Tied Embedding (`triton_w4a16.py`)**:
  - Transposed `[G, N]` contiguous scale/min layout eliminates scalar repeated-index gathers so every CTA performs 1D cache-line loads alongside coalesced `uint8` split-half nibble unpacking (`eviction_policy="evict_first"`).
  - Deterministic two-stage `Split-K=4` (`_w4a16_bk128_splitk_s1_kernel` + `_w4a16_splitk_s2_kernel`) saturates all SMs on small-$N$, large-$K$ decode projections (`down_proj`), accelerating 24-layer MLP to **`1.045 ms`** (`2.54x` vs cuBLAS FP16).
  - Fused `triton_w4a16_lm_head_argmax` (`0.340 ms` at `V=151936`) avoids `[B, V]` HBM logit writeback, and `_w4a16_embedding_kernel` performs single-kernel CUDA-Graph-safe tied 4-bit embedding lookup.
- **`W8A16` GEMM & Unified `FP16`/`W8A16` Fused LM-Head + Block-Argmax (`triton_w8a16.py`)**: Per-channel `int8 -> fp16/bf16` in-register `tl.dot` with `evict_first`, plus 2-stage `triton_lm_head_argmax` eliminating `[B, V]` HBM logits on greedy decode (`-26.6 MB` VRAM).
- **`triton_fused_qkv_rope_and_kv_write` (`triton_fused_ops.py`)**: Rotates Q/K directly from packed `qkv_proj` outputs and scatters K/V into physical KV blocks in 1 kernel/layer, including `_fused_qkv_rope_had_kv_write_kernel` for in-kernel Walsh-Hadamard quadrant `tl.dot` rotation + group-16 `int8_had` quantization, plus `triton_patch_next_input_ids`.
- **`triton_fused_add_rms_norm_inplace`, `triton_silu_and_mul`, `triton_paged_prefill_attention`, and `triton_paged_decode_attention`**: In-place residual update + RMSNorm, coalesced SwiGLU, `tl.dot` causal prefill, GQA-grouped `tl.dot` decode, and power-of-2 Split-K FlashDecoding (`{1, 2, 4, 8, 16}`).

## 4. EOS-Safe Async Overlapped Decoding, Greedy-Native & Shared Piecewise Graphs (`src/lite_paged_infer/engine/`)
- **EOS-Safe Async Decode Overlap (`_launch_async_decode_step` / `_drain_async_decode_step`)**: Double-buffered pinned host metadata (`[2, 5, bucket]`, `[2, bucket, max_blocks]`), non-blocking D2H `output_argmax` copy, and `triton_patch_next_input_ids` overlap CPU scheduling and WDDM graph dispatch behind GPU replay. When `ignore_eos=False` and a request emits EOS at step $t$ while step $t+1$ is already in-flight on GPU, `defer_free_ids` retains its physical blocks until step $t+1$'s CUDA event completes, then frees them cleanly with zero corruption or leaks.
- **Greedy-Native FULL Decode + Shared-Workspace PIECEWISE CUDA Graphs**: `_decode_graphs` captures `forward_paged_argmax` with `output_logits=None` (lazily capturing `_sampling_decode_graphs` only for `temperature > 0`), paired with ONE shared `_PiecewiseWorkspace` across buckets `[64..1536]`.
- **Lossless Prompt-Lookup Speculative Decoding (`speculative_draft_tokens > 0`)**: Suffix n-gram drafting verified in parallel via Piecewise CUDA Graphs with exact KV slot rollback on mismatch (`3.20x–3.82x` speedup on RAG / context-copying, sub-1ms TPOT on `W8A16` / `W4-AWQ`).
