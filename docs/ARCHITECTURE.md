# Architecture Overview

`lite-paged-infer` separates **Model Execution**, **KV Memory Management**, and **Iteration-Level Scheduling** into three cleanly decoupled subsystems, matching the design pattern of production serving engines like vLLM and Sarathi-Serve.

![lite-paged-infer Architecture](architecture.svg)

## 1. Fused-Projection Decoder Core (`src/lite_paged_infer/model/`)
- **`RMSNorm`**: Float32 variance accumulation for numerical stability across `fp16`/`bf16`.
- **`RotaryEmbedding`**: Precomputed `(cos, sin)` tables with cached model-`dtype` views (`_cos_typed`, `_sin_typed`) indexed by arbitrary per-token `position_ids`, eliminating per-layer `.to(dtype)` casts.
- **`CausalSelfAttention` & `SwiGLU`**: Maintain HuggingFace-compatible `q_proj`/`k_proj`/`v_proj` and `gate_proj`/`up_proj` submodules for `strict=True` loading, with `pack_fused_weights()` packing contiguous `qkv_proj` and `gate_up_proj` matrices and aliasing `nn.Parameter.data` directly to views (eliminating ~478 MB of duplicate weight VRAM while auto-invalidating via `register_load_state_dict_post_hook`).

## 2. Paged KV Cache & Automatic Prefix Caching (`src/lite_paged_infer/kv_cache/`)
- **`BlockAllocator`**:
  - Maintains physical block IDs in an `OrderedDict` LRU free pool with per-block `ref_counts`.
  - When **Automatic Prefix Caching (APC)** is enabled, completed KV blocks are hashed via a rolling 128-bit `blake2b` chain `(parent_hash, token_ids_block)`.
  - Freed blocks with `ref_count == 0` remain searchable in `hash_to_block` until LRU-evicted for a new allocation, allowing zero-copy prefix reuse across independent requests.
- **`PagedKVCachePool`**:
  - Contiguous physical GPU slabs `[num_blocks + extra_blocks, block_size, num_kv_heads, head_dim]` per Transformer layer (`extra_blocks=1` reserves a dedicated scratch sink block for padded CUDA Graph decode slots).
  - Supports FP16/FP32 storage, **`int8`** (symmetric per-token-per-head), and **`int8_had`** (Walsh-Hadamard orthogonal rotation + `group_size=16` INT8 scales) with online FP32 register dequantization inside Triton attention kernels.

## 3. Custom Triton Fused Kernels & Pinned CUDA Graph Replay (`src/lite_paged_infer/kernels/` & `engine/`)
- **`triton_fused_add_rms_norm_inplace`**: Fuses residual add + FP32-variance RMSNorm in a single SRAM pass while updating `residual` in-place, removing HBM round-trips and intermediate residual allocations.
- **`triton_fused_qkv_rope_and_kv_write`**: Rotates Q and K straight out of packed `qkv_proj` `[T, (H_q + 2*H_kv)*D]` tensors and scatters rotated K and V (with optional INT8 quantization) directly into non-contiguous KV pool blocks in a single kernel per layer.
- **`triton_silu_and_mul`**: Coalesced SwiGLU activation (`silu(gate) * up`) directly over packed `gate_up_proj` outputs.
- **`triton_paged_prefill_attention` & `triton_paged_decode_attention`**: Tensor Core (`tl.dot`) block-tiled prefill and GQA-grouped decode supporting pre-allocated zero-copy `out=` buffers, 3D/4D INT8 scales, and SM-aware Split-K FlashDecoding (`_flash_decode_splitk_stage2`).
- **Full + Piecewise Pinned CUDA Graph Replay (`PagedLLMEngine`)**: Uses contiguous pinned host staging (`[4, bucket_size]` decode / `[3, T_pad]` piecewise) updated via zero-copy NumPy views and non-blocking H2D DMA, skips `hidden[sample_indices]` via `all_decode_sampled`, captures `torch.argmax` inside decode graphs (`[2, 4, 6, 8, 12, 16, ...]`), and captures `head`/`mid`/`tail` Piecewise graphs (`[64, 128, 256, 384, 512]`) around dynamic attention for mixed prefill+decode batches.

## 4. Iteration-Level Continuous Batching (`src/lite_paged_infer/engine/`)
- **`ContinuousBatchScheduler`**:
  - **Phase 1 (Running)**: Schedules 1-token decode steps and chunked-prefill continuations; if free blocks run out, preempts the lowest-priority running sequence (freeing its blocks and placing it at the front of the waiting queue for deterministic recomputation).
  - **Phase 2 (Admission)**: Admits waiting requests up to `max_num_seqs` and `max_num_batched_tokens`, automatically skipping cached prefix blocks during prefill.
- **`StaticBatchLLMEngine` (Baseline)**:
  - Pre-allocates `[max_batch_size, max_model_len, num_kv_heads, head_dim]` buffers, left-pads prompts to the batch max length, and executes lockstep decode until the longest sequence finishes—faithfully reproducing static-batching memory fragmentation and head-of-line blocking.
