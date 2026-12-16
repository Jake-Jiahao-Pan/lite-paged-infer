# Architecture Overview

`lite-paged-infer` separates **Model Execution**, **KV Memory Management**, and **Async Iteration-Level Scheduling** into three cleanly decoupled subsystems, matching the design pattern of production serving engines like vLLM and SGLang.

![lite-paged-infer Architecture](architecture.svg)

## 1. Zero-Duplicate & W8A16 Decoder Core (`src/lite_paged_infer/model/`)
- **Host-Mmap Lazy Safetensors Loader (`hf_loader.py`)**: Streams tensors via read-only CPU mmap and casts BF16/FP32 directly onto the target CUDA device without temporary double-GPU-buffer spikes during load.
- **`RMSNorm` & `RotaryEmbedding`**: Float32 variance accumulation for `fp16`/`bf16` stability; precomputed `(cos, sin)` tables cached in the model activation dtype (`_cos_typed`, `_sin_typed`).
- **Shared Fused Weights (`CausalSelfAttention` & `SwiGLU`)**: `pack_fused_weights()` concatenates `q/k/v` and `gate/up` projections and aliases `nn.Parameter.data` directly to contiguous views (preserving HF `state_dict()` parity with zero duplicate weight VRAM).
- **W8A16 Weight-Only Quantization (`quantize_weights_int8()`)**: Converts fused QKV, O, GateUp, Down, and LM-head weights into symmetric per-channel `int8` (`weight_quant="int8"`), freeing FP16 buffers in-place—and when `tie_word_embeddings=True`, **`embed_tokens_lookup` shares the quantized `int8` LM-head storage** (`model.lm_head.weight = None`, `embed_tokens.weight = None`), cutting total serving Peak VRAM from `1234 MB` down to **`615–623 MB`**.
- **Zero-Overhead Hadamard Folding (`prepare_hadamard_o_proj()`)**: Pre-multiplies $H_D$ into `o_proj` weights before execution (and before W8A16 quantization when combined) so `int8_had` eliminates runtime inverse Hadamard matrix multiplies after attention.

## 2. Paged KV Cache & Prefix Cache (`src/lite_paged_infer/kv_cache/`)
- **`BlockAllocator` & `BlockManager`**:
  - `OrderedDict` LRU free pool with reference counts and chained 128-bit `blake2b` Automatic Prefix Caching (APC).
  - Fast-path `prepare_next_decode_slot()` + `sync_prefix_hashes()` lets async decode overlap schedule the next step before GPU token IDs return to CPU; `rollback_tokens()` cleanly rewinds computed lengths after speculative draft rejection.
- **`PagedKVCachePool`**: Contiguous `[num_blocks + extra_blocks, block_size, num_kv_heads, head_dim]` slabs supporting `fp16`, `int8` (symmetric per-head), and `int8_had` (Walsh-Hadamard rotation + `group_size=16` scales).

## 3. Custom Triton Fused Kernels (`src/lite_paged_infer/kernels/`)
- **`triton_w8a16_linear` (`triton_w8a16.py`)**: Per-channel `int8` -> `fp16`/`bf16` dequantization in registers fused into Tensor Core `tl.dot` with optional bias (`BLOCK_N=64` for large vocab LM-head projections, `BLOCK_M=32, BLOCK_N=128` for prefill), reaching **~2×** speedup over FP16 cuBLAS at decode (`B <= 16`).
- **`triton_fused_qkv_rope_and_kv_write` (`triton_fused_ops.py`)**: Rotates Q/K directly from packed `qkv_proj` outputs and scatters K/V into physical KV blocks in 1 kernel/layer, including `_fused_qkv_rope_had_kv_write_kernel` for in-kernel Walsh-Hadamard quadrant `tl.dot` rotation + group-16 `int8_had` quantization on FP16/BF16 GPU runs. Also exports `triton_patch_next_input_ids` for GPU-resident async token handoff.
- **`triton_fused_add_rms_norm_inplace` & `triton_silu_and_mul`**: In-place residual update + RMSNorm and coalesced SwiGLU activation.
- **`triton_paged_prefill_attention` & `triton_paged_decode_attention`**: `tl.dot` block-tiled causal prefill, GQA-grouped `tl.dot` decode, 3D/4D INT8 scale dequantization, and power-of-2 Split-K FlashDecoding (`{1, 2, 4, 8, 16}` preventing mid-run Triton JIT stalls).

## 4. Async Overlapped Decoding, Shared Piecewise Graphs & Speculative Verification (`src/lite_paged_infer/engine/`)
- **Zero-Sync Async Decode Overlap (`_launch_async_decode_step` / `_drain_async_decode_step`)**: Double-buffered pinned host metadata (`[2, 5, bucket]`, `[2, bucket, max_blocks]`) + non-blocking D2H `output_argmax` copy + `triton_patch_next_input_ids` launch step $t+1$ onto the GPU stream while step $t$ finishes, overlapping CPU scheduling and WDDM graph dispatch behind GPU execution with 100% deterministic token parity.
- **Shared-Workspace FULL + PIECEWISE CUDA Graphs**: Captures Full Decode graphs (`[2, 4, 6, 8, 12, 16, ...]`) and `head`/`mid`/`tail` Piecewise graphs (`[64, 128, 256, 384, 512, 1024, 1408, 1536]`) over ONE shared `_PiecewiseWorkspace` and pinned staging buffers—covering large initial prefills, mixed prefill+decode steps, `int8_had`, and multi-token speculative verification.
- **Lossless Prompt-Lookup Speculative Decoding (`speculative_draft_tokens > 0`)**: Suffix n-gram matcher (`find_prompt_lookup_draft`) verified in parallel via `triton_paged_prefill_attention` and Piecewise CUDA Graphs with exact KV slot rollback on mismatch (`3.38x–3.43x` speedup on RAG / context-copying workloads with `4/4` bit-exact output match).
