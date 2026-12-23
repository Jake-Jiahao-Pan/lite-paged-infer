# Architecture

`lite-paged-infer` is split into four layers: model weights and modules, Triton kernels, paged KV cache management, and continuous-batching scheduling with CUDA graphs and HTTP/SSE serving.

![lite-paged-infer Architecture](architecture.svg)

## 1. Model & Weight Management (`src/lite_paged_infer/model/`)

- **Safetensors loader (`hf_loader.py`)**: Streams weights from `.safetensors` via read-only CPU mmap and casts directly to the target device and dtype, avoiding temporary duplicate GPU buffers during load.
- **Core layers (`layers.py`, `llama.py`)**: Pre-norm Llama/Qwen2 decoder blocks with float32-accumulated `RMSNorm`, precomputed `RotaryEmbedding` tables cached in the activation dtype, Grouped-Query Attention, and SwiGLU.
- **Shared fused weight packing (`pack_fused_weights()`)**: Packs `q/k/v` and `gate/up` projections into contiguous matrices and aliases `nn.Parameter.data` to views of those buffers, avoiding duplicate weight storage while preserving standard HuggingFace `state_dict` keys.
- **Per-channel `W8A16` (`quantize_weights_int8()`)**: Quantizes linear projections and tied `embed_tokens`/`lm_head` to symmetric per-channel `int8` in 16K-row chunks (avoiding temporary FP32 VRAM spikes on large vocabularies) and frees the original FP16 weights.
- **Folded AWQ `W4A16` (`awq.py`, `quantize_weights_int4_awq()`)**: Collects per-channel MLP activation salience on disjoint calibration texts, runs an alpha-grid MSE search, and folds the resulting channel scales into `post_attention_layernorm.weight`, `gate/up_proj`, and `down_proj` before quantization so inference incurs no runtime scaling ops. MLP weights and optional tied `embed_tokens`/`lm_head` are packed as split-half coalesced 4-bit nibbles (`uint8`) with transposed `[G, N]` scales and mins (`group_size=32`).
- **Pre-folded Hadamard rotation (`prepare_hadamard_o_proj()`)**: Right-multiplies `o_proj` by $H_D$ offline (and before `W8A16` quantization when combined) so `kv_quant="int8_had"` avoids an inverse Hadamard matmul after attention.

## 2. Paged KV Cache & Prefix Cache (`src/lite_paged_infer/kv_cache/`)

- **`BlockAllocator` and `BlockManager`**:
  - Reference-counted physical block pool with `OrderedDict` LRU eviction and chained 128-bit `blake2b` block hashes for Automatic Prefix Caching (APC).
  - `prepare_next_decode_slot()` and `sync_prefix_hashes()` allow the engine to schedule step $t+1$ slots before step $t$ token IDs are synchronized back to the host.
  - `rollback_tokens()` rewinds sequence lengths and frees trailing blocks on speculative draft mismatch.
- **`PagedKVCachePool`**: Contiguous `[num_blocks + extra_blocks, block_size, num_kv_heads, head_dim]` tensors supporting `fp16`/`bf16`, per-head symmetric `int8`, and Hadamard-rotated `group_size=16` `int8_had`. One extra scratch block absorbs padded slots during CUDA graph replay.

## 3. Triton Kernels (`src/lite_paged_infer/kernels/`)

- **Linear & quantized GEMMs (`triton_w8a16.py`, `triton_w4a16.py`)**:
  - `evict_first` weight streaming for small-M decode projections across `FP16`, `W8A16`, and `W4A16`.
  - Deterministic two-stage Split-K kernels (`SK=2` on `o_proj`, `SK=4` on `down_proj`) whose Stage-2 reduction is fused directly into in-place residual addition and `RMSNorm` (`_splitk_s2_add_rmsnorm_kernel`), removing intermediate `[B, H]` HBM round-trips.
  - Two-stage fused LM-head + block-argmax kernels (`triton_lm_head_argmax`, `triton_w4a16_lm_head_argmax`) that compute greedy token IDs without materializing `[B, V]` logits in HBM.
  - Single-kernel `triton_w4a16_embedding` for CUDA-graph-compatible tied 4-bit embedding lookups.
- **Attention & elementwise ops (`triton_paged_attention.py`, `triton_fused_ops.py`, `triton_rmsnorm.py`)**:
  - Block-tiled `tl.dot` paged prefill attention supporting prefix cache offsets and `int8`/`int8_had` dequantization.
  - GQA-grouped `tl.dot` paged decode attention sharing KV loads across query heads within each KV group, with power-of-2 Split-K FlashDecoding (`splits in {1, 2, 4, 8, 16}`).
  - Fused QKV RoPE + optional Walsh-Hadamard rotation + paged KV scatter (`triton_fused_qkv_rope_and_kv_write`), in-place `Add+RMSNorm`, `SwiGLU`, and GPU-resident token patching (`triton_patch_next_input_ids`).

## 4. Scheduler, CUDA Graphs & Serving (`src/lite_paged_infer/engine/`, `src/lite_paged_infer/server/`)

- **Continuous batching (`scheduler.py`, `paged_engine.py`)**: Iteration-level scheduler supporting mixed prefill/decode batches, chunked prefill, KV-budget preemption, and prompt-lookup n-gram drafting (`speculative_draft_tokens > 0`).
- **Full & Piecewise CUDA graphs**:
  - Full decode graphs (`buckets [2..64]`) capture `forward_paged_argmax` directly for greedy batches and capture logits-returning sampling graphs lazily only when `temperature > 0`.
  - Piecewise graphs (`buckets [32..1536]`) share a single workspace across buckets, running head/mid/tail linear+norm segments in CUDA graphs around variable-length Triton paged attention.
- **Async decode overlap**: Double-buffered pinned host metadata (`[2, 5, bucket]`), non-blocking D2H argmax copies, and `triton_patch_next_input_ids` overlap CPU scheduling with GPU replay. When `ignore_eos=False` and a sequence hits EOS while step $t+1$ is already queued on GPU, `defer_free_ids` delays releasing its KV blocks until the in-flight CUDA event finishes.
- **OpenAI-compatible server (`openai_server.py`)**: Pure-stdlib `asyncio` HTTP/1.1 + SSE server exposing `/health`, `/v1/models`, `/v1/completions`, and `/v1/chat/completions` with online continuous batching, multi-character stop-string prefix holdback buffering, and client-disconnect KV reclamation.
