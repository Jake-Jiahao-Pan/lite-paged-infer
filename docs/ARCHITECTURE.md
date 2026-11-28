# Architecture Overview

`lite-paged-infer` separates **Model Execution**, **KV Memory Management**, and **Iteration-Level Scheduling** into three cleanly decoupled subsystems, matching the design pattern of production serving engines like vLLM and Sarathi-Serve.

```mermaid
flowchart LR
    Q[Waiting Queue] --> S[ContinuousBatchScheduler]
    S -->|Admit / Chunk / Preempt| BM[BlockManager & Prefix Cache]
    BM -->|slot_mapping & block_tables| E[PagedLLMEngine]
    E -->|Packed Ragged Tokens| M[DecoderCausalLM]
    M <-->|Gather / Scatter KV| KVP[PagedKVCachePool]
    M -->|Sampled Logits| S
```

## 1. Pure PyTorch Decoder Core (`src/lite_paged_infer/model/`)
- **`RMSNorm`**: Float32 variance accumulation for numerical stability across `fp16`/`bf16`.
- **`RotaryEmbedding`**: Precomputed `(cos, sin)` tables indexed by arbitrary per-token `position_ids` (essential for ragged/varlen mixed batches and left-padded static baselines).
- **`CausalSelfAttention`**: Grouped-Query Attention (`num_attention_heads >= num_key_value_heads`) supporting both optional QKV bias (Qwen2 style) and bias-free (Llama style) projections.
- **`SwiGLU`**: Fused-style gated MLP (`down(silu(gate(x)) * up(x))`).

## 2. Paged KV Cache & Automatic Prefix Caching (`src/lite_paged_infer/kv_cache/`)
- **`BlockAllocator`**:
  - Maintains physical block IDs in an `OrderedDict` LRU free pool with per-block `ref_counts`.
  - When **Automatic Prefix Caching (APC)** is enabled, completed KV blocks are hashed via a rolling 128-bit `blake2b` chain `(parent_hash, token_ids_block)`.
  - Freed blocks with `ref_count == 0` remain searchable in `hash_to_block` until LRU-evicted for a new allocation, allowing zero-copy prefix reuse across independent requests.
- **`PagedKVCachePool`**:
  - Contiguous physical GPU slabs `[num_blocks, block_size, num_kv_heads, head_dim]` per Transformer layer.
  - Vectorized token scatter (`k_flat[slot_mapping] = k`) and zero-KV-copy GQA broadcast during batched decode.

## 3. Iteration-Level Continuous Batching (`src/lite_paged_infer/engine/`)
- **`ContinuousBatchScheduler`**:
  - **Phase 1 (Running)**: Schedules 1-token decode steps and chunked-prefill continuations; if free blocks run out, preempts the lowest-priority running sequence (freeing its blocks and placing it at the front of the waiting queue for deterministic recomputation).
  - **Phase 2 (Admission)**: Admits waiting requests up to `max_num_seqs` and `max_num_batched_tokens`, automatically skipping cached prefix blocks during prefill.
- **`StaticBatchLLMEngine` (Baseline)**:
  - Pre-allocates `[max_batch_size, max_model_len, num_kv_heads, head_dim]` buffers, left-pads prompts to the batch max length, and executes lockstep decode until the longest sequence finishes—faithfully reproducing static-batching memory fragmentation and head-of-line blocking.
