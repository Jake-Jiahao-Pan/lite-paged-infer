# Roadmap & Development Notes

## Implemented

- **Core model & KV cache**: Pre-norm Llama/Qwen2 decoder with HF `.safetensors` mmap loader, shared-storage fused QKV/GateUp packing, paged KV pool (`fp16`/`int8`/`int8_had`), LRU reference-counted block allocator, and rolling `blake2b` Automatic Prefix Caching.
- **Scheduling & execution**: Iteration-level continuous batching with chunked prefill, preemption/recomputation, prompt-lookup speculative drafting with KV slot rollback, full decode CUDA graphs (`[2..64]`), shared-workspace piecewise CUDA graphs (`[32..1536]`), and double-buffered async decode overlap with deferred EOS block release.
- **Triton kernels**:
  - Block-tiled `tl.dot` paged prefill and GQA-grouped `tl.dot` paged decode with power-of-2 Split-K FlashDecoding.
  - Fused QKV RoPE + Walsh-Hadamard rotation + paged KV write, in-place `Add+RMSNorm`, and `SwiGLU`.
  - Per-channel `W8A16` and folded AWQ `W4A16` (`group_size=32`, transposed `[G, N]` scales/mins) GEMMs, deterministic Split-K fused with in-place `Add+RMSNorm`, `evict_first` streaming decode, fused LM-head + block-argmax, and tied 4-bit embedding lookup.
- **Serving & verification**: Zero-dependency `asyncio` OpenAI-compatible HTTP/1.1 + SSE server (`lite-paged-serve`), GitHub Actions CI, HF logit/token parity scripts, external benchmarks against HuggingFace `transformers` and `vLLM 0.19.0`, and WikiText-2 quantization perplexity evaluation.

## Open Items

- Multi-GPU tensor parallelism (`all_reduce` integration inside piecewise/decode graph segments).
- FP8 (`e4m3fn`) weight and KV cache kernels on Hopper/Blackwell GPUs.
- Benchmarking larger checkpoints (`7B` / `32L+`) and comparing `W4A16` against Marlin / AWQ kernels at larger hidden dimensions.
- Multi-worker HTTP front-end and Prometheus metrics export for the OpenAI server.
