# Phase 3: Open-Source PR Sprint Guide (`vLLM` & `HuggingFace Transformers`)

Landing 1–2 merged PRs in `vllm-project/vllm` or `huggingface/transformers` turns *"built an inference engine"* into *"Upstream contributor to vLLM / Transformers"* on your CV and GitHub profile.

> **Important WSL2 Disk Note on This Machine**
> Your Windows `C:` drive currently has limited free space, whereas WSL2 `Ubuntu-22.04` (`/` or `~/opensource`) has **~910 GB free** plus `torch 2.10.0+cu128` and `triton 3.6.0` ready in `/root/miniconda3/envs/rvla312`. **Always clone `transformers` / `vllm` inside `~/opensource/` in WSL2 rather than on `C:`.**

---

## 1. Verified High-Fit Open Issues (Directly Aligned with What You Built)

All issues below were verified open on GitHub and directly exercise the KV-cache / scheduler / Triton concepts implemented in `lite-paged-infer`:

### Track A — Fast First PR (Pure CPU Python / PyTorch, 1–3 Days)
1. **`huggingface/transformers#51336`** — *Cache.get_recurrent_states_to_keep returns None after default activate_past_recording() and raises ValueError on empty DynamicCache*
   - Link: https://github.com/huggingface/transformers/issues/51336
   - **Why it fits**: Pure Python/PyTorch logic in `src/transformers/cache_utils.py` + `tests/utils/test_cache_utils.py`. Runs in seconds on CPU, zero multi-GPU cluster needed.
   - **Action plan**:
     1. Reproduce both failure modes (calling `get_recurrent_states_to_keep(layer_idx)` returning `None` after `activate_past_recording()`, and calling `get_recurrent_states_to_keep()` on an unpopulated `DynamicCache()` raising `ValueError`).
     2. Return safe integer `0` defaults when unconfigured or empty.
     3. Add regression unit tests in `tests/utils/test_cache_utils.py`.

2. **`huggingface/transformers#50470`** — *DynamicCache.batch_select_indices leaves Falcon-H1 convolution and recurrent states unchanged*
   - Link: https://github.com/huggingface/transformers/issues/50470
   - **Why it fits**: Pure tensor-indexing parity bug in `DynamicCache` state slicing; easy to reproduce with minimal dummy tensors on CPU.

### Track B — vLLM Engine & SM89 Ada Triton PRs (3–7 Days)
3. **`vllm-project/vllm#21948`** (`good first issue`) — *Add tests for all parallel sampling parameter combinations*
   - Link: https://github.com/vllm-project/vllm/issues/21948
   - **Why it fits**: Explicitly tagged `good first issue`; covers `n > 1` parallel sampling across `AsyncLLM.generate` and `LLMEngine.add_request() / step()` with `CUMULATIVE`, `DELTA`, and `FINAL_ONLY` output modes.

4. **`vllm-project/vllm#69199`** — *Triton fp32 -> FP8 (e4m3) casts round twice on SM89 (Ada): FP8 KV cache and NVFP4 emulation store values one e4m3 step off*
   - Link: https://github.com/vllm-project/vllm/issues/69199
   - **Why it fits**: Your laptop GPU (`RTX 4070 Laptop GPU`) is **SM89 (Ada Lovelace)** running **Triton 3.6** inside WSL2—you can inspect the generated PTX/SASS directly and verify the exact rounding behavior locally.

5. **`vllm-project/vllm#49250`** — *kv_load_failure_policy="recompute" gives wrong output when a KV connector rejects a synchronous load*
   - Link: https://github.com/vllm-project/vllm/issues/49250
   - **Why it fits**: Directly mirrors the preemption-and-recompute state invariant we verified in `tests/test_engines_e2e.py`.

---

## 2. Standard Contributor Workflow (WSL2)

```bash
# 1. Fork the target repo on GitHub first, then clone inside WSL2 (~910 GB free):
mkdir -p ~/opensource && cd ~/opensource
git clone https://github.com/<your-username>/transformers.git
cd transformers
git remote add upstream https://github.com/huggingface/transformers.git
git checkout -b fix/cache-recurrent-states-to-keep

# 2. Check out existing open PRs on the issue first so you do not duplicate active work.

# 3. Write a failing minimal test FIRST, apply the smallest clean fix, and run targeted tests:
pytest tests/utils/test_cache_utils.py -v

# 4. Run repo style/lint checks (ruff) before pushing:
ruff check src/transformers/cache_utils.py tests/utils/test_cache_utils.py
```

## 3. Checklist Before Opening Any PR
- Confirm no open PR already fixes the exact issue.
- Keep the diff tightly scoped to the issue (no unrelated formatting edits).
- Include the exact minimal reproduction script and test command output in your PR description.
- Once merged, add a **Selected Open-Source Contributions** section to your GitHub Profile README linking both `lite-paged-infer` and your merged PR(s).
