from lite_paged_infer.kernels.triton_fused_ops import (
    triton_fused_qkv_rope_and_kv_write,
    triton_patch_next_input_ids,
    triton_silu_and_mul,
)
from lite_paged_infer.kernels.triton_rmsnorm import (
    TRITON_AVAILABLE,
    triton_fused_add_rms_norm,
    triton_fused_add_rms_norm_inplace,
    triton_rms_norm,
)
from lite_paged_infer.kernels.triton_paged_attention import (
    choose_flash_decode_splits,
    triton_paged_decode_attention,
    triton_paged_prefill_attention,
)
from lite_paged_infer.kernels.triton_w4a16 import (
    dequantize_weight_int4_asym_coalesced,
    quantize_weight_int4_asym_coalesced,
    triton_w4a16_embedding,
    triton_w4a16_fused_gate_up_silu,
    triton_w4a16_linear,
    triton_w4a16_linear_add_rmsnorm,
    triton_w4a16_lm_head_argmax,
)
from lite_paged_infer.kernels.triton_w8a16 import (
    quantize_weight_int8_per_channel,
    triton_fp16_fused_gate_up_silu,
    triton_fp16_linear_add_rmsnorm,
    triton_fp16_linear_evict,
    triton_lm_head_argmax,
    triton_w8a16_fused_gate_up_silu,
    triton_w8a16_linear,
    triton_w8a16_linear_add_rmsnorm,
)

__all__ = [
    "TRITON_AVAILABLE",
    "triton_rms_norm",
    "triton_fused_add_rms_norm",
    "triton_fused_add_rms_norm_inplace",
    "triton_silu_and_mul",
    "triton_fused_qkv_rope_and_kv_write",
    "triton_patch_next_input_ids",
    "choose_flash_decode_splits",
    "triton_paged_prefill_attention",
    "triton_paged_decode_attention",
    "quantize_weight_int8_per_channel",
    "triton_w8a16_linear",
    "triton_w8a16_linear_add_rmsnorm",
    "triton_w8a16_fused_gate_up_silu",
    "triton_fp16_fused_gate_up_silu",
    "triton_fp16_linear_evict",
    "triton_fp16_linear_add_rmsnorm",
    "triton_lm_head_argmax",
    "quantize_weight_int4_asym_coalesced",
    "dequantize_weight_int4_asym_coalesced",
    "triton_w4a16_embedding",
    "triton_w4a16_linear",
    "triton_w4a16_linear_add_rmsnorm",
    "triton_w4a16_lm_head_argmax",
    "triton_w4a16_fused_gate_up_silu",
]
