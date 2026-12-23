from __future__ import annotations

from typing import TYPE_CHECKING, Sequence

import torch
import torch.nn as nn

from lite_paged_infer.kernels import (
    TRITON_AVAILABLE,
    quantize_weight_int4_asym_coalesced,
    quantize_weight_int8_per_channel,
    triton_fused_add_rms_norm_inplace,
    triton_lm_head_argmax,
    triton_w4a16_embedding,
    triton_w4a16_linear,
    triton_w4a16_lm_head_argmax,
)
from lite_paged_infer.model.awq import calibrate_awq_mlp_scales
from lite_paged_infer.model.config import ModelConfig
from lite_paged_infer.model.layers import (
    CausalSelfAttention,
    RMSNorm,
    RotaryEmbedding,
    SwiGLU,
    _linear_op,
)

if TYPE_CHECKING:
    from lite_paged_infer.kv_cache.cache_pool import (
        PagedBatchMetadata,
        PagedKVCachePool,
        StaticKVCachePool,
    )


class DecoderBlock(nn.Module):
    """Pre-norm Transformer decoder block (RMSNorm -> GQA -> Residual -> RMSNorm -> SwiGLU)."""

    def __init__(self, config: ModelConfig, layer_idx: int) -> None:
        super().__init__()
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = CausalSelfAttention(config, layer_idx=layer_idx)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = SwiGLU(config.hidden_size, config.intermediate_size)

    def forward_dense(
        self,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor,
        rotary_emb: RotaryEmbedding,
        attention_mask: torch.Tensor | None = None,
        cos_sin: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.self_attn.forward_dense(
            self.input_layernorm(hidden_states),
            position_ids=position_ids,
            rotary_emb=rotary_emb,
            attention_mask=attention_mask,
            cos_sin=cos_sin,
        )
        hidden_states = residual + hidden_states
        hidden_states = hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))
        return hidden_states

    def forward_static_cache(
        self,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor,
        rotary_emb: RotaryEmbedding,
        static_pool: StaticKVCachePool,
        slot_indices: torch.Tensor,
        write_start: int,
        kv_valid_mask: torch.Tensor,
        cos_sin: tuple[torch.Tensor, torch.Tensor] | None = None,
        precomputed_attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.self_attn.forward_static_cache(
            self.input_layernorm(hidden_states),
            position_ids=position_ids,
            rotary_emb=rotary_emb,
            static_pool=static_pool,
            slot_indices=slot_indices,
            write_start=write_start,
            kv_valid_mask=kv_valid_mask,
            cos_sin=cos_sin,
            precomputed_attn_mask=precomputed_attn_mask,
        )
        hidden_states = residual + hidden_states
        hidden_states = hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))
        return hidden_states

    def forward_paged(
        self,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor,
        rotary_emb: RotaryEmbedding,
        paged_pool: PagedKVCachePool,
        batch_meta: PagedBatchMetadata,
        cos_sin: tuple[torch.Tensor, torch.Tensor] | None = None,
        residual: torch.Tensor | None = None,
        use_triton: bool = False,
        use_flash_decoding: bool = True,
        next_norm: tuple[torch.Tensor, float] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if use_triton and TRITON_AVAILABLE and hidden_states.is_cuda:
            if next_norm is not None:
                # Fused pipeline: `hidden_states` is pre-normed, `residual` holds the running stream.
                assert residual is not None
                mlp_in, residual = self.self_attn.forward_paged(
                    hidden_states,
                    position_ids=position_ids,
                    rotary_emb=rotary_emb,
                    paged_pool=paged_pool,
                    batch_meta=batch_meta,
                    cos_sin=cos_sin,
                    use_triton=True,
                    use_flash_decoding=use_flash_decoding,
                    add_norm=(
                        residual,
                        self.post_attention_layernorm.weight,
                        self.post_attention_layernorm.eps,
                    ),
                )
                return self.mlp.forward_with_add_norm(
                    mlp_in,
                    residual,
                    next_norm[0],
                    next_norm[1],
                    use_triton=True,
                )
            if residual is None:
                normed = self.input_layernorm(hidden_states, use_triton=True)
                residual = hidden_states
            else:
                normed, residual = triton_fused_add_rms_norm_inplace(
                    hidden_states,
                    residual,
                    self.input_layernorm.weight,
                    self.input_layernorm.eps,
                )
            mlp_in, residual = self.self_attn.forward_paged(
                normed,
                position_ids=position_ids,
                rotary_emb=rotary_emb,
                paged_pool=paged_pool,
                batch_meta=batch_meta,
                cos_sin=cos_sin,
                use_triton=True,
                use_flash_decoding=use_flash_decoding,
                add_norm=(
                    residual,
                    self.post_attention_layernorm.weight,
                    self.post_attention_layernorm.eps,
                ),
            )
            return self.mlp(mlp_in, use_triton=True), residual

        base = hidden_states if residual is None else (residual + hidden_states)
        attn_out = self.self_attn.forward_paged(
            self.input_layernorm(base),
            position_ids=position_ids,
            rotary_emb=rotary_emb,
            paged_pool=paged_pool,
            batch_meta=batch_meta,
            cos_sin=cos_sin,
            use_triton=False,
            use_flash_decoding=use_flash_decoding,
        )
        mid = base + attn_out
        return self.mlp(self.post_attention_layernorm(mid)), mid


class DecoderModel(nn.Module):
    """Stack of DecoderBlock layers with token embeddings and shared RoPE cache."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            [DecoderBlock(config, layer_idx=i) for i in range(config.num_hidden_layers)]
        )
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        assert config.head_dim is not None
        self.rotary_emb = RotaryEmbedding(
            head_dim=config.head_dim,
            max_position_embeddings=config.max_position_embeddings,
            base=config.rope_theta,
        )
        self._embed_w8: torch.Tensor | None = None
        self._embed_s: torch.Tensor | None = None
        self._embed_w4: torch.Tensor | None = None
        self._embed_w4_s: torch.Tensor | None = None
        self._embed_w4_m: torch.Tensor | None = None
        self._embed_w4_gs: int = 32
        self._embed_w4_tk: int = 128

    @property
    def activation_dtype(self) -> torch.dtype:
        return self.norm.weight.dtype

    def embed_tokens_lookup(self, input_ids: torch.Tensor) -> torch.Tensor:
        if (
            self._embed_w4 is not None
            and self._embed_w4_s is not None
            and self._embed_w4_m is not None
        ):
            return triton_w4a16_embedding(
                input_ids,
                self._embed_w4,
                self._embed_w4_s,
                self._embed_w4_m,
                group_size=self._embed_w4_gs,
                tile_k=self._embed_w4_tk,
            )
        if self._embed_w8 is not None and self._embed_s is not None:
            return self._embed_w8[input_ids].to(self._embed_s.dtype) * self._embed_s[
                input_ids
            ].unsqueeze(-1)
        return self.embed_tokens(input_ids)

    def forward_dense(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, seq_len = input_ids.shape
        if position_ids is None:
            position_ids = (
                torch.arange(seq_len, device=input_ids.device, dtype=torch.long)
                .unsqueeze(0)
                .expand(bsz, seq_len)
            )
        cos_sin = self.rotary_emb.get_cos_sin(position_ids)
        hidden_states = self.embed_tokens_lookup(input_ids)
        for layer in self.layers:
            hidden_states = layer.forward_dense(
                hidden_states,
                position_ids=position_ids,
                rotary_emb=self.rotary_emb,
                attention_mask=attention_mask,
                cos_sin=cos_sin,
            )
        return self.norm(hidden_states)

    def forward_static_cache(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        static_pool: StaticKVCachePool,
        slot_indices: torch.Tensor,
        write_start: int,
        kv_valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        q_len = input_ids.shape[1]
        total_kv_len = write_start + q_len
        cos_sin = self.rotary_emb.get_cos_sin(position_ids)
        valid_kv = kv_valid_mask[:, :total_kv_len]
        if q_len == 1:
            attn_mask = valid_kv[:, None, None, :]
        else:
            q_pos = torch.arange(write_start, total_kv_len, device=input_ids.device)[:, None]
            k_pos = torch.arange(total_kv_len, device=input_ids.device)[None, :]
            attn_mask = valid_kv[:, None, None, :] & (k_pos <= q_pos)[None, None, :, :]
        has_valid_key = attn_mask.any(dim=-1, keepdim=True)
        safe_mask = torch.where(has_valid_key, attn_mask, torch.ones_like(attn_mask))

        hidden_states = self.embed_tokens_lookup(input_ids)
        for layer in self.layers:
            hidden_states = layer.forward_static_cache(
                hidden_states,
                position_ids=position_ids,
                rotary_emb=self.rotary_emb,
                static_pool=static_pool,
                slot_indices=slot_indices,
                write_start=write_start,
                kv_valid_mask=kv_valid_mask,
                cos_sin=cos_sin,
                precomputed_attn_mask=safe_mask,
            )
        return self.norm(hidden_states)

    def forward_paged(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        paged_pool: PagedKVCachePool,
        batch_meta: PagedBatchMetadata,
        use_triton: bool = False,
        use_flash_decoding: bool = True,
    ) -> torch.Tensor:
        hidden_states = self.embed_tokens_lookup(input_ids)
        cos_sin = self.rotary_emb.get_cos_sin(
            position_ids,
            max_pos_hint=batch_meta.max_pos_hint,
            dtype=hidden_states.dtype,
        )
        if use_triton and TRITON_AVAILABLE and hidden_states.is_cuda:
            num_layers = len(self.layers)
            residual = hidden_states
            normed = self.layers[0].input_layernorm(hidden_states, use_triton=True)
            for idx, layer in enumerate(self.layers):
                next_norm = (
                    (
                        self.layers[idx + 1].input_layernorm.weight,
                        self.layers[idx + 1].input_layernorm.eps,
                    )
                    if idx + 1 < num_layers
                    else (self.norm.weight, self.norm.eps)
                )
                normed, residual = layer.forward_paged(
                    normed,
                    position_ids=position_ids,
                    rotary_emb=self.rotary_emb,
                    paged_pool=paged_pool,
                    batch_meta=batch_meta,
                    cos_sin=cos_sin,
                    residual=residual,
                    use_triton=True,
                    use_flash_decoding=use_flash_decoding,
                    next_norm=next_norm,
                )
            return normed

        if not use_triton:
            batch_meta.ensure_attention_masks(paged_pool.block_size)
        residual: torch.Tensor | None = None
        for layer in self.layers:
            hidden_states, residual = layer.forward_paged(
                hidden_states,
                position_ids=position_ids,
                rotary_emb=self.rotary_emb,
                paged_pool=paged_pool,
                batch_meta=batch_meta,
                cos_sin=cos_sin,
                residual=residual,
                use_triton=False,
                use_flash_decoding=use_flash_decoding,
            )
        assert residual is not None
        return self.norm(residual + hidden_states)

    def forward_piecewise_head(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        slot_mapping: torch.Tensor,
        paged_pool: PagedKVCachePool,
        max_pos_hint: int,
        out_q: torch.Tensor,
        out_residual: torch.Tensor,
        out_cos: torch.Tensor,
        out_sin: torch.Tensor,
    ) -> None:
        """Piecewise CUDA Graph head segment: Embed + RoPE + Layer-0 Norm + QKV/RoPE/KVWrite."""
        hidden = self.embed_tokens_lookup(input_ids)
        out_residual.copy_(hidden)
        cos, sin = self.rotary_emb.get_cos_sin(
            position_ids, max_pos_hint=max_pos_hint, dtype=hidden.dtype
        )
        out_cos.copy_(cos)
        out_sin.copy_(sin)
        layer0 = self.layers[0]
        normed = layer0.input_layernorm(out_residual, use_triton=True)
        layer0.self_attn.project_qkv_rope_write_triton(
            normed, out_cos, out_sin, paged_pool, slot_mapping, out_q=out_q
        )

    def forward_piecewise_mid(
        self,
        layer_idx: int,
        attn_out: torch.Tensor,
        residual: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        slot_mapping: torch.Tensor,
        paged_pool: PagedKVCachePool,
        out_q: torch.Tensor,
        had_folded: bool = False,
    ) -> None:
        """Piecewise CUDA Graph mid segment: Layer i post-attn + Layer i+1 pre-attn."""
        cur = self.layers[layer_idx]
        nxt = self.layers[layer_idx + 1]
        attn_proj = cur.self_attn.project_o(attn_out, use_had_folded=had_folded)
        mlp_in, _ = triton_fused_add_rms_norm_inplace(
            attn_proj,
            residual,
            cur.post_attention_layernorm.weight,
            cur.post_attention_layernorm.eps,
        )
        mlp_out = cur.mlp(mlp_in, use_triton=True)
        nxt_normed, _ = triton_fused_add_rms_norm_inplace(
            mlp_out,
            residual,
            nxt.input_layernorm.weight,
            nxt.input_layernorm.eps,
        )
        nxt.self_attn.project_qkv_rope_write_triton(
            nxt_normed, cos, sin, paged_pool, slot_mapping, out_q=out_q
        )

    def forward_piecewise_tail(
        self,
        attn_out: torch.Tensor,
        residual: torch.Tensor,
        out_hidden: torch.Tensor,
        had_folded: bool = False,
    ) -> None:
        """Piecewise CUDA Graph tail segment: Final layer post-attn + final RMSNorm."""
        last = self.layers[-1]
        attn_proj = last.self_attn.project_o(attn_out, use_had_folded=had_folded)
        mlp_in, _ = triton_fused_add_rms_norm_inplace(
            attn_proj,
            residual,
            last.post_attention_layernorm.weight,
            last.post_attention_layernorm.eps,
        )
        mlp_out = last.mlp(mlp_in, use_triton=True)
        final_normed, _ = triton_fused_add_rms_norm_inplace(
            mlp_out,
            residual,
            self.norm.weight,
            self.norm.eps,
        )
        out_hidden.copy_(final_normed)


class DecoderCausalLM(nn.Module):
    """Causal Language Model wrapper with tied/untied LM head and multi-backend execution."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.model = DecoderModel(config)
        self.weight_quant = "none"
        self._lm_head_w8: torch.Tensor | None = None
        self._lm_head_s: torch.Tensor | None = None
        self._lm_head_w4: torch.Tensor | None = None
        self._lm_head_w4_s: torch.Tensor | None = None
        self._lm_head_w4_m: torch.Tensor | None = None
        self._lm_head_w4_gs: int = 32
        self._lm_head_w4_tk: int = 128
        if config.tie_word_embeddings:
            self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False, device="meta")
            self.lm_head.weight = self.model.embed_tokens.weight
        else:
            self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

    def pack_fused_weights(self) -> None:
        """Pack QKV and Gate+Up projections into contiguous matrices for single-GEMM inference."""
        for layer in self.model.layers:
            layer.self_attn.pack_fused_weights()
            layer.mlp.pack_fused_weights()

    def prepare_hadamard_o_proj(self, enable: bool) -> None:
        """Pre-fold Walsh-Hadamard rotation into o_proj weights for zero-overhead INT8-Had."""
        for layer in self.model.layers:
            layer.self_attn.prepare_hadamard_o_proj(enable)

    def quantize_weights_int8(self) -> None:
        """Convert linear and LM head weights in-place to per-channel W8A16, freeing FP16 copies."""
        if self.weight_quant == "int8":
            return
        self.pack_fused_weights()
        for layer in self.model.layers:
            layer.self_attn.quantize_weights_int8()
            layer.mlp.quantize_weights_int8()

        assert self.lm_head.weight is not None
        tied = (
            self.config.tie_word_embeddings
            and self.lm_head.weight is self.model.embed_tokens.weight
        )
        self._lm_head_w8, self._lm_head_s = quantize_weight_int8_per_channel(self.lm_head.weight.data)
        self.lm_head.register_parameter("weight", None)
        if tied:
            self.model._embed_w8 = self._lm_head_w8
            self.model._embed_s = self._lm_head_s
            self.model.embed_tokens.register_parameter("weight", None)
        self.weight_quant = "int8"

    def quantize_weights_int4_awq(
        self,
        calibration_token_ids: Sequence[Sequence[int]] | None = None,
        group_size: int = 32,
        quantize_lm_head: bool = True,
    ) -> None:
        """Apply True-Folded AWQ W4A16 on MLP (+ optional tied LM head) and W8A16 on Attn."""
        if self.weight_quant == "int4_awq":
            return
        if self.weight_quant != "none":
            raise RuntimeError(
                f"Cannot convert model already quantized as {self.weight_quant!r} to 'int4_awq'"
            )

        awq_scales: list[tuple[torch.Tensor, torch.Tensor]] | None = None
        if calibration_token_ids:
            awq_scales = calibrate_awq_mlp_scales(
                self, calibration_token_ids=calibration_token_ids, group_size=group_size
            )

        for idx, layer in enumerate(self.model.layers):
            layer.self_attn.quantize_weights_int8()
            if awq_scales is not None:
                s_mlp, s_down = awq_scales[idx]
                ln_w = layer.post_attention_layernorm.weight
                ln_w.data.copy_((ln_w.data.to(torch.float32) / s_mlp).to(dtype=ln_w.dtype))
                layer.mlp.quantize_weights_int4_awq(
                    s_mlp=s_mlp, s_down=s_down, group_size=group_size
                )
            else:
                layer.mlp.quantize_weights_int4_awq(group_size=group_size)

        assert self.lm_head.weight is not None
        tied = (
            self.config.tie_word_embeddings
            and self.lm_head.weight is self.model.embed_tokens.weight
        )
        can_w4_lm = quantize_lm_head and (self.lm_head.weight.shape[1] % (2 * group_size) == 0)
        if can_w4_lm:
            (
                self._lm_head_w4,
                self._lm_head_w4_s,
                self._lm_head_w4_m,
                self._lm_head_w4_tk,
            ) = quantize_weight_int4_asym_coalesced(self.lm_head.weight.data, group_size=group_size)
            self._lm_head_w4_gs = group_size
            self.lm_head.register_parameter("weight", None)
            if tied:
                self.model._embed_w4 = self._lm_head_w4
                self.model._embed_w4_s = self._lm_head_w4_s
                self.model._embed_w4_m = self._lm_head_w4_m
                self.model._embed_w4_gs = group_size
                self.model._embed_w4_tk = self._lm_head_w4_tk
                self.model.embed_tokens.register_parameter("weight", None)
        else:
            self._lm_head_w8, self._lm_head_s = quantize_weight_int8_per_channel(
                self.lm_head.weight.data
            )
            self.lm_head.register_parameter("weight", None)
            if tied:
                self.model._embed_w8 = self._lm_head_w8
                self.model._embed_s = self._lm_head_s
                self.model.embed_tokens.register_parameter("weight", None)
        self.weight_quant = "int4_awq"

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if (
            self._lm_head_w4 is not None
            and self._lm_head_w4_s is not None
            and self._lm_head_w4_m is not None
        ):
            return triton_w4a16_linear(
                hidden_states,
                self._lm_head_w4,
                self._lm_head_w4_s,
                self._lm_head_w4_m,
                group_size=self._lm_head_w4_gs,
                tile_k=self._lm_head_w4_tk,
            )
        return _linear_op(hidden_states, self.lm_head.weight, None, self._lm_head_w8, self._lm_head_s)

    def compute_argmax(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if (
            self._lm_head_w4 is not None
            and self._lm_head_w4_s is not None
            and self._lm_head_w4_m is not None
        ):
            return triton_w4a16_lm_head_argmax(
                hidden_states,
                self._lm_head_w4,
                self._lm_head_w4_s,
                self._lm_head_w4_m,
                group_size=self._lm_head_w4_gs,
                tile_k=self._lm_head_w4_tk,
            )
        return triton_lm_head_argmax(
            hidden_states, self.lm_head.weight, self._lm_head_w8, self._lm_head_s
        )

    @torch.inference_mode()
    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        hidden = self.model.forward_dense(
            input_ids, position_ids=position_ids, attention_mask=attention_mask
        )
        return self.compute_logits(hidden)

    @torch.inference_mode()
    def forward_static_cache(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        static_pool: StaticKVCachePool,
        slot_indices: torch.Tensor,
        write_start: int,
        kv_valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        hidden = self.model.forward_static_cache(
            input_ids=input_ids,
            position_ids=position_ids,
            static_pool=static_pool,
            slot_indices=slot_indices,
            write_start=write_start,
            kv_valid_mask=kv_valid_mask,
        )
        return self.compute_logits(hidden[:, -1, :])

    @torch.inference_mode()
    def forward_paged(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        paged_pool: PagedKVCachePool,
        batch_meta: PagedBatchMetadata,
        use_triton: bool = False,
        use_flash_decoding: bool = True,
    ) -> torch.Tensor:
        """Run ragged forward pass and return logits ONLY for sampled token positions."""
        hidden = self.model.forward_paged(
            input_ids=input_ids,
            position_ids=position_ids,
            paged_pool=paged_pool,
            batch_meta=batch_meta,
            use_triton=use_triton,
            use_flash_decoding=use_flash_decoding,
        )
        if batch_meta.all_decode_sampled:
            return self.compute_logits(hidden)
        if batch_meta.sample_indices.numel() == 0:
            return hidden.new_empty((0, self.config.vocab_size))
        sampled_hidden = hidden[batch_meta.sample_indices]
        return self.compute_logits(sampled_hidden)

    @torch.inference_mode()
    def forward_paged_argmax(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        paged_pool: PagedKVCachePool,
        batch_meta: PagedBatchMetadata,
        use_triton: bool = False,
        use_flash_decoding: bool = True,
    ) -> torch.Tensor:
        """Run ragged forward pass and compute greedy token IDs without materializing [B, V] logits."""
        hidden = self.model.forward_paged(
            input_ids=input_ids,
            position_ids=position_ids,
            paged_pool=paged_pool,
            batch_meta=batch_meta,
            use_triton=use_triton,
            use_flash_decoding=use_flash_decoding,
        )
        if batch_meta.all_decode_sampled:
            return self.compute_argmax(hidden)
        if batch_meta.sample_indices.numel() == 0:
            return hidden.new_empty((0,), dtype=torch.long)
        return self.compute_argmax(hidden[batch_meta.sample_indices])

    @classmethod
    def from_random(
        cls,
        config: ModelConfig,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
        seed: int = 42,
    ) -> "DecoderCausalLM":
        """Create a deterministic randomly initialized model for benchmarks and unit tests."""
        gen = torch.Generator(device="cpu").manual_seed(seed)
        model = cls(config)
        with torch.no_grad():
            for name, param in model.named_parameters():
                if "norm.weight" in name or "layernorm.weight" in name:
                    param.fill_(1.0)
                elif name.endswith(".bias"):
                    param.zero_()
                else:
                    std = 0.02
                    vals = torch.randn(param.shape, generator=gen, dtype=torch.float32) * std
                    param.copy_(vals)
            if config.tie_word_embeddings:
                model.lm_head.weight = model.model.embed_tokens.weight
        return model.to(device=device, dtype=dtype).eval()
