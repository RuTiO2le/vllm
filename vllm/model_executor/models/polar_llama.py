# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inference-only Llama model with per-request PoLar programs."""

from torch import nn
from transformers import LlamaConfig

from vllm.config import VllmConfig
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.v1.attention.backend import AttentionType

from .llama import LlamaForCausalLM, LlamaMLP, LlamaModel
from .polar_qwen import (
    PolarAttentionBase,
    PolarDecoderLayerMixin,
    PolarModelMixin,
    attention_instances_for_layer,
    initialize_polar_causal_lm,
)
from .utils import extract_layer_index

_ARCHITECTURE = "PolarLlamaForCausalLM"


class PolarLlamaAttention(PolarAttentionBase):
    def __init__(
        self,
        config: LlamaConfig,
        instances: tuple[int, ...],
        vllm_config: VllmConfig,
        prefix: str = "",
        per_layer_sliding_window: int | None = None,
    ) -> None:
        attention_bias = getattr(config, "attention_bias", False) or getattr(
            config, "bias", False
        )
        o_proj_bias = attention_bias
        if hasattr(config, "qkv_bias"):
            attention_bias = config.qkv_bias
        attn_type = (
            AttentionType.DECODER
            if getattr(config, "is_causal", True)
            else AttentionType.ENCODER_ONLY
        )
        super().__init__(
            hidden_size=config.hidden_size,
            num_heads=config.num_attention_heads,
            num_kv_heads=getattr(
                config, "num_key_value_heads", config.num_attention_heads
            ),
            head_dim=(
                getattr(config, "head_dim", None)
                or config.hidden_size // config.num_attention_heads
            ),
            qkv_bias=attention_bias,
            o_proj_bias=o_proj_bias,
            rope_parameters=config.rope_parameters,
            max_position=getattr(config, "max_position_embeddings", 8192),
            instances=instances,
            depth=config.num_hidden_layers,
            cache_config=vllm_config.cache_config,
            quant_config=vllm_config.quant_config,
            prefix=prefix,
            attn_type=attn_type,
            dual_chunk_attention_config=None,
            per_layer_sliding_window=per_layer_sliding_window,
        )


class PolarLlamaDecoderLayer(PolarDecoderLayerMixin, nn.Module):
    def __init__(
        self,
        vllm_config: VllmConfig,
        prefix: str = "",
        config: LlamaConfig | None = None,
    ) -> None:
        super().__init__()
        config = config or vllm_config.model_config.hf_config
        self.hidden_size = config.hidden_size
        instances = attention_instances_for_layer(config, prefix, _ARCHITECTURE)

        per_layer_sliding_window = None
        if layer_types := getattr(config, "layer_types", None):
            layer_idx = extract_layer_index(prefix)
            if layer_types[layer_idx] == "sliding_attention":
                per_layer_sliding_window = config.sliding_window

        self.self_attn = PolarLlamaAttention(
            config=config,
            instances=instances,
            vllm_config=vllm_config,
            prefix=f"{prefix}.self_attn",
            per_layer_sliding_window=per_layer_sliding_window,
        )
        self.mlp = LlamaMLP(
            hidden_size=self.hidden_size,
            intermediate_size=config.intermediate_size,
            hidden_act=config.hidden_act,
            quant_config=vllm_config.quant_config,
            bias=getattr(config, "mlp_bias", False),
            prefix=f"{prefix}.mlp",
        )
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )


class PolarLlamaModel(PolarModelMixin, LlamaModel):
    hf_to_vllm_mapper = LlamaModel.hf_to_vllm_mapper
    polar_architecture = _ARCHITECTURE
    polar_decoder_layer_type = PolarLlamaDecoderLayer

    def _initialize_polar_backbone(
        self,
        *,
        vllm_config: VllmConfig,
        prefix: str,
    ) -> None:
        LlamaModel.__init__(
            self,
            vllm_config=vllm_config,
            prefix=prefix,
            layer_type=self.polar_decoder_layer_type,
        )


class PolarLlamaForCausalLM(LlamaForCausalLM):
    hf_to_vllm_mapper = PolarLlamaModel.hf_to_vllm_mapper

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        initialize_polar_causal_lm(
            self,
            vllm_config=vllm_config,
            prefix=prefix,
            model_type=PolarLlamaModel,
        )
