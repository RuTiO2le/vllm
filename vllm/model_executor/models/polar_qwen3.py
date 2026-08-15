# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inference-only Qwen3 model with per-request PoLar programs."""

import torch
from torch import nn
from transformers import Qwen3Config

from vllm.config import CacheConfig, VllmConfig
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.transformers_utils.config import set_default_rope_theta
from vllm.v1.attention.backend import AttentionType

from .polar_qwen import (
    PolarAttentionBase,
    PolarDecoderLayerMixin,
    PolarModelMixin,
    attention_instances_for_layer,
    initialize_polar_causal_lm,
)
from .qwen2 import Qwen2Model
from .qwen3 import Qwen3ForCausalLM, Qwen3MLP, Qwen3Model

_ARCHITECTURE = "PolarQwen3ForCausalLM"


class PolarQwen3Attention(PolarAttentionBase):
    """Qwen3 attention with per-head q/k RMSNorm before RoPE."""

    def __init__(
        self,
        config: Qwen3Config,
        instances: tuple[int, ...],
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        per_layer_sliding_window: int | None = None,
    ) -> None:
        attn_type = (
            AttentionType.DECODER
            if getattr(config, "is_causal", True)
            else AttentionType.ENCODER_ONLY
        )
        dual_chunk_attention_config = getattr(
            config, "dual_chunk_attention_config", None
        )
        super().__init__(
            hidden_size=config.hidden_size,
            num_heads=config.num_attention_heads,
            num_kv_heads=config.num_key_value_heads,
            head_dim=(
                getattr(config, "head_dim", None)
                or config.hidden_size // config.num_attention_heads
            ),
            qkv_bias=getattr(config, "attention_bias", False),
            rope_parameters=config.rope_parameters,
            max_position=config.max_position_embeddings,
            instances=instances,
            depth=config.num_hidden_layers,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=prefix,
            attn_type=attn_type,
            dual_chunk_attention_config=dual_chunk_attention_config,
            per_layer_sliding_window=per_layer_sliding_window,
        )
        self.q_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)

    def _normalize_query_key(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        query_by_head = query.view(
            *query.shape[:-1], query.shape[-1] // self.head_dim, self.head_dim
        )
        query = self.q_norm(query_by_head).view(query.shape)
        key_by_head = key.view(
            *key.shape[:-1], key.shape[-1] // self.head_dim, self.head_dim
        )
        key = self.k_norm(key_by_head).view(key.shape)
        return query, key


class PolarQwen3DecoderLayer(PolarDecoderLayerMixin, nn.Module):
    def __init__(
        self,
        config: Qwen3Config,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        per_layer_sliding_window: int | None = None,
    ) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        set_default_rope_theta(config, default_theta=1000000)
        instances = attention_instances_for_layer(config, prefix, _ARCHITECTURE)
        self.self_attn = PolarQwen3Attention(
            config=config,
            instances=instances,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=f"{prefix}.self_attn",
            per_layer_sliding_window=per_layer_sliding_window,
        )
        self.mlp = Qwen3MLP(
            hidden_size=self.hidden_size,
            intermediate_size=config.intermediate_size,
            hidden_act=config.hidden_act,
            quant_config=quant_config,
            prefix=f"{prefix}.mlp",
        )
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )


class PolarQwen3Model(PolarModelMixin, Qwen2Model):
    hf_to_vllm_mapper = Qwen3Model.hf_to_vllm_mapper
    polar_architecture = _ARCHITECTURE
    polar_decoder_layer_type = PolarQwen3DecoderLayer


class PolarQwen3ForCausalLM(Qwen3ForCausalLM):
    hf_to_vllm_mapper = PolarQwen3Model.hf_to_vllm_mapper

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        initialize_polar_causal_lm(
            self,
            vllm_config=vllm_config,
            prefix=prefix,
            model_type=PolarQwen3Model,
        )
