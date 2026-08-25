# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inference-only Qwen2 model with per-request PoLar programs.

Each layer owns two attention-cache instances so request programs can repeat
segments independently of engine-wide segmentation boundaries.
"""

import torch
from torch import nn
from transformers import Qwen2Config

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
from .qwen2 import Qwen2ForCausalLM, Qwen2MLP, Qwen2Model

_ARCHITECTURE = "PolarQwen2ForCausalLM"


class PolarQwen2Attention(PolarAttentionBase):
    def __init__(
        self,
        config: Qwen2Config,
        instances: tuple[int, ...],
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        self.qk_norm = getattr(config, "qk_norm", False)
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
            head_dim=config.hidden_size // config.num_attention_heads,
            qkv_bias=True,
            rope_parameters=config.rope_parameters,
            max_position=config.max_position_embeddings,
            instances=instances,
            depth=config.num_hidden_layers,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=prefix,
            attn_type=attn_type,
            dual_chunk_attention_config=dual_chunk_attention_config,
        )
        if self.qk_norm:
            self.q_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
            self.k_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)

    def _normalize_query_key(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.qk_norm:
            return query, key
        total_tokens = query.shape[0]
        query = self.q_norm(query.view(total_tokens, self.num_heads, self.head_dim))
        key = self.k_norm(key.view(total_tokens, self.num_kv_heads, self.head_dim))
        return query.view(total_tokens, self.q_size), key.view(
            total_tokens, self.kv_size
        )


class PolarQwen2DecoderLayer(PolarDecoderLayerMixin, nn.Module):
    def __init__(
        self,
        config: Qwen2Config,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        set_default_rope_theta(config, default_theta=1000000)
        instances = attention_instances_for_layer(config, prefix, _ARCHITECTURE)
        self.self_attn = PolarQwen2Attention(
            config=config,
            instances=instances,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=f"{prefix}.self_attn",
        )
        self.mlp = Qwen2MLP(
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


class PolarQwen2Model(PolarModelMixin, Qwen2Model):
    polar_architecture = _ARCHITECTURE
    polar_decoder_layer_type = PolarQwen2DecoderLayer


class PolarQwen2ForCausalLM(Qwen2ForCausalLM):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        initialize_polar_causal_lm(
            self,
            vllm_config=vllm_config,
            prefix=prefix,
            model_type=PolarQwen2Model,
        )
