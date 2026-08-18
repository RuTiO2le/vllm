# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared PoLar execution support for decoder-only transformer models."""

from typing import Any

import torch
from torch import nn

from vllm.config import CacheConfig, VllmConfig
from vllm.distributed import get_pp_group, get_tensor_model_parallel_world_size
from vllm.forward_context import (
    get_forward_context,
    is_forward_context_available,
)
from vllm.logger import init_logger
from vllm.model_executor.layers.attention import Attention, EncoderOnlyAttention
from vllm.model_executor.layers.linear import QKVParallelLinear, RowParallelLinear
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
from vllm.sequence import IntermediateTensors
from vllm.v1.attention.backend import AttentionType
from vllm.v1.worker.polar import (
    LayerExecutionPlan,
    LayerExecutionWave,
)

from .utils import PPMissingLayer, extract_layer_index, maybe_prefix

logger = init_logger(__name__)

PolarSegmentation = tuple[int, ...]
PolarRepeatableSegments = tuple[int, ...]


def _get_polar_execution_plan(
    architecture: str,
) -> LayerExecutionPlan | None:
    if not is_forward_context_available():
        return None
    forward_context = get_forward_context()
    polar_plan = forward_context.layer_execution_plan
    if forward_context.polar_plan_expected and polar_plan is None:
        raise RuntimeError(
            f"{architecture} forward expected a PoLar layer execution plan, "
            "but ForwardContext.layer_execution_plan was None"
        )
    return polar_plan


def _segmentation_error(
    architecture: str,
    value: object,
    depth: int,
    reason: str,
) -> ValueError:
    return ValueError(
        f"{architecture} polar_segmentation "
        f"{value!r} is invalid for depth {depth}: {reason}"
    )


def validate_segmentation(
    segmentation: object,
    depth: int,
    architecture: str,
) -> PolarSegmentation:
    if not isinstance(segmentation, list):
        reason = (
            "polar_segmentation is required"
            if segmentation is None
            else "expected a list"
        )
        raise _segmentation_error(architecture, segmentation, depth, reason)

    normalized: list[int] = []
    for size in segmentation:
        if not isinstance(size, int) or isinstance(size, bool) or not 1 <= size <= 4:
            raise _segmentation_error(
                architecture,
                size,
                depth,
                "each segment size must be an integer from 1 to 4",
            )
        normalized.append(size)

    covered_depth = sum(normalized)
    if covered_depth != depth:
        raise _segmentation_error(
            architecture,
            segmentation,
            depth,
            f"segment sizes sum to {covered_depth}, expected {depth}",
        )
    return tuple(normalized)


def validate_repeatable_segments(
    repeatable_segments: object,
    segment_count: int,
    architecture: str,
) -> PolarRepeatableSegments:
    if repeatable_segments is None:
        return tuple(range(segment_count))
    if not isinstance(repeatable_segments, list):
        raise ValueError(
            f"{architecture} polar_repeatable_segments "
            f"{repeatable_segments!r} is invalid: expected a list of unique "
            f"segment indices from 0 to {segment_count - 1}"
        )

    normalized: list[int] = []
    for segment_idx in repeatable_segments:
        if (
            not isinstance(segment_idx, int)
            or isinstance(segment_idx, bool)
            or not 0 <= segment_idx < segment_count
        ):
            raise ValueError(
                f"{architecture} polar_repeatable_segments "
                f"{repeatable_segments!r} is invalid: segment index "
                f"{segment_idx!r} is outside 0 to {segment_count - 1}"
            )
        if segment_idx in normalized:
            raise ValueError(
                f"{architecture} polar_repeatable_segments "
                f"{repeatable_segments!r} is invalid: segment index "
                f"{segment_idx} is duplicated"
            )
        normalized.append(segment_idx)
    return tuple(normalized)


def segment_index_for_layer(
    layer_idx: int,
    segmentation: PolarSegmentation,
) -> int:
    end = 0
    for segment_idx, size in enumerate(segmentation):
        end += size
        if layer_idx < end:
            return segment_idx
    raise AssertionError(f"Layer {layer_idx} is outside polar_segmentation")


def build_wave_order(
    segmentation: PolarSegmentation,
    repeatable_segments: PolarRepeatableSegments,
) -> tuple[LayerExecutionWave, ...]:
    repeatable = frozenset(repeatable_segments)
    waves: list[LayerExecutionWave] = []
    start = 0
    for segment_idx, size in enumerate(segmentation):
        waves.append((start, size, 0))
        if segment_idx in repeatable:
            waves.append((start, size, 1))
        start += size
    return tuple(waves)


def attention_instances_for_layer(
    config: Any,
    prefix: str,
    architecture: str,
) -> tuple[int, ...]:
    del config, prefix, architecture
    return (0, 1)


class PolarAttentionBase(nn.Module):
    """Attention projections and execution-private cache instances."""

    def __init__(
        self,
        *,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        qkv_bias: bool,
        rope_parameters: dict[str, Any],
        max_position: int,
        instances: tuple[int, ...],
        depth: int,
        cache_config: CacheConfig | None,
        quant_config: QuantizationConfig | None,
        prefix: str,
        attn_type: str,
        dual_chunk_attention_config: dict[str, Any] | None,
        per_layer_sliding_window: int | None = None,
        o_proj_bias: bool = False,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        tp_size = get_tensor_model_parallel_world_size()
        self.total_num_heads = num_heads
        assert self.total_num_heads % tp_size == 0
        self.num_heads = self.total_num_heads // tp_size
        self.total_num_kv_heads = num_kv_heads
        if self.total_num_kv_heads >= tp_size:
            assert self.total_num_kv_heads % tp_size == 0
        else:
            assert tp_size % self.total_num_kv_heads == 0
        self.num_kv_heads = max(1, self.total_num_kv_heads // tp_size)
        self.head_dim = head_dim
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim**-0.5

        self.qkv_proj = QKVParallelLinear(
            hidden_size,
            self.head_dim,
            self.total_num_heads,
            self.total_num_kv_heads,
            bias=qkv_bias,
            quant_config=quant_config,
            prefix=f"{prefix}.qkv_proj",
        )
        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            hidden_size,
            bias=o_proj_bias,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )
        self.rotary_emb = get_rope(
            self.head_dim,
            max_position=max_position,
            rope_parameters=rope_parameters,
            dual_chunk_attention_config=dual_chunk_attention_config,
        )

        attn_cls = (
            EncoderOnlyAttention
            if attn_type == AttentionType.ENCODER_ONLY
            else Attention
        )
        self.attn: nn.Module | None = None
        self.repeat_attn: nn.Module | None = None
        layer_idx = extract_layer_index(prefix)
        for instance_idx in instances:
            virtual_layer_idx = layer_idx + instance_idx * depth
            virtual_prefix = prefix.replace(
                f"layers.{layer_idx}", f"layers.{virtual_layer_idx}", 1
            )
            attention = attn_cls(
                self.num_heads,
                self.head_dim,
                self.scaling,
                num_kv_heads=self.num_kv_heads,
                cache_config=cache_config,
                quant_config=quant_config,
                per_layer_sliding_window=per_layer_sliding_window,
                prefix=f"{virtual_prefix}.attn",
                attn_type=attn_type,
                **{
                    "layer_idx": virtual_layer_idx,
                    "dual_chunk_attention_config": dual_chunk_attention_config,
                }
                if dual_chunk_attention_config
                else {},
            )
            if instance_idx == 0:
                self.attn = attention
            else:
                self.repeat_attn = attention

    def _normalize_query_key(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return query, key

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        instance_idx: int,
    ) -> torch.Tensor:
        qkv, _ = self.qkv_proj(hidden_states)
        query, key, value = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        query, key = self._normalize_query_key(query, key)
        query, key = self.rotary_emb(positions, query, key)
        attention = self.attn if instance_idx == 0 else self.repeat_attn
        if attention is None:
            raise AssertionError(f"Attention instance {instance_idx} was not created")
        attn_output = attention(query, key, value)
        output, _ = self.o_proj(attn_output)
        return output


class PolarDecoderLayerMixin:
    """Shared decoder execution with a selected attention-cache instance."""

    input_layernorm: nn.Module
    self_attn: nn.Module
    post_attention_layernorm: nn.Module
    mlp: nn.Module

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        instance_idx: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)
        hidden_states = self.self_attn(positions, hidden_states, instance_idx)
        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        hidden_states = self.mlp(hidden_states)
        return hidden_states, residual


class PolarModelMixin:
    """Shared PoLar plan execution for decoder-only model scaffolds."""

    polar_architecture: str
    polar_decoder_layer_type: type[nn.Module]

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        config = vllm_config.model_config.hf_config.get_text_config()
        if not vllm_config.model_config.enforce_eager:
            raise ValueError(
                f"{self.polar_architecture} requires enforce_eager=True; pass "
                "enforce_eager=True or --enforce-eager when creating the engine"
            )
        if get_pp_group().world_size != 1:
            raise ValueError(
                f"{self.polar_architecture} does not support pipeline parallelism"
            )
        configured_segmentation = getattr(config, "polar_segmentation", None)
        if configured_segmentation is None:
            self.polar_segmentation = None
            self.polar_repeatable_segments = None
            self.polar_wave_order = None
        else:
            self.polar_segmentation = validate_segmentation(
                configured_segmentation,
                config.num_hidden_layers,
                self.polar_architecture,
            )
            self.polar_repeatable_segments = validate_repeatable_segments(
                getattr(config, "polar_repeatable_segments", None),
                len(self.polar_segmentation),
                self.polar_architecture,
            )
            self.polar_wave_order = build_wave_order(
                self.polar_segmentation, self.polar_repeatable_segments
            )
        self._initialize_polar_backbone(
            vllm_config=vllm_config,
            prefix=prefix,
        )
        attention_prefixes = [
            attention.layer_name
            for layer in self.layers
            for attention in (layer.self_attn.attn, layer.self_attn.repeat_attn)
            if attention is not None
        ]
        logger.info(
            "%s instantiated %d attention layers: %s",
            self.polar_architecture,
            len(attention_prefixes),
            attention_prefixes,
        )

    def _initialize_polar_backbone(
        self,
        *,
        vllm_config: VllmConfig,
        prefix: str,
    ) -> None:
        super().__init__(
            vllm_config=vllm_config,
            prefix=prefix,
            decoder_layer_type=self.polar_decoder_layer_type,
        )

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        if inputs_embeds is not None:
            hidden_states = inputs_embeds
        else:
            hidden_states = self.embed_input_ids(input_ids)
        residual = None

        aux_hidden_states = self._maybe_add_hidden_state([], 0, hidden_states, residual)
        polar_plan = _get_polar_execution_plan(self.polar_architecture)
        if polar_plan is None:
            for execution_idx, layer in enumerate(self.layers, start=1):
                hidden_states, residual = layer(positions, hidden_states, residual, 0)
                self._maybe_add_hidden_state(
                    aux_hidden_states, execution_idx, hidden_states, residual
                )
        else:
            hidden_states, residual = self._forward_polar_plan(
                positions,
                hidden_states,
                residual,
                polar_plan,
                aux_hidden_states,
            )

        hidden_states, _ = self.norm(hidden_states, residual)
        if aux_hidden_states:
            return hidden_states, aux_hidden_states
        return hidden_states

    def _forward_polar_plan(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        polar_plan: LayerExecutionPlan,
        aux_hidden_states: list[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        expected_waves = len(polar_plan.wave_order)
        plan_fields = (
            ("token masks", polar_plan.token_masks),
            ("participation flags", polar_plan.all_participate),
            ("empty flags", polar_plan.empty),
            ("mask IDs", polar_plan.wave_mask_ids),
        )
        for field_name, values in plan_fields:
            if len(values) != expected_waves:
                raise ValueError(
                    f"PoLar forward plan has an invalid number of {field_name}: "
                    f"got {len(values)}, expected {expected_waves}"
                )
        for start, size, instance_idx in polar_plan.wave_order:
            if (
                not 0 <= start < len(self.layers)
                or not 1 <= size <= 4
                or start + size > len(self.layers)
                or instance_idx not in (0, 1)
            ):
                raise ValueError(
                    "PoLar forward plan contains an invalid wave "
                    f"{(start, size, instance_idx)!r} for depth {len(self.layers)}"
                )
        if polar_plan.exec_mode == "masked":
            return self._forward_polar_masked(
                positions,
                hidden_states,
                residual,
                polar_plan,
                aux_hidden_states,
            )
        if polar_plan.exec_mode != "compact":
            raise ValueError(
                f"PoLar forward plan has invalid exec mode {polar_plan.exec_mode!r}"
            )
        if self.aux_hidden_state_layers:
            raise ValueError(
                "PoLar compact execution does not support auxiliary hidden states"
            )
        return self._forward_polar_compact(
            positions,
            hidden_states,
            residual,
            polar_plan,
            aux_hidden_states,
        )

    def _validate_token_mask(self, token_mask: torch.Tensor, num_tokens: int) -> None:
        if token_mask.dtype != torch.bool or token_mask.shape != (num_tokens,):
            raise ValueError(
                "PoLar forward plan token mask must be a bool tensor with "
                f"shape ({num_tokens},), got "
                f"dtype={token_mask.dtype} shape={tuple(token_mask.shape)}"
            )

    def _activate_polar_wave(
        self,
        polar_plan: LayerExecutionPlan,
        mask_id: int,
        layer_idx: int,
        instance_idx: int,
    ) -> None:
        context = get_forward_context()
        if not isinstance(context.attn_metadata, dict) or not isinstance(
            context.slot_mapping, dict
        ):
            raise RuntimeError("PoLar execution does not support microbatching")
        attention = (
            self.layers[layer_idx].self_attn.attn
            if instance_idx == 0
            else self.layers[layer_idx].self_attn.repeat_attn
        )
        if attention is None:
            raise AssertionError(f"Attention instance {instance_idx} was not created")
        layer_name = attention.layer_name
        metadata_by_layer = polar_plan.attn_metadata_by_id[mask_id]
        slot_mappings_by_layer = polar_plan.slot_mappings_by_id[mask_id]
        if (
            layer_name not in metadata_by_layer
            or layer_name not in slot_mappings_by_layer
        ):
            raise RuntimeError(
                "PoLar wave data is missing for attention layer "
                f"{layer_name!r}, mask {mask_id}"
            )
        context.attn_metadata[layer_name] = metadata_by_layer[layer_name]
        context.slot_mapping[layer_name] = slot_mappings_by_layer[layer_name]

    def _forward_polar_masked(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        polar_plan: LayerExecutionPlan,
        aux_hidden_states: list[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        execution_idx = 0
        for wave_idx, ((start, size, instance_idx), token_mask) in enumerate(
            zip(polar_plan.wave_order, polar_plan.token_masks, strict=True)
        ):
            self._validate_token_mask(token_mask, hidden_states.shape[0])
            if polar_plan.empty[wave_idx]:
                for _ in range(size):
                    execution_idx += 1
                    self._maybe_add_hidden_state(
                        aux_hidden_states, execution_idx, hidden_states, residual
                    )
                continue
            row_mask = token_mask.unsqueeze(-1)
            for layer_idx in range(start, start + size):
                self._activate_polar_wave(
                    polar_plan,
                    polar_plan.wave_mask_ids[wave_idx],
                    layer_idx,
                    instance_idx,
                )
                previous_hidden_states = hidden_states
                previous_residual = residual
                next_hidden_states, next_residual = self.layers[layer_idx](
                    positions, hidden_states, residual, instance_idx
                )
                if previous_residual is None:
                    hidden_states = torch.where(
                        row_mask,
                        next_hidden_states,
                        torch.zeros_like(previous_hidden_states),
                    )
                    residual = torch.where(
                        row_mask, next_residual, previous_hidden_states
                    )
                else:
                    hidden_states = torch.where(
                        row_mask, next_hidden_states, previous_hidden_states
                    )
                    residual = torch.where(row_mask, next_residual, previous_residual)
                execution_idx += 1
                self._maybe_add_hidden_state(
                    aux_hidden_states, execution_idx, hidden_states, residual
                )
        return hidden_states, residual

    def _gather_polar_rows(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        row_indices: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        compact_positions = positions.index_select(0, row_indices)
        compact_hidden_states = hidden_states.index_select(0, row_indices)
        compact_residual = (
            residual.index_select(0, row_indices) if residual is not None else None
        )
        return compact_positions, compact_hidden_states, compact_residual

    def _scatter_polar_rows(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        row_indices: torch.Tensor,
        compact_hidden_states: torch.Tensor,
        compact_residual: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            next_hidden_states = torch.zeros_like(hidden_states)
            next_residual = hidden_states.clone()
        else:
            next_hidden_states = hidden_states.clone()
            next_residual = residual.clone()
        next_hidden_states.index_copy_(0, row_indices, compact_hidden_states)
        next_residual.index_copy_(0, row_indices, compact_residual)
        return next_hidden_states, next_residual

    def _forward_polar_compact(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        polar_plan: LayerExecutionPlan,
        aux_hidden_states: list[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        execution_idx = 0
        for block in polar_plan.execution_blocks:
            mask_id = block.mask_id
            token_mask = polar_plan.token_masks_by_id[mask_id]
            self._validate_token_mask(token_mask, hidden_states.shape[0])
            if polar_plan.all_participate_by_id[mask_id]:
                for wave_idx in block.wave_indices:
                    start, size, instance_idx = polar_plan.wave_order[wave_idx]
                    for layer_idx in range(start, start + size):
                        self._activate_polar_wave(
                            polar_plan, mask_id, layer_idx, instance_idx
                        )
                        hidden_states, residual = self.layers[layer_idx](
                            positions, hidden_states, residual, instance_idx
                        )
                        execution_idx += 1
                        self._maybe_add_hidden_state(
                            aux_hidden_states,
                            execution_idx,
                            hidden_states,
                            residual,
                        )
                continue

            row_indices = polar_plan.token_indices_by_id[mask_id]
            compact_positions, compact_hidden_states, compact_residual = (
                self._gather_polar_rows(positions, hidden_states, residual, row_indices)
            )
            for wave_idx in block.wave_indices:
                start, size, instance_idx = polar_plan.wave_order[wave_idx]
                for layer_idx in range(start, start + size):
                    self._activate_polar_wave(
                        polar_plan, mask_id, layer_idx, instance_idx
                    )
                    compact_hidden_states, compact_residual = self.layers[layer_idx](
                        compact_positions,
                        compact_hidden_states,
                        compact_residual,
                        instance_idx,
                    )
                    execution_idx += 1
            assert compact_residual is not None
            hidden_states, residual = self._scatter_polar_rows(
                hidden_states,
                residual,
                row_indices,
                compact_hidden_states,
                compact_residual,
            )

        return hidden_states, residual


def initialize_polar_causal_lm(
    module: nn.Module,
    *,
    vllm_config: VllmConfig,
    prefix: str,
    model_type: type[nn.Module],
) -> None:
    nn.Module.__init__(module)
    config = vllm_config.model_config.hf_config.get_text_config()
    quant_config = vllm_config.quant_config

    module.config = config
    module.vllm_config = vllm_config
    module.quant_config = quant_config
    module.model = model_type(
        vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
    )

    if get_pp_group().is_last_rank:
        module.lm_head = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            quant_config=quant_config,
            prefix=maybe_prefix(prefix, "lm_head"),
        )
        if config.tie_word_embeddings:
            module.lm_head = module.lm_head.tie_weights(module.model.embed_tokens)
    else:
        module.lm_head = PPMissingLayer()

    module.logits_processor = LogitsProcessor(
        config.vocab_size,
        scale=getattr(config, "logit_scale", 1.0),
    )
    module.make_empty_intermediate_tensors = (
        module.model.make_empty_intermediate_tensors
    )
