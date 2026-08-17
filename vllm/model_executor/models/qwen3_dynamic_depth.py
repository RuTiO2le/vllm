# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inference-only Qwen3 model with per-request layer subsets."""

import torch
from torch import nn

from vllm.config import VllmConfig
from vllm.distributed import get_pp_group
from vllm.forward_context import (
    get_forward_context,
    is_forward_context_available,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
from vllm.sequence import IntermediateTensors
from vllm.v1.worker.dynamic_depth import LayerExecutionPlan

from .qwen3 import Qwen3ForCausalLM, Qwen3Model
from .utils import PPMissingLayer, maybe_prefix

_ARCHITECTURE = "Qwen3DynamicDepthForCausalLM"


class Qwen3DynamicDepthModel(Qwen3Model):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        if not vllm_config.model_config.enforce_eager:
            raise ValueError(
                f"{_ARCHITECTURE} requires enforce_eager=True; pass "
                "enforce_eager=True or --enforce-eager when creating the engine"
            )
        if get_pp_group().world_size != 1:
            raise ValueError(f"{_ARCHITECTURE} does not support pipeline parallelism")
        super().__init__(vllm_config=vllm_config, prefix=prefix)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        plan = (
            get_forward_context().layer_execution_plan
            if is_forward_context_available()
            else None
        )
        if plan is None:
            return super().forward(
                input_ids,
                positions,
                intermediate_tensors,
                inputs_embeds,
            )

        if inputs_embeds is not None:
            hidden_states = inputs_embeds
        else:
            hidden_states = self.embed_input_ids(input_ids)
        residual = None
        aux_hidden_states = self._maybe_add_hidden_state([], 0, hidden_states, residual)
        hidden_states, residual = self._forward_execution_plan(
            positions,
            hidden_states,
            residual,
            plan,
            aux_hidden_states,
        )
        hidden_states, _ = self.norm(hidden_states, residual)
        if aux_hidden_states:
            return hidden_states, aux_hidden_states
        return hidden_states

    def _forward_execution_plan(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        plan: LayerExecutionPlan,
        aux_hidden_states: list[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        expected_waves = len(plan.wave_order)
        if len(plan.wave_mask_ids) != expected_waves:
            raise ValueError(
                "Layer execution plan has an invalid number of mask IDs: "
                f"got {len(plan.wave_mask_ids)}, expected {expected_waves}"
            )
        for layer_idx in plan.wave_order:
            if not 0 <= layer_idx < len(self.layers):
                raise ValueError(
                    "Layer execution plan contains an invalid layer "
                    f"{layer_idx!r} for depth {len(self.layers)}"
                )
        if plan.exec_mode == "masked":
            return self._forward_masked(
                positions,
                hidden_states,
                residual,
                plan,
                aux_hidden_states,
            )
        if plan.exec_mode != "compact":
            raise ValueError(
                f"Layer execution plan has invalid exec mode {plan.exec_mode!r}"
            )
        if self.aux_hidden_state_layers:
            raise ValueError(
                "Dynamic-depth compact execution does not support auxiliary "
                "hidden states"
            )
        return self._forward_compact(
            positions,
            hidden_states,
            residual,
            plan,
            aux_hidden_states,
        )

    @staticmethod
    def _validate_token_mask(token_mask: torch.Tensor, num_tokens: int) -> None:
        if token_mask.dtype != torch.bool or token_mask.shape != (num_tokens,):
            raise ValueError(
                "Layer execution plan token mask must be a bool tensor with "
                f"shape ({num_tokens},), got "
                f"dtype={token_mask.dtype} shape={tuple(token_mask.shape)}"
            )

    def _activate_wave(
        self,
        plan: LayerExecutionPlan,
        mask_id: int,
        layer_idx: int,
    ) -> None:
        context = get_forward_context()
        if not isinstance(context.attn_metadata, dict) or not isinstance(
            context.slot_mapping, dict
        ):
            raise RuntimeError("Dynamic-depth execution does not support microbatching")
        attention = self.layers[layer_idx].self_attn.attn
        layer_name = attention.layer_name
        metadata_by_layer = plan.attn_metadata_by_id[mask_id]
        slot_mappings_by_layer = plan.slot_mappings_by_id[mask_id]
        if (
            layer_name not in metadata_by_layer
            or layer_name not in slot_mappings_by_layer
        ):
            raise RuntimeError(
                "Layer execution data is missing for attention layer "
                f"{layer_name!r}, mask {mask_id}"
            )
        context.attn_metadata[layer_name] = metadata_by_layer[layer_name]
        context.slot_mapping[layer_name] = slot_mappings_by_layer[layer_name]

    def _forward_masked(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        plan: LayerExecutionPlan,
        aux_hidden_states: list[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        for execution_idx, layer_idx in enumerate(plan.wave_order, start=1):
            mask_id = plan.wave_mask_ids[execution_idx - 1]
            token_mask = plan.token_masks_by_id[mask_id]
            self._validate_token_mask(token_mask, hidden_states.shape[0])
            if plan.empty_by_id[mask_id]:
                self._maybe_add_hidden_state(
                    aux_hidden_states,
                    execution_idx,
                    hidden_states,
                    residual,
                )
                continue
            row_mask = token_mask.unsqueeze(-1)
            self._activate_wave(plan, mask_id, layer_idx)
            previous_hidden_states = hidden_states
            previous_residual = residual
            next_hidden_states, next_residual = self.layers[layer_idx](
                positions, hidden_states, residual
            )
            if previous_residual is None:
                hidden_states = torch.where(
                    row_mask,
                    next_hidden_states,
                    torch.zeros_like(previous_hidden_states),
                )
                residual = torch.where(row_mask, next_residual, previous_hidden_states)
            else:
                hidden_states = torch.where(
                    row_mask, next_hidden_states, previous_hidden_states
                )
                residual = torch.where(row_mask, next_residual, previous_residual)
            self._maybe_add_hidden_state(
                aux_hidden_states,
                execution_idx,
                hidden_states,
                residual,
            )
        return hidden_states, residual

    @staticmethod
    def _gather_rows(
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

    @staticmethod
    def _scatter_rows(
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

    def _forward_compact(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        plan: LayerExecutionPlan,
        aux_hidden_states: list[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        execution_idx = 0
        for block in plan.execution_blocks:
            mask_id = block.mask_id
            token_mask = plan.token_masks_by_id[mask_id]
            self._validate_token_mask(token_mask, hidden_states.shape[0])
            if plan.all_participate_by_id[mask_id]:
                for wave_idx in block.wave_indices:
                    layer_idx = plan.wave_order[wave_idx]
                    self._activate_wave(plan, mask_id, layer_idx)
                    hidden_states, residual = self.layers[layer_idx](
                        positions, hidden_states, residual
                    )
                    execution_idx += 1
                    self._maybe_add_hidden_state(
                        aux_hidden_states,
                        execution_idx,
                        hidden_states,
                        residual,
                    )
                continue

            row_indices = plan.token_indices_by_id[mask_id]
            compact_positions, compact_hidden_states, compact_residual = (
                self._gather_rows(positions, hidden_states, residual, row_indices)
            )
            for wave_idx in block.wave_indices:
                layer_idx = plan.wave_order[wave_idx]
                self._activate_wave(plan, mask_id, layer_idx)
                compact_hidden_states, compact_residual = self.layers[layer_idx](
                    compact_positions,
                    compact_hidden_states,
                    compact_residual,
                )
                execution_idx += 1
            assert compact_residual is not None
            hidden_states, residual = self._scatter_rows(
                hidden_states,
                residual,
                row_indices,
                compact_hidden_states,
                compact_residual,
            )
        return hidden_states, residual


class Qwen3DynamicDepthForCausalLM(Qwen3ForCausalLM):
    hf_to_vllm_mapper = Qwen3DynamicDepthModel.hf_to_vllm_mapper

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        nn.Module.__init__(self)
        config = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config

        self.config = config
        self.vllm_config = vllm_config
        self.quant_config = quant_config
        self.model = Qwen3DynamicDepthModel(
            vllm_config=vllm_config,
            prefix=maybe_prefix(prefix, "model"),
        )

        if get_pp_group().is_last_rank:
            self.lm_head = ParallelLMHead(
                config.vocab_size,
                config.hidden_size,
                quant_config=quant_config,
                prefix=maybe_prefix(prefix, "lm_head"),
            )
            if config.tie_word_embeddings:
                self.lm_head = self.lm_head.tie_weights(self.model.embed_tokens)
        else:
            self.lm_head = PPMissingLayer()

        self.logits_processor = LogitsProcessor(config.vocab_size)
        self.make_empty_intermediate_tensors = (
            self.model.make_empty_intermediate_tensors
        )
