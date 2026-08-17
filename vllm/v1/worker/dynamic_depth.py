# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Runtime support for per-request layer subsets."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypeAlias

import numpy as np
import torch

import vllm.envs as envs
from vllm.config import VllmConfig
from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.attention.backends.utils import PAD_SLOT_ID

if TYPE_CHECKING:
    from vllm.sampling_params import SamplingParams
    from vllm.v1.worker.gpu_input_batch import InputBatch

__all__ = (
    "DynamicDepthRuntime",
    "LayerExecutionPlan",
    "LayerExecutionWave",
    "combine_cache_salt",
    "get_cache_salt",
    "validate_request_active_layers",
)

LayerExecutionWave: TypeAlias = int

_DYNAMIC_DEPTH_ARCHITECTURE = "Qwen3DynamicDepthForCausalLM"


@dataclass(frozen=True)
class LayerExecutionBlock:
    """Consecutive non-empty waves sharing one participation mask."""

    wave_indices: tuple[int, ...]
    mask_id: int


@dataclass(frozen=True)
class LayerExecutionPlan:
    """Ascending layer order and request-dependent token participation."""

    wave_order: tuple[LayerExecutionWave, ...]
    token_masks_by_id: tuple[torch.Tensor, ...]
    token_indices_by_id: tuple[torch.Tensor, ...]
    request_indices_by_id: tuple[torch.Tensor, ...]
    request_indices_cpu_by_id: tuple[torch.Tensor, ...]
    wave_mask_ids: tuple[int, ...]
    empty_by_id: tuple[bool, ...]
    all_participate_by_id: tuple[bool, ...]
    execution_blocks: tuple[LayerExecutionBlock, ...]
    exec_mode: str
    attn_metadata_by_id: tuple[dict[str, Any], ...]
    slot_mappings_by_id: tuple[dict[str, torch.Tensor], ...]
    compact_metadata_cache: dict[tuple[int, int], Any]


def _has_dynamic_depth_architecture(model_config: Any) -> bool:
    config = model_config.hf_config.get_text_config()
    architectures = getattr(config, "architectures", None)
    return isinstance(architectures, (list, tuple)) and (
        _DYNAMIC_DEPTH_ARCHITECTURE in architectures
    )


def _active_layers_error(req_id: str, value: Any, depth: int) -> ValueError:
    return ValueError(
        f"Request {req_id!r} has invalid active_layers {value!r}; expected a "
        f"non-empty list of ascending, unique layer indices in range(0, {depth})"
    )


def _validate_active_layers(
    req_id: str,
    active_layers: Any,
    depth: int,
) -> tuple[int, ...]:
    if not isinstance(active_layers, list) or not active_layers:
        raise _active_layers_error(req_id, active_layers, depth)

    previous = -1
    for layer_idx in active_layers:
        if (
            not isinstance(layer_idx, int)
            or isinstance(layer_idx, bool)
            or not 0 <= layer_idx < depth
            or layer_idx <= previous
        ):
            raise _active_layers_error(req_id, active_layers, depth)
        previous = layer_idx
    return tuple(active_layers)


def validate_request_active_layers(
    runtime: DynamicDepthRuntime | None,
    request: Any,
) -> tuple[int, ...] | None:
    """Validate and normalize one request's optional layer subset."""
    if not request.active_layers_provided:
        return None
    if runtime is None:
        raise ValueError(
            f"Request {request.req_id!r} has active_layers "
            f"{request.active_layers!r}, but the model architecture is not "
            f"{_DYNAMIC_DEPTH_ARCHITECTURE}"
        )
    return _validate_active_layers(
        request.req_id,
        request.active_layers,
        runtime.depth,
    )


def combine_cache_salt(
    cache_salt: str | None,
    active_layers: Sequence[int],
) -> str:
    """Combine a user cache salt with the effective layer subset."""
    serialized_layers = json.dumps(list(active_layers), separators=(",", ":")).encode()
    layers_digest = hashlib.sha256(
        b"dynamic-depth-v1\0" + serialized_layers
    ).hexdigest()
    return json.dumps(
        [cache_salt, f"dynamic-depth-v1:{layers_digest}"],
        separators=(",", ":"),
    )


def get_cache_salt(
    model_config: Any,
    cache_salt: str | None,
    sampling_params: SamplingParams | None,
) -> str | None:
    """Return a cache salt isolated by the request's effective layer subset."""
    if sampling_params is None or not _has_dynamic_depth_architecture(model_config):
        return cache_salt

    config = model_config.hf_config.get_text_config()
    extra_args = sampling_params.extra_args
    active_layers = (
        extra_args["active_layers"]
        if extra_args is not None and "active_layers" in extra_args
        else list(range(config.num_hidden_layers))
    )
    if not isinstance(active_layers, list):
        return cache_salt
    try:
        return combine_cache_salt(cache_salt, active_layers)
    except (TypeError, ValueError):
        return cache_salt


def _subset_optional_tensor(
    value: torch.Tensor | np.ndarray | None,
    req_indices: torch.Tensor,
    req_indices_cpu: torch.Tensor,
) -> torch.Tensor | np.ndarray | None:
    if value is None:
        return None
    if isinstance(value, np.ndarray):
        return value[req_indices_cpu.numpy()]
    indices = req_indices if value.device.type != "cpu" else req_indices_cpu
    return value.index_select(0, indices)


def _build_compact_common_attn_metadata(
    plan: LayerExecutionPlan,
    common_attn_metadata: CommonAttentionMetadata,
    mask_id: int,
    num_reqs: int,
    reorder_batch_threshold: int | None,
    num_computed_tokens: np.ndarray,
    num_prompt_tokens: np.ndarray,
) -> CommonAttentionMetadata:
    req_indices = plan.request_indices_by_id[mask_id]
    req_indices_cpu = plan.request_indices_cpu_by_id[mask_id]
    req_indices_np = req_indices_cpu.numpy()
    assert np.all(req_indices_np[1:] > req_indices_np[:-1]), (
        "Dynamic-depth compaction must retain request order"
    )

    query_lens_cpu = (
        common_attn_metadata.query_start_loc_cpu[1 : num_reqs + 1]
        - common_attn_metadata.query_start_loc_cpu[:num_reqs]
    )
    selected_query_lens_cpu = query_lens_cpu.index_select(0, req_indices_cpu)
    compact_query_start_loc_cpu = torch.empty(
        (req_indices_cpu.numel() + 1,),
        dtype=common_attn_metadata.query_start_loc_cpu.dtype,
        device="cpu",
    )
    compact_query_start_loc_cpu[0] = 0
    torch.cumsum(
        selected_query_lens_cpu,
        dim=0,
        out=compact_query_start_loc_cpu[1:],
    )
    selected_query_lens = (
        common_attn_metadata.query_start_loc[1 : num_reqs + 1]
        - common_attn_metadata.query_start_loc[:num_reqs]
    ).index_select(0, req_indices)
    compact_query_start_loc = torch.empty(
        (req_indices.numel() + 1,),
        dtype=common_attn_metadata.query_start_loc.dtype,
        device=common_attn_metadata.query_start_loc.device,
    )
    compact_query_start_loc[0] = 0
    torch.cumsum(
        selected_query_lens,
        dim=0,
        out=compact_query_start_loc[1:],
    )

    if reorder_batch_threshold is not None:
        computed = num_computed_tokens[:num_reqs]
        prompt = num_prompt_tokens[:num_reqs]
        query_lens_np = query_lens_cpu.numpy()
        has_context = computed > 0
        below_threshold = query_lens_np <= reorder_batch_threshold
        done_prefilling = computed >= prompt
        regions = np.zeros(num_reqs, dtype=np.int8)
        regions[has_context & below_threshold & ~done_prefilling] = 1
        regions[has_context & ~below_threshold] = 2
        regions[~has_context] = 3
        selected_regions = regions[req_indices_np]
        assert np.all(selected_regions[1:] >= selected_regions[:-1]), (
            "Dynamic-depth compaction did not retain decode-before-prefill order"
        )

    token_mask = plan.token_masks_by_id[mask_id]
    compact_num_tokens = int(compact_query_start_loc_cpu[-1])
    max_query_len = int(selected_query_lens_cpu.max())
    mm_req_doc_ranges = common_attn_metadata.mm_req_doc_ranges
    if mm_req_doc_ranges is not None:
        mm_req_doc_ranges = {
            compact_idx: mm_req_doc_ranges.get(int(req_idx), [])
            for compact_idx, req_idx in enumerate(req_indices_np)
        }

    return common_attn_metadata.replace(
        query_start_loc=compact_query_start_loc,
        query_start_loc_cpu=compact_query_start_loc_cpu,
        seq_lens=common_attn_metadata.seq_lens.index_select(0, req_indices),
        _seq_lens_cpu=_subset_optional_tensor(
            common_attn_metadata._seq_lens_cpu,
            req_indices,
            req_indices_cpu,
        ),
        _num_computed_tokens_cpu=_subset_optional_tensor(
            common_attn_metadata._num_computed_tokens_cpu,
            req_indices,
            req_indices_cpu,
        ),
        seq_lens_cpu_upper_bound=_subset_optional_tensor(
            common_attn_metadata.seq_lens_cpu_upper_bound,
            req_indices,
            req_indices_cpu,
        ),
        replayssm_decode_base_cpu=_subset_optional_tensor(
            common_attn_metadata.replayssm_decode_base_cpu,
            req_indices,
            req_indices_cpu,
        ),
        num_reqs=req_indices.numel(),
        num_actual_tokens=compact_num_tokens,
        max_query_len=max_query_len,
        block_table_tensor=common_attn_metadata.block_table_tensor.index_select(
            0, req_indices
        ),
        slot_mapping=common_attn_metadata.slot_mapping[token_mask],
        causal=(
            common_attn_metadata.causal.index_select(0, req_indices)
            if isinstance(common_attn_metadata.causal, torch.Tensor)
            else common_attn_metadata.causal
        ),
        encoder_seq_lens=_subset_optional_tensor(
            common_attn_metadata.encoder_seq_lens,
            req_indices,
            req_indices_cpu,
        ),
        encoder_seq_lens_cpu=_subset_optional_tensor(
            common_attn_metadata.encoder_seq_lens_cpu,
            req_indices,
            req_indices_cpu,
        ),
        dcp_local_seq_lens=_subset_optional_tensor(
            common_attn_metadata.dcp_local_seq_lens,
            req_indices,
            req_indices_cpu,
        ),
        dcp_local_seq_lens_cpu=_subset_optional_tensor(
            common_attn_metadata.dcp_local_seq_lens_cpu,
            req_indices,
            req_indices_cpu,
        ),
        positions=(
            common_attn_metadata.positions[token_mask]
            if common_attn_metadata.positions is not None
            else None
        ),
        is_prefilling=_subset_optional_tensor(
            common_attn_metadata.is_prefilling,
            req_indices,
            req_indices_cpu,
        ),
        mm_req_doc_ranges=mm_req_doc_ranges,
        rswa_prefix_lens=_subset_optional_tensor(
            common_attn_metadata.rswa_prefix_lens,
            req_indices,
            req_indices_cpu,
        ),
        _num_computed_tokens_cache=None,
        _token_to_req_indices_cache=None,
    )


class DynamicDepthRuntime:
    """Validated model depth and reusable per-step participation state."""

    def __init__(
        self,
        *,
        depth: int,
        exec_mode: str,
        device: torch.device,
    ) -> None:
        self.depth = depth
        self.all_layers = tuple(range(depth))
        self.exec_mode = exec_mode
        self.device = device
        self._participation_cache_key: Any | None = None
        self._participation_cache: torch.Tensor | None = None
        self._request_indices_cache: tuple[torch.Tensor, ...] | None = None
        self._request_indices_cpu_cache: tuple[torch.Tensor, ...] | None = None

    @classmethod
    def from_config(
        cls,
        vllm_config: VllmConfig,
        device: torch.device,
    ) -> DynamicDepthRuntime | None:
        """Create a runtime for the dynamic-depth architecture."""
        model_config = vllm_config.model_config
        if not _has_dynamic_depth_architecture(model_config):
            return None
        config = model_config.hf_config.get_text_config()
        return cls(
            depth=config.num_hidden_layers,
            exec_mode=envs.VLLM_DYNAMIC_DEPTH_EXEC_MODE,
            device=device,
        )

    def validate_cached_active_layers(
        self,
        req_id: str,
        active_layers: tuple[int, ...] | None,
    ) -> tuple[int, ...] | None:
        """Revalidate a retained subset before a preempted request resumes."""
        if active_layers is None:
            return None
        return _validate_active_layers(req_id, list(active_layers), self.depth)

    def validate_step(
        self,
        plan: LayerExecutionPlan | None,
        ubatch_slices: Any,
        attention_groups: Iterable[Any],
    ) -> None:
        """Reject unsupported compact execution combinations."""
        if plan is None or plan.exec_mode != "compact" or ubatch_slices is None:
            return
        backend_names = sorted({group.backend.__name__ for group in attention_groups})
        raise RuntimeError(
            "Dynamic-depth compact attention metadata does not support "
            f"microbatching; backends={backend_names}, wave=all"
        )

    def build_plan(
        self,
        input_batch: InputBatch,
        query_start_loc: Any,
        num_tokens_padded: int,
        num_tokens_unpadded: int,
    ) -> LayerExecutionPlan | None:
        """Build layer participation masks for one model step."""
        num_reqs = input_batch.num_reqs
        if num_reqs == 0:
            return None

        active_layers = tuple(
            layers if layers is not None else self.all_layers
            for layers in input_batch.active_layers[:num_reqs]
        )
        if all(layers == self.all_layers for layers in active_layers):
            return None

        participation_cpu: np.ndarray | None = None
        if active_layers != self._participation_cache_key:
            participation_cpu = np.zeros((num_reqs, self.depth), dtype=np.bool_)
            for req_idx, layers in enumerate(active_layers):
                participation_cpu[req_idx, list(layers)] = True

        if active_layers != self._participation_cache_key:
            assert participation_cpu is not None
            participation = torch.from_numpy(participation_cpu).to(self.device)
            request_indices_cpu = tuple(
                torch.from_numpy(np.flatnonzero(participation_cpu[:, layer_idx]))
                for layer_idx in self.all_layers
            )
            request_indices = tuple(
                participation[:, layer_idx].nonzero(as_tuple=True)[0]
                for layer_idx in self.all_layers
            )
            self._participation_cache_key = active_layers
            self._participation_cache = participation
            self._request_indices_cache = request_indices
            self._request_indices_cpu_cache = request_indices_cpu
        else:
            assert self._participation_cache is not None
            assert self._request_indices_cache is not None
            assert self._request_indices_cpu_cache is not None
            participation = self._participation_cache
            request_indices = self._request_indices_cache
            request_indices_cpu = self._request_indices_cpu_cache

        token_indices = torch.arange(num_tokens_padded, device=self.device)
        query_ends = query_start_loc.gpu[1 : num_reqs + 1]
        token_req_indices = torch.searchsorted(query_ends, token_indices, right=True)
        valid_tokens = (token_req_indices < num_reqs) & (
            token_indices < num_tokens_unpadded
        )
        safe_req_indices = token_req_indices.clamp(max=num_reqs - 1)
        mask_ids_by_request_indices: dict[tuple[int, ...], int] = {}
        wave_mask_ids_list: list[int] = []
        representative_waves: list[int] = []
        for wave_idx, indices_cpu in enumerate(request_indices_cpu):
            mask_key = tuple(indices_cpu.tolist())
            mask_id = mask_ids_by_request_indices.get(mask_key)
            if mask_id is None:
                mask_id = len(representative_waves)
                mask_ids_by_request_indices[mask_key] = mask_id
                representative_waves.append(wave_idx)
            wave_mask_ids_list.append(mask_id)

        wave_mask_ids = tuple(wave_mask_ids_list)
        request_indices_by_id = tuple(
            request_indices[wave_idx] for wave_idx in representative_waves
        )
        request_indices_cpu_by_id = tuple(
            request_indices_cpu[wave_idx] for wave_idx in representative_waves
        )
        query_lens_cpu = (
            query_start_loc.cpu[1 : num_reqs + 1] - query_start_loc.cpu[:num_reqs]
        )
        empty_by_id = tuple(
            int(query_lens_cpu.index_select(0, indices_cpu).sum()) == 0
            for indices_cpu in request_indices_cpu_by_id
        )
        all_participate_by_id = tuple(
            indices.numel() == num_reqs for indices in request_indices_cpu_by_id
        )
        token_masks_by_id_list: list[torch.Tensor] = []
        for mask_id, wave_idx in enumerate(representative_waves):
            if empty_by_id[mask_id]:
                token_mask = torch.zeros_like(valid_tokens)
            elif all_participate_by_id[mask_id]:
                token_mask = valid_tokens
            else:
                token_mask = participation[safe_req_indices, wave_idx] & valid_tokens
            token_masks_by_id_list.append(token_mask)
        token_masks_by_id = tuple(token_masks_by_id_list)
        token_indices_by_id = tuple(
            token_mask.nonzero(as_tuple=True)[0]
            if not empty_by_id[mask_id] and not all_participate_by_id[mask_id]
            else torch.empty(0, dtype=torch.long, device=self.device)
            for mask_id, token_mask in enumerate(token_masks_by_id)
        )

        block_waves: list[list[int]] = []
        block_mask_ids: list[int] = []
        for wave_idx, mask_id in enumerate(wave_mask_ids):
            if empty_by_id[mask_id]:
                continue
            if block_mask_ids and block_mask_ids[-1] == mask_id:
                block_waves[-1].append(wave_idx)
            else:
                block_waves.append([wave_idx])
                block_mask_ids.append(mask_id)
        execution_blocks = tuple(
            LayerExecutionBlock(tuple(wave_indices), mask_id)
            for wave_indices, mask_id in zip(block_waves, block_mask_ids, strict=True)
        )

        return LayerExecutionPlan(
            wave_order=self.all_layers,
            token_masks_by_id=token_masks_by_id,
            token_indices_by_id=token_indices_by_id,
            request_indices_by_id=request_indices_by_id,
            request_indices_cpu_by_id=request_indices_cpu_by_id,
            wave_mask_ids=wave_mask_ids,
            empty_by_id=empty_by_id,
            all_participate_by_id=all_participate_by_id,
            execution_blocks=execution_blocks,
            exec_mode=self.exec_mode,
            attn_metadata_by_id=tuple({} for _ in token_masks_by_id),
            slot_mappings_by_id=tuple({} for _ in token_masks_by_id),
            compact_metadata_cache={},
        )

    def mask_slot_mappings(
        self,
        plan: LayerExecutionPlan,
        slot_mapping: torch.Tensor,
        layer_names: Sequence[str],
    ) -> None:
        """Populate the plan's per-mask slot mappings for a cache group."""
        if plan.exec_mode == "compact":
            slot_mappings_by_mask_id = tuple(
                slot_mapping
                if plan.empty_by_id[mask_id] or plan.all_participate_by_id[mask_id]
                else slot_mapping.index_select(0, plan.token_indices_by_id[mask_id])
                for mask_id in range(len(plan.token_masks_by_id))
            )
        else:
            slot_mappings_by_mask_id = tuple(
                torch.where(token_mask, slot_mapping, PAD_SLOT_ID)
                for token_mask in plan.token_masks_by_id
            )
        for layer_name in layer_names:
            for mask_id, mask_slot_mapping in enumerate(slot_mappings_by_mask_id):
                plan.slot_mappings_by_id[mask_id][layer_name] = mask_slot_mapping

    def build_attention_metadata(
        self,
        plan: LayerExecutionPlan,
        kv_cache_gid: int,
        common_attn_metadata: CommonAttentionMetadata,
        attn_metadata: dict[str, Any],
        attention_group: Any,
        common_prefix_len: int,
        num_reqs: int,
        reorder_batch_threshold: int | None,
        input_batch: InputBatch,
    ) -> None:
        """Populate per-mask attention metadata for one attention group."""
        builder = attention_group.get_metadata_builder()
        backend_name = attention_group.backend.__name__
        for mask_id in range(len(plan.token_masks_by_id)):
            wave_indices = tuple(
                wave_idx
                for wave_idx, wave_mask_id in enumerate(plan.wave_mask_ids)
                if wave_mask_id == mask_id
            )
            metadata = attn_metadata[attention_group.layer_names[0]]
            if (
                plan.exec_mode == "compact"
                and not plan.empty_by_id[mask_id]
                and not plan.all_participate_by_id[mask_id]
            ):
                try:
                    cache_key = (kv_cache_gid, mask_id)
                    compact_common_metadata = plan.compact_metadata_cache.get(cache_key)
                    if compact_common_metadata is None:
                        compact_common_metadata = _build_compact_common_attn_metadata(
                            plan,
                            common_attn_metadata,
                            mask_id,
                            num_reqs,
                            reorder_batch_threshold,
                            input_batch.num_computed_tokens_cpu,
                            input_batch.num_prompt_tokens,
                        )
                        plan.compact_metadata_cache[cache_key] = compact_common_metadata
                    metadata = builder.build(
                        common_prefix_len=common_prefix_len,
                        common_attn_metadata=compact_common_metadata,
                    )
                except Exception as error:
                    raise RuntimeError(
                        "Dynamic-depth compact attention metadata build failed for "
                        f"backend {backend_name}, mask {mask_id}, "
                        f"waves={wave_indices}"
                    ) from error
            for layer_name in attention_group.layer_names:
                plan.attn_metadata_by_id[mask_id][layer_name] = metadata
