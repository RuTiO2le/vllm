# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Runtime support for per-request PoLar layer programs."""

from __future__ import annotations

import hashlib
import json
import time
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, NamedTuple, TypeAlias

import numpy as np
import torch

import vllm.envs as envs
from vllm.config import VllmConfig
from vllm.logger import init_logger
from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.attention.backends.utils import PAD_SLOT_ID

if TYPE_CHECKING:
    from vllm.sampling_params import SamplingParams
    from vllm.v1.worker.gpu_input_batch import InputBatch

logger = init_logger(__name__)

__all__ = (
    "LayerExecutionPlan",
    "LayerExecutionWave",
    "PolarRuntime",
    "combine_cache_salt",
    "get_cache_salt",
    "validate_request_overrides",
)

_POLAR_OPS = frozenset(("skip", "keep", "repeat"))
PolarSegment: TypeAlias = tuple[int, int, str]
PolarProgram: TypeAlias = tuple[PolarSegment, ...]
PolarExecution: TypeAlias = tuple[int, int]
PolarProgramMultiset: TypeAlias = tuple[tuple[PolarProgram, int], ...]
LayerExecutionWave: TypeAlias = tuple[int, int, int]


@dataclass(frozen=True)
class LayerExecutionBlock:
    """Consecutive non-empty waves sharing one participation mask."""

    wave_indices: tuple[int, ...]
    mask_id: int


@dataclass(frozen=True)
class LayerExecutionPlan:
    """Layer order and request-dependent token participation."""

    wave_order: tuple[LayerExecutionWave, ...]
    token_masks: tuple[torch.Tensor, ...]
    token_masks_by_id: tuple[torch.Tensor, ...]
    token_indices_by_id: tuple[torch.Tensor, ...]
    request_indices: tuple[torch.Tensor, ...]
    request_indices_cpu: tuple[torch.Tensor, ...]
    request_indices_by_id: tuple[torch.Tensor, ...]
    request_indices_cpu_by_id: tuple[torch.Tensor, ...]
    wave_mask_ids: tuple[int, ...]
    empty_by_id: tuple[bool, ...]
    all_participate_by_id: tuple[bool, ...]
    empty: tuple[bool, ...]
    all_participate: tuple[bool, ...]
    execution_blocks: tuple[LayerExecutionBlock, ...]
    exec_mode: str
    attn_metadata_by_id: tuple[dict[str, Any], ...]
    slot_mappings_by_id: tuple[dict[str, torch.Tensor], ...]
    order_cache_hit: bool
    order_build_ms: float
    greedy_wave_count: int
    cohort_fallback: bool
    cohort_count: int
    compact_metadata_cache: dict[tuple[int, int], Any]


class _PolarSchedule(NamedTuple):
    wave_order: tuple[LayerExecutionWave, ...]
    participant_program_indices: tuple[tuple[int, ...], ...]
    greedy_wave_count: int
    cohort_fallback: bool


@dataclass(frozen=True)
class _PolarSegmentConfig:
    segmentation: tuple[int, ...]
    repeatable_segments: tuple[int, ...]
    wave_order: tuple[LayerExecutionWave, ...]
    segment_wave_indices: tuple[tuple[int, int | None], ...]


def _expand_polar_program(program: PolarProgram) -> tuple[PolarExecution, ...]:
    executions: list[PolarExecution] = []
    for start, size, op in program:
        if op == "skip":
            continue
        executions.extend((layer_idx, 0) for layer_idx in range(start, start + size))
        if op == "repeat":
            executions.extend(
                (layer_idx, 1) for layer_idx in range(start, start + size)
            )
    return tuple(executions)


def _validate_polar_program(
    req_id: str,
    polar_program: Any,
    depth: int,
) -> PolarProgram:
    expectation = (
        "a list of contiguous [start, size, op] segments covering model depth "
        f"{depth}, with sizes from 1 to 4 and ops chosen from "
        "'skip', 'keep', and 'repeat'"
    )
    if not isinstance(polar_program, list):
        raise ValueError(
            f"Request {req_id!r} has invalid polar_program {polar_program!r}; "
            f"expected {expectation}"
        )

    normalized: list[PolarSegment] = []
    expected_start = 0
    for segment_idx, segment in enumerate(polar_program):
        if not isinstance(segment, list) or len(segment) != 3:
            raise ValueError(
                f"Request {req_id!r} has invalid polar_program segment "
                f"{segment!r} at index {segment_idx}; expected {expectation}"
            )
        start, size, op = segment
        if (
            not isinstance(start, int)
            or isinstance(start, bool)
            or start != expected_start
            or not isinstance(size, int)
            or isinstance(size, bool)
            or not 1 <= size <= 4
            or not isinstance(op, str)
            or op not in _POLAR_OPS
        ):
            raise ValueError(
                f"Request {req_id!r} has invalid polar_program segment "
                f"{segment!r} at index {segment_idx}; expected {expectation}"
            )
        normalized.append((start, size, op))
        expected_start += size

    program = tuple(normalized)
    if expected_start != depth:
        raise ValueError(
            f"Request {req_id!r} has invalid polar_program {polar_program!r}; "
            f"segments cover depth {expected_start}, expected {depth}"
        )
    executions = _expand_polar_program(program)
    if not executions:
        raise ValueError(
            f"Request {req_id!r} has polar_program {polar_program!r} that "
            "executes no layers"
        )
    if len(executions) != len(set(executions)):
        raise ValueError(
            f"Request {req_id!r} has polar_program {polar_program!r} with more "
            "than one repeat instance per layer"
        )
    return program


def _polar_program_from_ops(
    segmentation: tuple[int, ...],
    ops: tuple[str, ...],
) -> PolarProgram:
    start = 0
    segments: list[PolarSegment] = []
    for size, op in zip(segmentation, ops, strict=True):
        segments.append((start, size, op))
        start += size
    return tuple(segments)


def _build_default_polar_program(depth: int) -> PolarProgram:
    program: list[PolarSegment] = []
    start = 0
    while start < depth:
        size = min(4, depth - start)
        program.append((start, size, "keep"))
        start += size
    return tuple(program)


def _polar_program_multiset(
    programs: Sequence[PolarProgram],
) -> PolarProgramMultiset:
    return tuple(sorted(Counter(programs).items()))


def _is_subsequence(
    program: tuple[PolarExecution, ...],
    order: tuple[PolarExecution, ...] | list[PolarExecution],
) -> bool:
    cursor = 0
    for execution in order:
        if cursor < len(program) and execution == program[cursor]:
            cursor += 1
    return cursor == len(program)


def _build_polar_schedule(
    program_multiset: PolarProgramMultiset,
    wave_budget: int,
) -> _PolarSchedule:
    """Build a greedy common supersequence for a multiset of programs."""
    programs = tuple(program for program, _count in program_multiset)
    counts = tuple(count for _program, count in program_multiset)
    expanded = tuple(_expand_polar_program(program) for program in programs)
    cursors = [0] * len(programs)
    greedy_order: list[PolarExecution] = []
    greedy_participants: list[tuple[int, ...]] = []

    while True:
        frontiers: dict[PolarExecution, list[int]] = defaultdict(list)
        for program_idx, executions in enumerate(expanded):
            cursor = cursors[program_idx]
            if cursor < len(executions):
                frontiers[executions[cursor]].append(program_idx)
        if not frontiers:
            break
        selected = min(
            frontiers,
            key=lambda execution: (
                -sum(counts[index] for index in frontiers[execution]),
                execution,
            ),
        )
        participants = tuple(frontiers[selected])
        remaining_before = sum(
            len(executions) - cursor
            for executions, cursor in zip(expanded, cursors, strict=True)
        )
        for program_idx in participants:
            cursors[program_idx] += 1
        remaining_after = sum(
            len(executions) - cursor
            for executions, cursor in zip(expanded, cursors, strict=True)
        )
        assert remaining_after < remaining_before
        greedy_order.append(selected)
        greedy_participants.append(participants)

    greedy_wave_count = len(greedy_order)
    cohort_fallback = greedy_wave_count > wave_budget
    if cohort_fallback:
        order: list[PolarExecution] = []
        participants_by_wave: list[tuple[int, ...]] = []
        for program_idx, executions in enumerate(expanded):
            order.extend(executions)
            participants_by_wave.extend((program_idx,) for _ in executions)
    else:
        order = greedy_order
        participants_by_wave = greedy_participants

    assert all(_is_subsequence(executions, order) for executions in expanded)
    return _PolarSchedule(
        wave_order=tuple(
            (layer_idx, 1, instance_idx) for layer_idx, instance_idx in order
        ),
        participant_program_indices=tuple(participants_by_wave),
        greedy_wave_count=greedy_wave_count,
        cohort_fallback=cohort_fallback,
    )


def _validate_polar_segmentation(model_config: Any) -> tuple[int, ...] | None:
    config = model_config.hf_config.get_text_config()
    segmentation = getattr(config, "polar_segmentation", None)
    if segmentation is None:
        return None
    depth = config.num_hidden_layers
    if not isinstance(segmentation, list):
        raise ValueError(
            "polar_segmentation must be a list of segment sizes, got "
            f"{segmentation!r} for depth {depth}"
        )
    for size in segmentation:
        if not isinstance(size, int) or isinstance(size, bool) or not 1 <= size <= 4:
            raise ValueError(
                "polar_segmentation contains invalid segment size "
                f"{size!r}; expected integers from 1 to 4 for depth {depth}"
            )
    if sum(segmentation) != depth:
        raise ValueError(
            f"polar_segmentation {segmentation!r} sums to {sum(segmentation)}, "
            f"expected model depth {depth}"
        )
    return tuple(segmentation)


def _get_polar_architecture(model_config: Any) -> str | None:
    resolved_architecture = getattr(model_config, "architecture", None)
    if isinstance(resolved_architecture, str) and resolved_architecture.startswith(
        "Polar"
    ):
        return resolved_architecture
    config = model_config.hf_config.get_text_config()
    architectures = getattr(config, "architectures", None)
    if not isinstance(architectures, list):
        return None
    return next(
        (
            architecture
            for architecture in architectures
            if isinstance(architecture, str) and architecture.startswith("Polar")
        ),
        None,
    )


def _has_polar_configuration(model_config: Any) -> bool:
    config = model_config.hf_config.get_text_config()
    return any(
        getattr(config, field, None) is not None
        for field in ("polar_program", "polar_segmentation")
    )


def _validate_polar_wave_budget(model_config: Any, depth: int) -> int:
    config = model_config.hf_config.get_text_config()
    budget = getattr(config, "polar_wave_budget", None)
    if budget is None:
        return 3 * depth
    if not isinstance(budget, int) or isinstance(budget, bool) or budget <= 0:
        raise ValueError(
            f"polar_wave_budget must be a positive integer, got {budget!r}"
        )
    return budget


def _build_polar_wave_order(
    segmentation: tuple[int, ...],
    repeatable_segments: tuple[int, ...],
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


def _validate_polar_repeatable_segments(
    model_config: Any,
    segment_count: int,
) -> tuple[int, ...]:
    config = model_config.hf_config.get_text_config()
    repeatable_segments = getattr(config, "polar_repeatable_segments", None)
    if repeatable_segments is None:
        return tuple(range(segment_count))
    expectation = f"a list of unique segment indices from 0 to {segment_count - 1}"
    if not isinstance(repeatable_segments, list):
        raise ValueError(
            "polar_repeatable_segments must be "
            f"{expectation}, got {repeatable_segments!r}"
        )
    normalized: list[int] = []
    for segment_idx in repeatable_segments:
        if (
            not isinstance(segment_idx, int)
            or isinstance(segment_idx, bool)
            or not 0 <= segment_idx < segment_count
        ):
            raise ValueError(
                "polar_repeatable_segments contains invalid segment index "
                f"{segment_idx!r} in {repeatable_segments!r}; expected "
                f"{expectation}"
            )
        if segment_idx in normalized:
            raise ValueError(
                "polar_repeatable_segments contains duplicate segment index "
                f"{segment_idx} in {repeatable_segments!r}; expected "
                f"{expectation}"
            )
        normalized.append(segment_idx)
    return tuple(normalized)


def _build_polar_segment_wave_indices(
    segment_count: int,
    repeatable_segments: tuple[int, ...],
) -> tuple[tuple[int, int | None], ...]:
    repeatable = frozenset(repeatable_segments)
    wave_idx = 0
    indices: list[tuple[int, int | None]] = []
    for segment_idx in range(segment_count):
        keep_wave_idx = wave_idx
        wave_idx += 1
        repeat_wave_idx = None
        if segment_idx in repeatable:
            repeat_wave_idx = wave_idx
            wave_idx += 1
        indices.append((keep_wave_idx, repeat_wave_idx))
    return tuple(indices)


def _validate_polar_ops(
    req_id: str,
    polar_ops: Any,
    polar_ops_provided: bool,
    expected_segment_count: int,
    repeatable_segments: tuple[int, ...],
) -> tuple[str, ...] | None:
    if not polar_ops_provided:
        return None
    expectation = (
        f"a list of {expected_segment_count} entries chosen from "
        "'skip', 'keep', and 'repeat'"
    )
    if not isinstance(polar_ops, list) or len(polar_ops) != expected_segment_count:
        raise ValueError(
            f"Request {req_id!r} has invalid polar_ops {polar_ops!r}; "
            f"expected {expectation}"
        )
    repeatable = frozenset(repeatable_segments)
    for segment_idx, op in enumerate(polar_ops):
        if not isinstance(op, str) or op not in _POLAR_OPS:
            raise ValueError(
                f"Request {req_id!r} has invalid polar_ops value {op!r} in "
                f"{polar_ops!r}; expected {expectation}"
            )
        if op == "repeat" and segment_idx not in repeatable:
            raise ValueError(
                f"Request {req_id!r} asks to repeat segment {segment_idx}, "
                "but polar_repeatable_segments is configured as "
                f"{list(repeatable_segments)!r}"
            )
    if all(op == "skip" for op in polar_ops):
        raise ValueError(
            f"Request {req_id!r} has polar_ops {polar_ops!r} that execute no layers"
        )
    return tuple(polar_ops)


def _validate_polar_request_overrides(
    req_id: str,
    polar_ops: Any,
    polar_ops_provided: bool,
    polar_program: Any,
    polar_program_provided: bool,
    depth: int,
    segment_config: _PolarSegmentConfig | None,
    polar_enabled: bool,
) -> tuple[tuple[str, ...] | None, PolarProgram | None]:
    if polar_ops_provided and polar_program_provided:
        raise ValueError(
            f"Request {req_id!r} provides both polar_ops and polar_program; "
            "provide only one PoLar override"
        )
    if (polar_ops_provided or polar_program_provided) and not polar_enabled:
        raise ValueError(
            f"Request {req_id!r} provides a PoLar override, but the model is not "
            "configured for PoLar execution"
        )
    if polar_ops_provided:
        if segment_config is None:
            raise ValueError(
                f"Request {req_id!r} provides polar_ops, but polar_segmentation "
                "is not configured"
            )
        return (
            _validate_polar_ops(
                req_id,
                polar_ops,
                True,
                len(segment_config.segmentation),
                segment_config.repeatable_segments,
            ),
            None,
        )
    if polar_program_provided:
        return None, _validate_polar_program(req_id, polar_program, depth)
    return None, None


def validate_request_overrides(
    runtime: PolarRuntime | None,
    request: Any,
) -> tuple[tuple[str, ...] | None, PolarProgram | None]:
    """Validate and normalize one request's optional PoLar override."""
    return _validate_polar_request_overrides(
        request.req_id,
        request.polar_ops,
        request.polar_ops_provided,
        request.polar_program,
        request.polar_program_provided,
        runtime.depth if runtime is not None else 0,
        runtime._segment_config if runtime is not None else None,
        runtime is not None,
    )


def combine_cache_salt(
    cache_salt: str | None,
    polar_ops: list[Any] | None = None,
    polar_segmentation: list[Any] | None = None,
    polar_repeatable_segments: list[Any] | None = None,
    *,
    polar_program: list[Any] | None = None,
) -> str:
    """Combine a user cache salt with the effective PoLar program."""
    program = (
        {"program": polar_program}
        if polar_program is not None
        else {
            "ops": polar_ops,
            "repeatable_segments": polar_repeatable_segments,
            "segmentation": polar_segmentation,
        }
    )
    serialized_program = json.dumps(
        program, sort_keys=True, separators=(",", ":")
    ).encode()
    program_digest = hashlib.sha256(b"polar-v2\0" + serialized_program).hexdigest()
    return json.dumps([cache_salt, f"polar-v2:{program_digest}"], separators=(",", ":"))


def get_cache_salt(
    model_config: Any,
    cache_salt: str | None,
    sampling_params: SamplingParams | None,
) -> str | None:
    """Return a cache salt isolated by the request's effective PoLar program."""
    if sampling_params is None:
        return cache_salt

    config = model_config.hf_config.get_text_config()
    segmentation = getattr(config, "polar_segmentation", None)
    configured_program = getattr(config, "polar_program", None)
    architectures = getattr(config, "architectures", None)
    is_polar = (
        isinstance(segmentation, list)
        or isinstance(configured_program, list)
        or (
            isinstance(architectures, list)
            and any(
                isinstance(architecture, str) and architecture.startswith("Polar")
                for architecture in architectures
            )
        )
    )
    if not is_polar:
        return cache_salt

    extra_args = sampling_params.extra_args
    try:
        if extra_args is not None and "polar_program" in extra_args:
            polar_program = extra_args["polar_program"]
            if not isinstance(polar_program, list):
                return cache_salt
            return combine_cache_salt(cache_salt, polar_program=polar_program)
        if extra_args is None or "polar_ops" not in extra_args:
            if isinstance(configured_program, list):
                return combine_cache_salt(
                    cache_salt,
                    polar_program=configured_program,
                )
            if not isinstance(segmentation, list):
                return cache_salt
            polar_ops = ["keep"] * len(segmentation)
        else:
            polar_ops = extra_args["polar_ops"]
        if not isinstance(polar_ops, list) or not isinstance(segmentation, list):
            return cache_salt
        repeatable_segments = getattr(config, "polar_repeatable_segments", None)
        if repeatable_segments is None:
            repeatable_segments = list(range(len(segmentation)))
        elif not isinstance(repeatable_segments, list):
            return cache_salt
        return combine_cache_salt(
            cache_salt,
            polar_ops,
            segmentation,
            repeatable_segments,
        )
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
        "PoLar compaction must retain request order"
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
            "PoLar compaction did not retain decode-before-prefill order"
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


class PolarRuntime:
    """Validated PoLar configuration and reusable per-step schedule state."""

    def __init__(
        self,
        *,
        depth: int,
        segment_config: _PolarSegmentConfig | None,
        engine_program: PolarProgram | None,
        default_program: PolarProgram,
        wave_budget: int,
        exec_mode: str,
        device: torch.device,
    ) -> None:
        self.depth = depth
        self._segment_config = segment_config
        self.engine_program = engine_program
        self.default_program = default_program
        self.wave_budget = wave_budget
        self.exec_mode = exec_mode
        self.device = device
        self._participation_cache_key: Any | None = None
        self._participation_cache: torch.Tensor | None = None
        self._request_indices_cache: tuple[torch.Tensor, ...] | None = None
        self._request_indices_cpu_cache: tuple[torch.Tensor, ...] | None = None
        self._order_cache: dict[PolarProgramMultiset, _PolarSchedule] = {}
        if segment_config is None:
            segment_count = len(default_program)
            repeatable_segment_count = sum(
                op == "repeat" for _start, _size, op in default_program
            )
        else:
            segment_count = len(segment_config.segmentation)
            repeatable_segment_count = len(segment_config.repeatable_segments)
        logger.info(
            "PoLar runtime: enabled=True, model_depth=%d, segments=%d, "
            "repeatable_segments=%d, execution_mode=%s",
            depth,
            segment_count,
            repeatable_segment_count,
            exec_mode,
        )

    @classmethod
    def from_config(
        cls,
        vllm_config: VllmConfig,
        device: torch.device,
    ) -> PolarRuntime | None:
        """Create a runtime when the model is configured for PoLar."""
        model_config = vllm_config.model_config
        polar_architecture = _get_polar_architecture(model_config)
        polar_configured = _has_polar_configuration(model_config)
        if polar_architecture is not None and not polar_configured:
            raise ValueError(
                f"{polar_architecture} requires a usable PoLar configuration; "
                "set polar_segmentation or polar_program"
            )
        if polar_architecture is None and not polar_configured:
            return None

        segmentation = _validate_polar_segmentation(model_config)
        if segmentation is None:
            segment_config = None
        else:
            repeatable_segments = _validate_polar_repeatable_segments(
                model_config,
                len(segmentation),
            )
            segment_config = _PolarSegmentConfig(
                segmentation=segmentation,
                repeatable_segments=repeatable_segments,
                wave_order=_build_polar_wave_order(
                    segmentation,
                    repeatable_segments,
                ),
                segment_wave_indices=_build_polar_segment_wave_indices(
                    len(segmentation),
                    repeatable_segments,
                ),
            )

        config = model_config.hf_config.get_text_config()
        depth = config.num_hidden_layers
        configured_program = getattr(config, "polar_program", None)
        engine_program = (
            _validate_polar_program(
                "<engine-default>",
                configured_program,
                depth,
            )
            if configured_program is not None
            else None
        )
        return cls(
            depth=depth,
            segment_config=segment_config,
            engine_program=engine_program,
            default_program=engine_program or _build_default_polar_program(depth),
            wave_budget=_validate_polar_wave_budget(model_config, depth),
            exec_mode=envs.VLLM_POLAR_EXEC_MODE,
            device=device,
        )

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
            "PoLar compact attention metadata does not support microbatching; "
            f"backends={backend_names}, wave=all"
        )

    def build_plan(
        self,
        input_batch: InputBatch,
        query_start_loc: Any,
        num_tokens_padded: int,
        num_tokens_unpadded: int,
    ) -> LayerExecutionPlan | None:
        """Build the layer schedule and participation masks for one step."""
        num_reqs = input_batch.num_reqs
        if num_reqs == 0:
            return None

        programs = tuple(
            program
            or (
                _polar_program_from_ops(self._segment_config.segmentation, ops)
                if ops is not None and self._segment_config is not None
                else self.default_program
            )
            for program, ops in zip(
                input_batch.polar_programs[:num_reqs],
                input_batch.polar_ops[:num_reqs],
                strict=True,
            )
        )
        non_default_program_count = sum(
            program != self.default_program for program in programs
        )
        has_program_override = any(
            program is not None for program in input_batch.polar_programs[:num_reqs]
        )
        segment_config = self._segment_config
        order_cache_hit = True
        order_build_ms = 0.0
        cohort_fallback = False
        cohort_count = 1
        participation_cpu: np.ndarray | None = None

        if (
            segment_config is not None
            and self.engine_program is None
            and not has_program_override
        ):
            wave_order = segment_config.wave_order
            default_ops = ("keep",) * len(segment_config.segmentation)
            request_ops = tuple(
                polar_ops or default_ops
                for polar_ops in input_batch.polar_ops[:num_reqs]
            )
            participation_key: Any = ("fixed", request_ops)
            if participation_key != self._participation_cache_key:
                participation_cpu = np.zeros(
                    (num_reqs, len(wave_order)), dtype=np.bool_
                )
                for req_idx, ops in enumerate(request_ops):
                    for segment_idx, op in enumerate(ops):
                        keep_wave_idx, repeat_wave_idx = (
                            segment_config.segment_wave_indices[segment_idx]
                        )
                        participation_cpu[req_idx, keep_wave_idx] = op != "skip"
                        if repeat_wave_idx is not None:
                            participation_cpu[req_idx, repeat_wave_idx] = op == "repeat"
            greedy_wave_count = len(wave_order)
        else:
            program_multiset = _polar_program_multiset(programs)
            cohort_count = len(program_multiset)
            order_start = time.perf_counter()
            schedule = self._order_cache.get(program_multiset)
            order_cache_hit = schedule is not None
            if schedule is None:
                schedule = _build_polar_schedule(program_multiset, self.wave_budget)
                if len(self._order_cache) >= 128:
                    self._order_cache.pop(next(iter(self._order_cache)))
                self._order_cache[program_multiset] = schedule
                if schedule.cohort_fallback:
                    logger.warning(
                        "PoLar greedy wave order exceeded the budget; scheduling "
                        "requests as %d program cohorts (greedy_waves=%d, "
                        "budget=%d, cohort_waves=%d)",
                        cohort_count,
                        schedule.greedy_wave_count,
                        self.wave_budget,
                        len(schedule.wave_order),
                    )
            order_build_ms = (time.perf_counter() - order_start) * 1000
            wave_order = schedule.wave_order
            greedy_wave_count = schedule.greedy_wave_count
            cohort_fallback = schedule.cohort_fallback
            participation_key = ("program", programs, wave_order)
            if participation_key != self._participation_cache_key:
                requests_by_program = tuple(
                    np.flatnonzero(
                        np.fromiter(
                            (program == candidate for candidate in programs),
                            dtype=np.bool_,
                            count=num_reqs,
                        )
                    )
                    for program, _count in program_multiset
                )
                participation_cpu = np.zeros(
                    (num_reqs, len(wave_order)), dtype=np.bool_
                )
                for wave_idx, participant_programs in enumerate(
                    schedule.participant_program_indices
                ):
                    for program_idx in participant_programs:
                        participation_cpu[
                            requests_by_program[program_idx], wave_idx
                        ] = True

        if participation_key != self._participation_cache_key:
            assert participation_cpu is not None
            participation = torch.from_numpy(participation_cpu).to(self.device)
            request_indices_cpu = tuple(
                torch.from_numpy(np.flatnonzero(participation_cpu[:, wave_idx]))
                for wave_idx in range(len(wave_order))
            )
            request_indices = tuple(
                participation[:, wave_idx].nonzero(as_tuple=True)[0]
                for wave_idx in range(len(wave_order))
            )
            self._participation_cache_key = participation_key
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
        token_masks = tuple(token_masks_by_id[mask_id] for mask_id in wave_mask_ids)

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

        plan = LayerExecutionPlan(
            wave_order=wave_order,
            token_masks=token_masks,
            token_masks_by_id=token_masks_by_id,
            token_indices_by_id=token_indices_by_id,
            request_indices=request_indices,
            request_indices_cpu=request_indices_cpu,
            request_indices_by_id=request_indices_by_id,
            request_indices_cpu_by_id=request_indices_cpu_by_id,
            wave_mask_ids=wave_mask_ids,
            empty_by_id=empty_by_id,
            all_participate_by_id=all_participate_by_id,
            empty=tuple(empty_by_id[mask_id] for mask_id in wave_mask_ids),
            all_participate=tuple(
                all_participate_by_id[mask_id] for mask_id in wave_mask_ids
            ),
            execution_blocks=execution_blocks,
            exec_mode=self.exec_mode,
            attn_metadata_by_id=tuple({} for _ in token_masks_by_id),
            slot_mappings_by_id=tuple({} for _ in token_masks_by_id),
            order_cache_hit=order_cache_hit,
            order_build_ms=order_build_ms,
            greedy_wave_count=greedy_wave_count,
            cohort_fallback=cohort_fallback,
            cohort_count=cohort_count,
            compact_metadata_cache={},
        )
        scheduled_wave_count = len(plan.wave_order)
        skipped_wave_count = sum(plan.empty)
        logger.debug(
            "PoLar step: requests=%d, non_default_programs=%d, "
            "waves_scheduled=%d, waves_executed=%d, waves_skipped=%d, "
            "participation_masks=%d",
            num_reqs,
            non_default_program_count,
            scheduled_wave_count,
            scheduled_wave_count - skipped_wave_count,
            skipped_wave_count,
            len(plan.token_masks_by_id),
        )
        return plan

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
                        "PoLar compact attention metadata build failed for "
                        f"backend {backend_name}, mask {mask_id}, "
                        f"waves={wave_indices}"
                    ) from error
            for layer_name in attention_group.layer_names:
                plan.attn_metadata_by_id[mask_id][layer_name] = metadata
