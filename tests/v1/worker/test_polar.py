# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch

import vllm.v1.worker.polar as polar_module
from vllm.forward_context import ForwardContext, override_forward_context
from vllm.model_executor.models.polar_qwen import PolarModelMixin


class _FakeHfConfig:
    def __init__(self, text_config):
        self.text_config = text_config

    def get_text_config(self):
        return self.text_config


def _make_vllm_config(**config_values):
    text_config = SimpleNamespace(**config_values)
    model_config = SimpleNamespace(hf_config=_FakeHfConfig(text_config))
    return SimpleNamespace(model_config=model_config)


def test_polar_forward_requires_plan_without_runner_marker():
    model = SimpleNamespace(
        polar_architecture="PolarQwen3ForCausalLM",
        _maybe_add_hidden_state=lambda *args: [],
    )
    context = ForwardContext(
        no_compile_layers={},
        attn_metadata={},
        slot_mapping={},
    )
    with (
        override_forward_context(context),
        pytest.raises(
            RuntimeError,
            match=(
                r"PolarQwen3ForCausalLM forward requires a PoLar layer "
                r"execution plan, but ForwardContext.layer_execution_plan was None"
            ),
        ),
    ):
        PolarModelMixin.forward(
            model,
            input_ids=None,
            positions=torch.tensor([0]),
            inputs_embeds=torch.zeros(1, 1),
        )


def test_polar_dummy_forward_explicitly_allows_missing_plan():
    context = ForwardContext(
        no_compile_layers={},
        attn_metadata={},
        slot_mapping={},
        allow_missing_polar_plan=True,
    )
    model = SimpleNamespace(
        polar_architecture="PolarQwen3ForCausalLM",
        _maybe_add_hidden_state=lambda *args: [],
        layers=[],
        norm=lambda hidden_states, residual: (hidden_states, residual),
    )
    inputs_embeds = torch.zeros(1, 1)

    with override_forward_context(context):
        output = PolarModelMixin.forward(
            model,
            input_ids=None,
            positions=torch.tensor([0]),
            inputs_embeds=inputs_embeds,
        )

    assert output is inputs_embeds


def test_polar_architecture_requires_usable_configuration():
    vllm_config = _make_vllm_config(
        architectures=["Qwen3ForCausalLM"],
        num_hidden_layers=2,
    )
    vllm_config.model_config.architecture = "PolarQwen3ForCausalLM"

    with pytest.raises(
        ValueError,
        match=(
            r"PolarQwen3ForCausalLM requires a usable PoLar configuration; "
            r"set polar_segmentation or polar_program"
        ),
    ):
        polar_module.PolarRuntime.from_config(vllm_config, torch.device("cpu"))


def test_polar_runtime_logs_startup_and_step_summary(caplog):
    vllm_config = _make_vllm_config(
        architectures=["PolarQwen3ForCausalLM"],
        num_hidden_layers=2,
        polar_segmentation=[1, 1],
        polar_repeatable_segments=[],
    )

    with caplog.at_level("DEBUG", logger=polar_module.__name__):
        runtime = polar_module.PolarRuntime.from_config(
            vllm_config, torch.device("cpu")
        )
        assert runtime is not None
        input_batch = SimpleNamespace(
            num_reqs=2,
            polar_programs=[None, None],
            polar_ops=[("keep", "skip"), ("keep", "skip")],
        )
        query_start_loc = SimpleNamespace(
            cpu=torch.tensor([0, 1, 2]),
            gpu=torch.tensor([0, 1, 2]),
        )
        runtime.build_plan(input_batch, query_start_loc, 2, 2)

    assert (
        "PoLar runtime: enabled=True, model_depth=2, segments=2, "
        "repeatable_segments=0, execution_mode=compact" in caplog.text
    )
    assert (
        "PoLar step: requests=2, non_default_programs=2, waves_scheduled=2, "
        "waves_executed=1, waves_skipped=1, participation_masks=2" in caplog.text
    )


def test_validate_polar_ops_rejects_program_that_executes_no_layers():
    all_skip = ["skip", "skip", "skip"]

    with pytest.raises(
        ValueError,
        match=(
            r"Request 'empty-request' has polar_ops "
            r"\['skip', 'skip', 'skip'\] that execute no layers"
        ),
    ):
        polar_module._validate_polar_ops(
            "empty-request",
            all_skip,
            True,
            expected_segment_count=3,
            repeatable_segments=(0, 1, 2),
        )

    assert polar_module._validate_polar_ops(
        "one-layer-request",
        ["skip", "keep", "skip"],
        True,
        expected_segment_count=3,
        repeatable_segments=(0, 1, 2),
    ) == ("skip", "keep", "skip")


def test_validate_polar_program_accepts_independent_segment_boundaries():
    program = [
        [0, 3, "skip"],
        [3, 2, "keep"],
        [5, 2, "repeat"],
        [7, 1, "keep"],
    ]

    assert polar_module._validate_polar_program("unaligned", program, depth=8) == tuple(
        tuple(segment) for segment in program
    )


@pytest.mark.parametrize(
    "program",
    (
        [[0, 5, "keep"]],
        [[0, 2, "keep"], [3, 2, "keep"]],
        [[0, 2, "skip"], [2, 2, "skip"]],
    ),
)
def test_validate_polar_program_rejects_illegal_programs(program):
    with pytest.raises(ValueError, match=r"Request 'invalid'.*polar_program"):
        polar_module._validate_polar_program("invalid", program, depth=4)


def _assert_schedule_advances_exact_frontiers(programs, schedule):
    multiset = polar_module._polar_program_multiset(programs)
    expanded = tuple(
        polar_module._expand_polar_program(program) for program, _count in multiset
    )
    cursors = [0] * len(expanded)
    emitted = []
    for wave, participants in zip(
        schedule.wave_order,
        schedule.participant_program_indices,
        strict=True,
    ):
        execution = (wave[0], wave[2])
        emitted.append(execution)
        for program_idx in participants:
            assert expanded[program_idx][cursors[program_idx]] == execution
            cursors[program_idx] += 1
    assert cursors == [len(executions) for executions in expanded]
    assert all(
        polar_module._is_subsequence(executions, emitted) for executions in expanded
    )


def test_greedy_schedule_expresses_conflicting_repeat_boundaries():
    programs = tuple(
        polar_module._validate_polar_program(name, program, depth=4)
        for name, program in (
            ("size-four", [[0, 4, "repeat"]]),
            ("two-size-two", [[0, 2, "repeat"], [2, 2, "repeat"]]),
        )
    )
    multiset = polar_module._polar_program_multiset(programs)

    schedule = polar_module._build_polar_schedule(multiset, wave_budget=12)

    assert not schedule.cohort_fallback
    assert schedule.greedy_wave_count == 10
    assert len({(wave[0], wave[2]) for wave in schedule.wave_order}) == 8
    _assert_schedule_advances_exact_frontiers(programs, schedule)


def test_greedy_schedule_expresses_unaligned_skip_boundaries():
    programs = tuple(
        polar_module._validate_polar_program(name, program, depth=8)
        for name, program in (
            (
                "skip-zero-two",
                [[0, 3, "skip"], [3, 4, "keep"], [7, 1, "keep"]],
            ),
            (
                "skip-five-six",
                [
                    [0, 4, "keep"],
                    [4, 1, "keep"],
                    [5, 2, "skip"],
                    [7, 1, "keep"],
                ],
            ),
        )
    )

    schedule = polar_module._build_polar_schedule(
        polar_module._polar_program_multiset(programs),
        wave_budget=24,
    )

    assert not schedule.cohort_fallback
    _assert_schedule_advances_exact_frontiers(programs, schedule)


def test_polar_schedule_cache_key_is_a_program_multiset():
    first = ((0, 4, "repeat"),)
    second = ((0, 2, "repeat"), (2, 2, "repeat"))

    assert polar_module._polar_program_multiset(
        (first, second, first)
    ) == polar_module._polar_program_multiset((second, first, first))


def test_polar_wave_budget_falls_back_to_program_cohorts():
    programs = (
        ((0, 4, "repeat"),),
        ((0, 2, "repeat"), (2, 2, "repeat")),
    )

    schedule = polar_module._build_polar_schedule(
        polar_module._polar_program_multiset(programs),
        wave_budget=8,
    )

    assert schedule.cohort_fallback
    assert schedule.greedy_wave_count == 10
    assert all(
        len(participants) == 1 for participants in schedule.participant_program_indices
    )
    _assert_schedule_advances_exact_frontiers(programs, schedule)
