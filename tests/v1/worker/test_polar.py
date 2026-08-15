# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

import vllm.v1.worker.polar as polar_module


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
