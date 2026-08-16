# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch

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
        )

    assert polar_module._validate_polar_ops(
        "one-layer-request",
        ["skip", "keep", "skip"],
        True,
        expected_segment_count=3,
    ) == ("skip", "keep", "skip")


def test_validate_polar_ops_rejects_repeat_in_skip_only_build():
    with pytest.raises(ValueError, match=r"this build supports skipping only"):
        polar_module._validate_polar_ops(
            "repeat-request",
            ["keep", "repeat", "skip"],
            True,
            expected_segment_count=3,
        )


def test_validate_polar_program_accepts_independent_segment_boundaries():
    program = [
        [0, 3, "skip"],
        [3, 2, "keep"],
        [5, 2, "skip"],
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


def test_validate_polar_program_rejects_repeat_in_skip_only_build():
    with pytest.raises(ValueError, match=r"this build supports skipping only"):
        polar_module._validate_polar_program(
            "repeat-request", [[0, 4, "repeat"]], depth=4
        )


def test_skip_plan_uses_plain_layer_order_and_coalesces_equal_masks():
    runtime = polar_module.PolarRuntime(
        depth=4,
        segment_config=polar_module._PolarSegmentConfig((1, 1, 1, 1)),
        default_program=((0, 4, "keep"),),
        exec_mode="compact",
        device=torch.device("cpu"),
    )
    input_batch = SimpleNamespace(
        num_reqs=2,
        polar_programs=[None, None],
        polar_ops=[
            ("skip", "skip", "keep", "keep"),
            ("keep", "keep", "keep", "keep"),
        ],
    )
    query_start_loc = SimpleNamespace(
        cpu=torch.tensor([0, 1, 2]),
        gpu=torch.tensor([0, 1, 2]),
    )

    plan = runtime.build_plan(input_batch, query_start_loc, 2, 2)

    assert plan is not None
    assert plan.wave_order == (0, 1, 2, 3)
    assert tuple(block.wave_indices for block in plan.execution_blocks) == (
        (0, 1),
        (2, 3),
    )
    assert [mask.tolist() for mask in plan.token_masks] == [
        [False, True],
        [False, True],
        [True, True],
        [True, True],
    ]
