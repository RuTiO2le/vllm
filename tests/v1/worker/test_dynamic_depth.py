# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
from types import SimpleNamespace

import pytest
import torch

import vllm.v1.worker.dynamic_depth as dynamic_depth
from vllm.v1.attention.backends.utils import PAD_SLOT_ID


@pytest.mark.parametrize(
    "active_layers",
    (
        [],
        [0, 4],
        [2, 1],
        [1, 1],
        "0,1",
        [0, 1.5],
    ),
)
def test_validate_active_layers_rejects_malformed_values(active_layers):
    with pytest.raises(ValueError) as exc_info:
        dynamic_depth._validate_active_layers(
            "invalid-request",
            active_layers,
            depth=4,
        )

    message = str(exc_info.value)
    assert "Request 'invalid-request'" in message
    assert f"active_layers {active_layers!r}" in message


def test_validate_active_layers_accepts_an_ascending_subset():
    assert dynamic_depth._validate_active_layers(
        "valid-request", [0, 2, 3], depth=4
    ) == (0, 2, 3)


def test_validate_request_rejects_override_for_other_architectures():
    request = SimpleNamespace(
        req_id="wrong-model",
        active_layers=[0],
        active_layers_provided=True,
    )

    with pytest.raises(
        ValueError,
        match=(
            r"Request 'wrong-model' has active_layers \[0\].*"
            r"Qwen3DynamicDepthForCausalLM"
        ),
    ):
        dynamic_depth.validate_request_active_layers(None, request)


def _runtime(exec_mode: str = "compact") -> dynamic_depth.DynamicDepthRuntime:
    return dynamic_depth.DynamicDepthRuntime(
        depth=4,
        exec_mode=exec_mode,
        device=torch.device("cpu"),
    )


def _query_start_loc() -> SimpleNamespace:
    return SimpleNamespace(
        cpu=torch.tensor([0, 1, 2]),
        gpu=torch.tensor([0, 1, 2]),
    )


def test_plan_uses_ascending_layer_order_and_coalesces_equal_masks():
    input_batch = SimpleNamespace(
        num_reqs=2,
        active_layers=[(2, 3), None],
    )

    plan = _runtime().build_plan(input_batch, _query_start_loc(), 2, 2)

    assert plan is not None
    assert plan.wave_order == (0, 1, 2, 3)
    assert tuple(block.wave_indices for block in plan.execution_blocks) == (
        (0, 1),
        (2, 3),
    )
    assert [
        plan.token_masks_by_id[mask_id].tolist() for mask_id in plan.wave_mask_ids
    ] == [
        [False, True],
        [False, True],
        [True, True],
        [True, True],
    ]


@pytest.mark.parametrize("active_layers", ([None, None], [(0, 1, 2, 3)] * 2))
def test_all_layers_batch_uses_stock_fast_path(active_layers):
    input_batch = SimpleNamespace(num_reqs=2, active_layers=active_layers)

    assert _runtime().build_plan(input_batch, _query_start_loc(), 2, 2) is None


def test_masked_slot_mapping_uses_pad_slot_for_nonparticipants():
    runtime = _runtime("masked")
    input_batch = SimpleNamespace(
        num_reqs=2,
        active_layers=[(2, 3), None],
    )
    plan = runtime.build_plan(input_batch, _query_start_loc(), 2, 2)
    assert plan is not None

    runtime.mask_slot_mappings(plan, torch.tensor([11, 22]), ["layer"])

    first_mask_id = plan.wave_mask_ids[0]
    assert plan.slot_mappings_by_id[first_mask_id]["layer"].tolist() == [
        PAD_SLOT_ID,
        22,
    ]


def test_cache_salt_isolates_layer_subsets_and_preserves_user_salt():
    first = dynamic_depth.combine_cache_salt("tenant-a", [0, 2, 3])
    repeated = dynamic_depth.combine_cache_salt("tenant-a", [0, 2, 3])
    second = dynamic_depth.combine_cache_salt("tenant-a", [0, 1, 3])
    other_user = dynamic_depth.combine_cache_salt("tenant-b", [0, 2, 3])

    assert first == repeated
    assert first != second
    assert first != other_user
    assert json.loads(first)[0] == "tenant-a"


def test_omitted_and_explicit_all_layers_share_cache_salt():
    config = SimpleNamespace(
        architectures=["Qwen3DynamicDepthForCausalLM"],
        num_hidden_layers=4,
    )
    model_config = SimpleNamespace(
        hf_config=SimpleNamespace(get_text_config=lambda: config)
    )

    omitted = dynamic_depth.get_cache_salt(
        model_config,
        "user",
        SimpleNamespace(extra_args=None),
    )
    explicit = dynamic_depth.get_cache_salt(
        model_config,
        "user",
        SimpleNamespace(extra_args={"active_layers": [0, 1, 2, 3]}),
    )
    subset = dynamic_depth.get_cache_salt(
        model_config,
        "user",
        SimpleNamespace(extra_args={"active_layers": [0, 2, 3]}),
    )

    assert omitted == explicit
    assert omitted != subset
