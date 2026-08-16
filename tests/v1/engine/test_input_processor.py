# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json

from vllm.v1.worker.polar import combine_cache_salt


def test_polar_cache_salt_isolates_programs_and_preserves_user_salt() -> None:
    segmentation = [4, 4, 4, 4, 4, 4]
    keep_ops = ["keep"] * len(segmentation)
    skip_ops = ["skip", *keep_ops[1:]]

    keep_salt = combine_cache_salt("tenant-a", keep_ops, segmentation)
    repeated_keep_salt = combine_cache_salt(
        "tenant-a", keep_ops.copy(), segmentation.copy()
    )
    skip_salt = combine_cache_salt("tenant-a", skip_ops, segmentation)
    other_user_salt = combine_cache_salt("tenant-b", keep_ops, segmentation)

    assert keep_salt == repeated_keep_salt
    assert keep_salt != skip_salt
    assert keep_salt != other_user_salt
    assert json.loads(keep_salt)[0] == "tenant-a"


def test_polar_cache_salt_includes_model_program_configuration() -> None:
    ops = ["keep", "skip"]

    baseline = combine_cache_salt("user", ops, [4, 4])
    different_segmentation = combine_cache_salt("user", ops, [3, 5])

    assert baseline != different_segmentation


def test_polar_cache_salt_isolates_per_request_programs() -> None:
    all_keep = [[0, 4, "keep"]]
    skip_second_half = [[0, 2, "keep"], [2, 2, "skip"]]

    first = combine_cache_salt("user", polar_program=all_keep)
    repeated_first = combine_cache_salt(
        "user", polar_program=[segment.copy() for segment in all_keep]
    )
    second = combine_cache_salt("user", polar_program=skip_second_half)

    assert first == repeated_first
    assert first != second
