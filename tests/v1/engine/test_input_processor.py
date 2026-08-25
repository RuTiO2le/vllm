# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json

from vllm.v1.worker.polar import combine_cache_salt


def test_polar_cache_salt_isolates_programs_and_preserves_user_salt() -> None:
    segmentation = [4, 4, 4, 4, 4, 4]
    repeatable_segments = [0, 1, 2, 3, 4, 5]
    keep_ops = ["keep"] * len(segmentation)
    skip_ops = ["skip", *keep_ops[1:]]

    keep_salt = combine_cache_salt(
        "tenant-a", keep_ops, segmentation, repeatable_segments
    )
    repeated_keep_salt = combine_cache_salt(
        "tenant-a", keep_ops.copy(), segmentation.copy(), repeatable_segments.copy()
    )
    skip_salt = combine_cache_salt(
        "tenant-a", skip_ops, segmentation, repeatable_segments
    )
    other_user_salt = combine_cache_salt(
        "tenant-b", keep_ops, segmentation, repeatable_segments
    )

    assert keep_salt == repeated_keep_salt
    assert keep_salt != skip_salt
    assert keep_salt != other_user_salt
    assert json.loads(keep_salt)[0] == "tenant-a"


def test_polar_cache_salt_includes_model_program_configuration() -> None:
    ops = ["keep", "repeat"]

    baseline = combine_cache_salt("user", ops, [4, 4], [0, 1])
    different_segmentation = combine_cache_salt("user", ops, [3, 5], [0, 1])
    different_repeatable_segments = combine_cache_salt("user", ops, [4, 4], [1])

    assert baseline != different_segmentation
    assert baseline != different_repeatable_segments


def test_polar_cache_salt_isolates_per_request_programs() -> None:
    size_four_repeat = [[0, 4, "repeat"]]
    two_size_two_repeats = [[0, 2, "repeat"], [2, 2, "repeat"]]

    first = combine_cache_salt("user", polar_program=size_four_repeat)
    repeated_first = combine_cache_salt(
        "user", polar_program=[segment.copy() for segment in size_four_repeat]
    )
    second = combine_cache_salt("user", polar_program=two_size_two_repeats)

    assert first == repeated_first
    assert first != second
