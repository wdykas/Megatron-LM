# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import pytest

from megatron.inference.mps import CoResidentLayout


@pytest.mark.parametrize(
    "gpus,decode_ep,prefill_ep", [(4, 4, 4), (4, 4, 2), (8, 4, 1), (8, 8, 2), (16, 8, 4)]
)
def test_prefill_rank_owns_its_gpus_decode_experts(gpus, decode_ep, prefill_ep):
    experts = 32
    layout = CoResidentLayout(gpus, decode_ep, prefill_ep, tp=1, gpu=0, role="decode")
    ranks = [layout.prefill_rank(gpu) for gpu in range(gpus)]
    assert sorted(ranks) == list(range(gpus, 2 * gpus))
    for gpu, rank in enumerate(ranks):
        # Expert-parallel groups are contiguous blocks within each role's ranks.
        decode_slice = experts // decode_ep
        prefill_slice = experts // prefill_ep
        decode_first = gpu % decode_ep * decode_slice
        prefill_first = (rank - gpus) % prefill_ep * prefill_slice
        assert prefill_first <= decode_first
        assert decode_first + decode_slice <= prefill_first + prefill_slice


def test_tensor_parallel_prefill_matches_engine_rank():
    layout = CoResidentLayout(8, 4, 4, tp=2, gpu=0, role="decode")
    assert [layout.prefill_rank(gpu) for gpu in range(8)] == list(range(8, 16))
    with pytest.raises(ValueError):
        CoResidentLayout(8, 4, 2, tp=2, gpu=0, role="decode")
