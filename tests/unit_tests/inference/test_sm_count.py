# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""SM counts of green-context streams and partition-sized GEMMs."""

import pytest
import torch

from megatron.core.inference.sm_count import matmul_sm_target, stream_sm_count

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not hasattr(torch.cuda, "GreenContext"),
    reason="needs CUDA green contexts",
)


def _device_sms():
    return torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count


def _partition_stream(num_sms):
    try:
        context = torch.cuda.GreenContext.create(num_sms=num_sms)
    except Exception as error:  # pragma: no cover - driver without green-context support
        pytest.skip(f"green contexts unavailable: {error}")
    return context, context.Stream()


def test_stream_sm_count():
    assert stream_sm_count(torch.cuda.Stream()) is None
    context, stream = _partition_stream(16)
    assert stream_sm_count(stream) == 16
    with torch.cuda.stream(stream):
        assert stream_sm_count() == 16
    del context


def test_matmul_sm_target_sets_and_restores_the_carveout():
    context, stream = _partition_stream(16)
    before = torch._C._get_sm_carveout_experimental()
    with matmul_sm_target(stream):
        assert torch._C._get_sm_carveout_experimental() == _device_sms() - 16
    assert torch._C._get_sm_carveout_experimental() == before
    with matmul_sm_target(torch.cuda.Stream()):
        assert torch._C._get_sm_carveout_experimental() == before
    del context


def test_partition_sized_grouped_gemm_is_correct():
    """A grouped GEMM captured on a partition under matmul_sm_target computes the same result."""
    from torch.nn.functional import grouped_mm

    context, stream = _partition_stream(32)
    x = torch.randn(512, 256, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(8, 128, 256, device="cuda", dtype=torch.bfloat16)
    offs = torch.arange(64, 513, 64, device="cuda", dtype=torch.int32)
    expected = grouped_mm(x, w.transpose(1, 2), offs=offs)
    with torch.cuda.stream(stream), matmul_sm_target(stream):
        graph = torch.cuda.CUDAGraph()
        grouped_mm(x, w.transpose(1, 2), offs=offs)
        with torch.cuda.graph(graph, stream=stream):
            out = grouped_mm(x, w.transpose(1, 2), offs=offs)
    with torch.cuda.stream(stream):
        graph.replay()
    stream.synchronize()
    torch.testing.assert_close(out, expected)
    del context
