# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Green-context partitions that run cluster kernels, and the context-sync monitor."""

import pytest
import torch

from megatron.core.inference.coresident import context_sync
from megatron.core.inference.coresident.context_sync import ContextSyncMonitor
from megatron.core.inference.roles import inference_role


def _fake_counters(monkeypatch, values):
    monkeypatch.setattr(context_sync.torch.cuda, "memory_stats", lambda: dict(values))


def test_monitor_reports_allocator_events_and_kernel_loads(monkeypatch):
    stats = {
        "num_device_alloc": 7,
        "num_device_free": 3,
        "num_alloc_retries": 0,
        "num_sync_all_streams": 1,
    }
    _fake_counters(monkeypatch, stats)
    monitor = ContextSyncMonitor()
    assert monitor.check() == []  # not armed yet
    monitor._baseline = monitor._counters()
    assert monitor.check() == []
    stats["num_device_free"] = 5
    stats["num_alloc_retries"] = 1
    stats["num_device_alloc"] = 8
    _fake_counters(monkeypatch, stats)
    monkeypatch.setattr(
        context_sync.torch.cuda,
        "memory_snapshot",
        lambda: [{"address": 1, "total_size": 2**21, "stream": 7, "segment_pool_id": (0, 0)}],
    )
    monitor.name_stream(type("S", (), {"cuda_stream": 7})(), "decode")
    with inference_role("prefill"):
        monitor._on_kernel_load(None, None, "_some_kernel", {}, "hash")
    events = monitor.check()
    kinds = {kind for kind, _ in events}
    assert kinds == {
        "num_device_alloc",
        "num_device_free",
        "num_alloc_retries",
        "new_segments",
        "kernel_load",
    }
    assert dict(events)["new_segments"] == "2 MiB on decode"
    assert dict(events)["num_device_free"] == 2
    assert "_some_kernel (role prefill" in dict(events)["kernel_load"]
    # Reported once: the next check starts from the new counters.
    assert monitor.check() == []


def test_strict_monitor_raises(monkeypatch):
    stats = {"num_device_free": 0, "num_alloc_retries": 0, "num_sync_all_streams": 0}
    _fake_counters(monkeypatch, stats)
    monitor = ContextSyncMonitor(strict=True)
    monitor._baseline = monitor._counters()
    stats["num_sync_all_streams"] = 1
    _fake_counters(monkeypatch, stats)
    with pytest.raises(RuntimeError, match="num_sync_all_streams"):
        monitor.check()


def test_monitor_checks_at_most_every_interval(monkeypatch):
    stats = {"num_device_free": 0, "num_alloc_retries": 0, "num_sync_all_streams": 0}
    _fake_counters(monkeypatch, stats)
    monitor = ContextSyncMonitor(interval=3600)
    monitor._baseline = monitor._counters()
    monitor.maybe_check()
    stats["num_device_free"] = 1
    _fake_counters(monkeypatch, stats)
    assert monitor.maybe_check() == []
    assert dict(monitor.check()) == {"num_device_free": 1}


def _cluster_kernels(stream):
    """cuBLAS and TE GEMMs, which launch thread-block clusters on recent GPUs."""
    import transformer_engine.pytorch as te

    with torch.cuda.stream(stream):
        x = torch.randn(64, 1024, device="cuda", dtype=torch.bfloat16)
        w = torch.randn(1024, 2048, device="cuda", dtype=torch.bfloat16)
        x @ w
        te.Linear(1024, 2048, bias=False, params_dtype=torch.bfloat16, device="cuda")(x)
    stream.synchronize()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")
@pytest.mark.parametrize("small_share", [True, False])
def test_split_partitions_run_cluster_kernels(small_share):
    pytest.importorskip("cuda.bindings")
    pytest.importorskip("transformer_engine")
    from megatron.core.inference.coresident.green_context import split_device_sms

    total = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
    if torch.cuda.get_device_capability()[0] < 9 or total < 32:
        pytest.skip("requires green contexts with SM groups of 8")
    # The smallest share is a single SM group, either side of the split.
    first_sms = 8 if small_share else total - 8
    first, second = split_device_sms(first_sms)
    assert first.sm_count + second.sm_count == total
    assert (first.sm_count == 8) == small_share
    for partition in (first, second):
        _cluster_kernels(partition.stream)


def test_collective_grid_limit_is_per_role():
    from megatron.core.inference.communication.torch_symm_triton.kernel_config import (
        SYMM_MEM_KERNEL_CONFIG,
        CollectiveGridLimit,
        collective_block_limit,
    )

    default = SYMM_MEM_KERNEL_CONFIG.max_num_blocks
    assert collective_block_limit() == default
    assert collective_block_limit(16) == 16
    with inference_role("decode"):
        CollectiveGridLimit.max_blocks = 8
    with inference_role("prefill"):
        CollectiveGridLimit.max_blocks = 64
    try:
        with inference_role("decode"):
            assert collective_block_limit() == 8 and collective_block_limit(4) == 4
        with inference_role("prefill"):
            assert collective_block_limit() == 64
        assert collective_block_limit() == default
        # Each family has its own cap; others fall back to the role's.
        with inference_role("decode"):
            CollectiveGridLimit.family_blocks = {"ep": 8, "tp": 32}
            CollectiveGridLimit.max_blocks = 32
            assert collective_block_limit(family="ep") == 8
            assert collective_block_limit(64, "tp") == 32 and collective_block_limit(16, "tp") == 16
            assert collective_block_limit() == 32
        with inference_role("prefill"):
            assert collective_block_limit(family="tp") == 64
    finally:
        for role in ("decode", "prefill"):
            with inference_role(role):
                CollectiveGridLimit.max_blocks = None
                CollectiveGridLimit.family_blocks = None


def test_prefill_collective_blocks_leave_room_for_decode():
    from megatron.inference.coresident import (
        decode_collective_blocks,
        feasible_prefill_levels,
        prefill_collective_blocks,
    )

    total = 152
    decode = decode_collective_blocks(total, 32)
    assert decode == 8
    assert decode_collective_blocks(total, 128) == 32 and decode_collective_blocks(10, 128) == 5
    assert decode_collective_blocks(total, None) == 76
    # Decode on every SM: its spinners may sit in any prefill level.
    for sms in (16, 40, 72, 136, total):
        blocks = prefill_collective_blocks(sms, decode, [total])
        assert blocks + decode <= sms and blocks == min(sms - decode, 128)
    assert prefill_collective_blocks(8, decode, [total]) == 0
    # A decode partition disjoint from the level (its complement) does not constrain it,
    # but one that overlaps does.
    assert prefill_collective_blocks(112, decode, [40, total], disjoint_from=40) == 104
    assert prefill_collective_blocks(112, decode, [40, total]) == 32
    assert feasible_prefill_levels([8, 16, 24, 72, 144], [], total, 32) == [16, 24, 72, 144]
    assert feasible_prefill_levels([16, 40, 72], [], total, 128) == [40, 72]
