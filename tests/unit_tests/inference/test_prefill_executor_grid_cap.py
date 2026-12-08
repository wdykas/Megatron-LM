# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""The prefill executor's per-round collective grid cap.

A prefill round sets CollectiveGridLimit to its SM level's cap. A level without a cap
of its own must keep the cap the process set at startup: clearing it lets prefill's
spinning collectives take more blocks than fit beside decode's.
"""

import types

import pytest
import torch

from megatron.core.inference.communication.torch_symm_triton.kernel_config import (
    CollectiveGridLimit,
)
from megatron.core.inference.coresident.prefill_executor import PrefillExecutor, SmLevel


class _Channel:
    """Delivers `messages` to the executor, then None (engine stopped)."""

    def __init__(self, messages):
        self._messages = list(messages)
        self.sent = []

    def send(self, message):
        self.sent.append(message)

    def recv(self):
        return self._messages.pop(0) if self._messages else None


def _executor(levels, messages):
    executor = object.__new__(PrefillExecutor)
    executor.sm_levels = levels
    executor.lockstep_group = None
    executor._channel = _Channel(messages)
    executor._context_sync_monitor = None
    executor.context = types.SimpleNamespace(cuda_graph_set=None)
    executor._ready_wait = 0.0
    caps = []

    def prefill(wave):
        caps.append(CollectiveGridLimit.max_blocks)
        return None

    executor._prefill = prefill
    return executor, caps


@pytest.fixture
def process_cap():
    saved = CollectiveGridLimit.max_blocks
    CollectiveGridLimit.max_blocks = 24
    yield 24
    CollectiveGridLimit.max_blocks = saved


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
class TestRoundGridCap:

    def test_level_without_cap_keeps_process_cap(self, process_cap):
        # One level for the whole GPU, without a cap of its own.
        levels = [SmLevel(152, torch.cuda.current_stream())]
        executor, caps = _executor(levels, [(["wave"], 0, 128), (["wave"], 0, 64)])
        executor.run()
        assert caps == [process_cap, process_cap]
        assert CollectiveGridLimit.max_blocks == process_cap

    def test_levels_with_caps_set_their_own(self, process_cap):
        # Green contexts: each level carries the cap its graphs were captured with.
        stream = torch.cuda.current_stream()
        levels = [
            SmLevel(72, stream, collective_blocks=56),
            SmLevel(152, stream, collective_blocks=128),
        ]
        executor, caps = _executor(levels, [(["wave"], 0, 128), (["wave"], 1, 64)])
        executor.run()
        assert caps == [56, 128]
