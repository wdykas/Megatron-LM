# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""CPU-only tests for how the dynamic engine loop treats waiting requests it cannot admit.

A waiting request that a step could not admit (e.g. pending KV handoffs hold every
recurrent-state slot) is not runnable work until capacity changes. Without that, the loop
steps again at once, admits nothing and spins; with expert parallelism, a blocked rank that
"steps" without running a forward misses its peers' collectives.
"""

import asyncio
import time
from types import SimpleNamespace

import pytest

from megatron.core.inference.engines.dynamic.loop import EngineLoopMixin, EngineState


class _Event:
    def record(self):
        pass

    def synchronize(self):
        pass


class FakeEngine(EngineLoopMixin):
    """Just enough engine state to run the loop, with a scripted admission rule."""

    def __init__(self, free_slots=0, waiting=1, peers_have_work=False, tp_ep_world_size=1):
        self.context = SimpleNamespace(
            total_request_count=0,
            paused_request_count=0,
            kv_block_allocator=SimpleNamespace(get_total_used=lambda: 0),
            mamba_metadata=SimpleNamespace(mamba_state_free_slot_count=free_slots),
            step_count=0,
            prefix_cache_lru_clock=0,
        )
        self.context.get_active_request_count = lambda: (
            self.context.total_request_count - self.context.paused_request_count
        )
        self.waiting_request_ids = list(range(waiting))
        self.pending_kv_import_count = 0
        self.pending_kv_push_count = 0
        self.pinned_handoff_block_count = 0
        self.has_admittable_kv_import = False
        self.state = EngineState.RUNNING
        self._cond = asyncio.Condition()
        self.controller = SimpleNamespace(dummy_forward=self._dummy_forward)
        self.step_start_event = _Event()
        self.step_end_event = _Event()
        self.tp_ep_world_size = tp_ep_world_size
        self.peers_have_work = peers_have_work
        self.rank = 1
        self._last_ep_consensus = (0, False)
        self._ep_consensus_loop_counter = 0
        self.ep_consensus_interval = 1  # establish consensus every pass, so passes are countable
        self.steps = 0
        self.no_op_steps = 0
        self.dummy_forwards = 0
        self.passes_with_global_work = 0

    # -- scripted model step: admit while a slot is free, else run no forward ---------------
    async def async_step(self):
        self.steps += 1
        mamba = self.context.mamba_metadata
        admitted = 0
        while self.waiting_request_ids and mamba.mamba_state_free_slot_count > 0:
            self.waiting_request_ids.pop(0)
            mamba.mamba_state_free_slot_count -= 1
            self.context.total_request_count += 1
            admitted += 1
        self._last_step_no_op = self.context.get_active_request_count() == 0
        self.no_op_steps += int(self._last_step_no_op)
        self.context.step_count += 1
        self._note_step_outcome()

    def _dummy_forward(self):
        self.dummy_forwards += 1

    # -- stubs for the coordinator loop -------------------------------------------------------
    def _poll_pending_kv_imports(self):
        return 0

    def _poll_pending_kv_pushes(self):
        return 0

    def schedule_requests(self):
        return 0

    def _collect_gc_while_idle(self):
        pass

    async def _ep_establish_consensus(self, local_work, signal_consensus=False):
        global_work = max(local_work, 1 if self.peers_have_work else 0)
        self.passes_with_global_work += int(global_work > 0)
        await asyncio.sleep(0)
        return global_work, False

    async def _world_barrier(self):
        pass

    async def shutdown(self):
        pass


async def _run_for(engine, coro, seconds):
    """Run an engine loop for a while next to a 1 ms ticker; return the ticker count."""
    ticks = 0

    async def ticker():
        nonlocal ticks
        while True:
            await asyncio.sleep(0.001)
            ticks += 1

    tick_task = asyncio.ensure_future(ticker())
    loop_task = asyncio.ensure_future(coro)
    await asyncio.sleep(seconds)
    if isinstance(engine, FakeEngine) and coro.__name__ == "run_engine_with_coordinator":
        engine.state = EngineState.STOPPING
        await asyncio.wait_for(loop_task, timeout=1.0)
    else:
        loop_task.cancel()
        await asyncio.gather(loop_task, return_exceptions=True)
    tick_task.cancel()
    await asyncio.gather(tick_task, return_exceptions=True)
    return ticks


def test_blocked_waiting_request_is_not_work_until_capacity_changes():
    engine = FakeEngine(free_slots=0)
    assert engine._local_runnable_work() == 1
    asyncio.run(engine.async_step())
    assert engine._last_step_no_op
    assert engine._local_runnable_work() == 0  # blocked, nothing changed
    engine.context.mamba_metadata.mamba_state_free_slot_count = 1  # a handoff released its slot
    assert engine._local_runnable_work() == 1
    asyncio.run(engine.async_step())
    assert not engine.waiting_request_ids and engine.context.get_active_request_count() == 1


def test_blocked_admission_is_retried_after_the_backstop_interval(monkeypatch):
    engine = FakeEngine(free_slots=0)
    asyncio.run(engine.async_step())
    assert engine._local_runnable_work() == 0
    now = time.monotonic()
    monkeypatch.setattr(time, "monotonic", lambda: now + engine._ADMISSION_RETRY_INTERVAL_S + 0.001)
    assert engine._local_runnable_work() == 1


def test_new_waiting_request_retries_admission():
    engine = FakeEngine(free_slots=0)
    asyncio.run(engine.async_step())
    assert engine._local_runnable_work() == 0
    engine.waiting_request_ids.append(99)
    assert engine._local_runnable_work() == 2


def test_run_engine_does_not_spin_while_admission_is_blocked():
    """EP=1: a blocked request with a pending transfer must not starve the event loop."""

    async def main():
        engine = FakeEngine(free_slots=0)
        engine.pending_kv_import_count = 1  # keeps run_engine's wait predicate true
        ticks = await _run_for(engine, engine.run_engine(), 0.2)
        return engine, ticks

    engine, ticks = asyncio.run(main())
    assert ticks > 50, f"event loop starved: {ticks} ticks in 200 ms"
    # One attempt, then retries only at the backstop interval (~10 in 200 ms), not thousands.
    assert engine.no_op_steps <= 0.2 / engine._ADMISSION_RETRY_INTERVAL_S + 3


def test_run_engine_admits_as_soon_as_a_slot_frees():
    async def main():
        engine = FakeEngine(free_slots=0)
        engine.pending_kv_import_count = 1
        task = asyncio.ensure_future(engine.run_engine())
        await asyncio.sleep(0.01)
        assert engine.waiting_request_ids
        engine.context.mamba_metadata.mamba_state_free_slot_count = 1
        engine.pending_kv_import_count = 0
        await asyncio.sleep(0.01)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        return engine

    engine = asyncio.run(main())
    assert not engine.waiting_request_ids


@pytest.mark.parametrize("blocked_rank_steps_first", [True, False])
def test_blocked_rank_joins_busy_peers_with_one_forward_per_pass(blocked_rank_steps_first):
    """EP>1, peers busy: every pass this rank runs exactly one forward (dummy if blocked)."""

    async def main():
        engine = FakeEngine(free_slots=0, peers_have_work=True, tp_ep_world_size=2)
        if not blocked_rank_steps_first:
            # Start already blocked: the rank never attempts admission until capacity changes.
            await engine.async_step()
            engine.dummy_forwards = engine.no_op_steps = engine.passes_with_global_work = 0
            engine.steps = 0
        ticks = await _run_for(engine, engine.run_engine_with_coordinator(), 0.1)
        return engine, ticks

    engine, ticks = asyncio.run(main())
    # Each pass with global work ran exactly one dummy forward (a no-op step plus a dummy
    # forward, or a dummy forward alone).
    assert engine.dummy_forwards == engine.passes_with_global_work
    assert engine.passes_with_global_work > 0
    assert ticks > 20, f"event loop starved: {ticks} ticks in 100 ms"


def test_all_blocked_ranks_go_idle_instead_of_running_dummy_forwards():
    """EP>1, no peer has model work and this rank is blocked: the group idles."""

    async def main():
        engine = FakeEngine(free_slots=0, peers_have_work=False, tp_ep_world_size=2)
        ticks = await _run_for(engine, engine.run_engine_with_coordinator(), 0.2)
        return engine, ticks

    engine, ticks = asyncio.run(main())
    # One admission attempt (plus backstop retries), each joined by one dummy forward; no
    # back-to-back dummy forwards in between.
    assert engine.dummy_forwards <= 0.2 / engine._ADMISSION_RETRY_INTERVAL_S + 3
    assert engine.dummy_forwards == engine.no_op_steps
    assert ticks > 50
