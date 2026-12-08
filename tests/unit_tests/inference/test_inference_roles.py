# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Per-role inference state, the in-process co-resident channel and green-mode groups."""

import threading

import pytest
import torch

from megatron.core import parallel_state
from megatron.core.inference.coresident.channel import ThreadChannel
from megatron.core.inference.coresident.ipc import prefill_device_order
from megatron.core.inference.roles import (
    RoleScopedMeta,
    get_inference_role,
    inference_role,
    role_thread_context,
    set_inference_role,
)
from megatron.core.inference.symmetric_memory import SymmetricMemoryManager
from megatron.core.transformer.cuda_graphs import CudaGraphManager, _CudagraphGlobalRecord
from megatron.core.transformer.moe.token_dispatcher_inference import (
    InferenceAllGatherDispatcherBase,
    NVLSAllGatherVDispatcher,
)
from tests.unit_tests.test_utilities import Utils


class _Base(metaclass=RoleScopedMeta):
    value = 1
    shared = "shared"
    registry: dict = {}
    _role_scoped = ("value", "registry")


class _Derived(_Base):
    own = None
    _role_scoped = ("own",)


def test_roles_keep_their_own_values():
    with inference_role("decode"):
        assert _Base.value == 1 and _Base.registry == {}
        _Base.value = 2
        _Base.registry["k"] = "decode"
        _Derived.own = "decode"
    with inference_role("prefill"):
        assert _Base.value == 1 and _Base.registry == {} and _Derived.own is None
        _Base.value = 3
    # The default (no role) is the class attribute itself, untouched by any role.
    assert get_inference_role() is None
    assert _Base.value == 1 and _Base.registry == {} and _Derived.own is None
    assert "value" in vars(_Base) and vars(_Base)["value"] == 1
    with inference_role("decode"):
        # Inherited scoping: the subclass reads its base's per-role value.
        assert _Derived.value == 2 and _Base.registry == {"k": "decode"}
        del _Base.value
        assert _Base.value == 1
        # Attributes that are not role-scoped stay shared.
        assert _Base.shared == "shared"


def test_roles_never_share_container_members():
    """Regression: a shallow-copied WeakSet shares its storage, so CUDA graph runners one
    role captured showed up in every role's `captured_runners`."""

    class Member:
        pass

    members = [Member(), Member()]
    with inference_role("decode"):
        _CudagraphGlobalRecord.captured_runners.add(members[0])
    with inference_role("prefill"):
        assert members[0] not in _CudagraphGlobalRecord.captured_runners
        _CudagraphGlobalRecord.captured_runners.add(members[1])
    with inference_role("decode"):
        assert set(_CudagraphGlobalRecord.captured_runners) == {members[0]}
        _CudagraphGlobalRecord.captured_runners.clear()
    with inference_role("prefill"):
        _CudagraphGlobalRecord.captured_runners.clear()
    assert not set(_CudagraphGlobalRecord.captured_runners) & set(members)


def test_role_is_per_thread():
    seen = {}

    def worker():
        set_inference_role("prefill")
        _Base.value = 7
        seen["worker"] = _Base.value

    with inference_role("decode"):
        thread = threading.Thread(target=worker)
        thread.start()
        thread.join()
        assert get_inference_role() == "decode"
        assert _Base.value != 7
    assert seen["worker"] == 7 and _Base.value == 1


def test_threads_started_for_a_role_inherit_it():
    assert role_thread_context() is None
    seen = {}

    def worker(enter):
        enter()
        seen["role"] = get_inference_role()
        seen["stream"] = torch.cuda.current_stream()

    stream = torch.cuda.Stream()
    with inference_role("decode"), torch.cuda.stream(stream):
        thread = threading.Thread(target=worker, args=(role_thread_context(),))
    thread.start()
    thread.join()
    assert seen == {"role": "decode", "stream": stream}


def test_no_role_attribute_assignment_is_unchanged(monkeypatch):
    # Patching tools that set class attributes keep working without a role.
    monkeypatch.setattr(_Base, "value", 5)
    assert _Base.value == 5
    with inference_role("decode"):
        assert _Base.value == 1


def test_inference_singletons_are_role_scoped():
    sentinel = object()
    with inference_role("prefill"):
        SymmetricMemoryManager._buffers["ep_agv_h"] = sentinel
        NVLSAllGatherVDispatcher._per_rank_worst_case_token_count = 8192
        InferenceAllGatherDispatcherBase._host_valid_tokens_estimate = 11
        CudaGraphManager.global_mempool = ("prefill", 0)
        _CudagraphGlobalRecord.cudagraph_inference_record.append(sentinel)
    with inference_role("decode"):
        assert "ep_agv_h" not in SymmetricMemoryManager._buffers
        assert NVLSAllGatherVDispatcher._per_rank_worst_case_token_count == 2048
        assert InferenceAllGatherDispatcherBase._host_valid_tokens_estimate is None
        assert CudaGraphManager.global_mempool is None
        assert _CudagraphGlobalRecord.cudagraph_inference_record == []
    assert sentinel not in _CudagraphGlobalRecord.cudagraph_inference_record
    assert SymmetricMemoryManager._buffers.get("ep_agv_h") is not sentinel
    with inference_role("prefill"):
        assert SymmetricMemoryManager._buffers["ep_agv_h"] is sentinel
        SymmetricMemoryManager.destroy()
        NVLSAllGatherVDispatcher._per_rank_worst_case_token_count = 2048
        InferenceAllGatherDispatcherBase._host_valid_tokens_estimate = None
        CudaGraphManager.global_mempool = None
        _CudagraphGlobalRecord.cudagraph_inference_record = []


def test_global_memory_buffer_is_role_scoped(monkeypatch):
    default = parallel_state.GlobalMemoryBuffer()
    monkeypatch.setattr(parallel_state, "_GLOBAL_MEMORY_BUFFER", default)
    monkeypatch.setattr(parallel_state, "_ROLE_MEMORY_BUFFERS", {})
    assert parallel_state.get_global_memory_buffer() is default
    with inference_role("decode"):
        decode = parallel_state.get_global_memory_buffer()
        assert decode is not default and parallel_state.get_global_memory_buffer() is decode
    with inference_role("prefill"):
        assert parallel_state.get_global_memory_buffer() not in (default, decode)


def test_thread_channel():
    engine, executor = ThreadChannel.pair()
    reply = engine.recv_async()
    assert not reply.done()
    tensor = torch.arange(4)
    # Objects cross by reference, tensors and events as themselves.
    assert engine.share(tensor) is tensor and executor.open(tensor) is tensor
    assert engine.share_tokens(tensor) is tensor

    def serve():
        wave = executor.recv()
        executor.send([t * 2 for t in wave])

    thread = threading.Thread(target=serve)
    thread.start()
    engine.send([1, 2])
    assert reply.result() == [2, 4] and reply.done()
    thread.join()


@pytest.mark.skipif(Utils.world_size % 4, reason="needs a multiple of 4 ranks")
@pytest.mark.parametrize("decode_ep,prefill_ep", [(4, 2), (4, 1), (2, 1)])
def test_interleaved_expert_groups_match_prefill_placement(decode_ep, prefill_ep):
    """Green mode's prefill expert-parallel groups hold, on every GPU, the experts of the
    engine shard there: the placement `prefill_device_order` describes."""
    from megatron.core.inference.shards import build_inference_pg_collection
    from megatron.core.utils import get_pg_rank

    Utils.initialize_model_parallel()
    try:
        world = Utils.world_size
        replicas = decode_ep // prefill_ep
        pgc = build_inference_pg_collection(
            world,
            tp_size=1,
            pp_size=1,
            cp_size=1,
            ep_size=prefill_ep,
            expt_tp_size=1,
            expert_interleave=replicas,
        )
        rank = torch.distributed.get_rank()
        block, slot = divmod(rank, decode_ep)
        order = prefill_device_order(prefill_ep, decode_ep)
        replica, expert_rank = divmod(order.index(slot), prefill_ep)
        assert get_pg_rank(pgc.ep) == expert_rank == slot // replicas
        expected = [
            block * decode_ep + order[replica * prefill_ep + e] for e in range(prefill_ep)
        ]
        assert torch.distributed.get_process_group_ranks(pgc.ep) == expected
        # Expert data parallelism: every GPU holding the same experts.
        assert sorted(torch.distributed.get_process_group_ranks(pgc.expt_dp)) == sorted(
            r for r in range(world) if r % decode_ep // replicas == slot // replicas
        )
        # Inference has no GTP rematerialization: the full data-distribution groups are the
        # data-parallel ones, so checkpointing tells the expert-DP replicas apart.
        assert pgc.expt_dp_gtp_remat is pgc.expt_dp
        assert pgc.dp_cp_gtp_remat is pgc.dp_cp and pgc.dp_gtp_remat is pgc.dp
    finally:
        Utils.destroy_model_parallel()
