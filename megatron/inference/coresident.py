# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Launch helpers for serving with co-resident prefill and decode on every GPU.

One process per GPU runs both roles (`serve_green`): the decode engine (HTTP serving,
scheduling, prefix cache, decode forwards) on the main thread and the prefill executor on
a worker thread, each launching into CUDA green contexts. The prefill model loads the
checkpoint; the decode model binds its tensors directly and owns the KV and
recurrent-state memory the executor writes. Each role has its own process groups, so
collectives never mix the roles. The prefill expert-parallel size divides the decode
one, which divides the GPU count. The two threads exchange prefill rounds over a
`ThreadChannel`.
"""

import logging
import math
import os
import sys
import threading
import traceback
from argparse import Namespace
from copy import copy
from dataclasses import dataclass
from typing import Callable, Optional, Sequence, Union

import torch
import torch.distributed as dist
from torch.utils._python_dispatch import TorchDispatchMode

from megatron.core.inference.config import (
    CudaGraphSizingDistribution,
    InferenceConfig,
    PrefillOffloadConfig,
)
from megatron.core.inference.engine_factory import build_dynamic_inference_engine
from megatron.core.inference.moe import InferenceGroupedGemmBackend
from megatron.core.inference.moe.trtllm_bf16 import fit_routing_to_sms
from megatron.core.inference.coresident.channel import ThreadChannel
from megatron.core.inference.coresident.context_sync import ContextSyncMonitor, connect_nccl_groups
from megatron.core.inference.coresident.green_context import (
    halving_sm_counts,
    sm_granularity,
    sm_partitions,
    split_device_sms,
    whole_device_partition,
)
from megatron.core.inference.coresident.ipc import (
    bind_decode_tensors,
    local_decode_weights,
    trtllm_expert_state,
)
from megatron.core.inference.coresident.prefill_executor import (
    PrefillExecutor,
    PrefillExecutorEngine,
    SmLevel,
    receive_engine_memory,
)
from megatron.core.inference.communication.torch_symm_triton.kernel_config import (
    SYMM_MEM_KERNEL_CONFIG,
    CollectiveGridLimit,
)
from megatron.core.inference.coresident.collective_calibration import (
    calibrate_decode_collective_blocks,
    calibrate_decode_tp_collective_blocks,
)
from megatron.core.inference.roles import inference_role, set_inference_role
from megatron.core.inference.shards import build_inference_pg_collection
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer.cuda_graphs import CudaGraphManager
from megatron.core.utils import get_pg_rank, unwrap_model
from megatron.inference.utils import (
    get_inference_config_from_model_and_args,
    get_model_builder,
    get_model_for_inference,
)
from megatron.training.global_vars import get_run_config, get_tokenizer

logger = logging.getLogger(__name__)



@dataclass(frozen=True)
class CoResidentLayout:
    """Rank layout of a co-resident launch, seen from one rank.

    The engine's expert-parallel groups are contiguous blocks of `decode_ep` GPUs, and
    its rank on GPU g serves a contiguous slice of the experts. The prefill rank on GPU
    g must own a superset of that slice so the engine can map its weights (see
    `prefill_device_order`); each block of GPUs holds `decode_ep // prefill_ep`
    prefill replicas.

    With tensor parallelism both roles use the same size, and a GPU's prefill rank must
    hold the same tensor-parallel shard as its engine rank, so the expert-parallel sizes
    must match: a smaller prefill size would move ranks across tensor-parallel groups.
    """

    gpus: int
    decode_ep: int
    prefill_ep: int
    tp: int
    gpu: int
    """Global index of this rank's GPU, which is also its engine rank."""
    role: str

    def __post_init__(self):
        if self.decode_ep % self.prefill_ep or self.gpus % self.decode_ep:
            raise ValueError(
                f"Prefill expert parallelism ({self.prefill_ep}) must divide the engine's "
                f"({self.decode_ep}), which must divide the GPU count ({self.gpus})"
            )
        if self.gpus % self.tp:
            raise ValueError("Tensor parallelism must divide the GPU count")
        if self.tp > 1 and self.prefill_ep != self.decode_ep:
            raise ValueError(
                "With tensor parallelism the prefill and engine expert-parallel sizes must match"
            )



def _check_parallelism(args: Namespace) -> None:
    if args.pipeline_model_parallel_size != 1:
        raise ValueError("Co-resident serving runs PP1")
    if args.expert_tensor_parallel_size != 1:
        raise ValueError("Co-resident serving runs expert tensor parallelism 1")


class _MetaFactories(TorchDispatchMode):
    """Redirect explicit CUDA factory calls in the model constructor to the meta device."""

    def __torch_dispatch__(self, op, types, args=(), kwargs=None):
        kwargs = dict(kwargs or {})
        if kwargs.get("device") is not None and torch.device(kwargs["device"]).type == "cuda":
            kwargs["device"] = torch.device("meta")
        return op(*args, **kwargs)


# Decode collectives (all-gather-v, reduce-scatter-v) stride over a step's tokens, one
# token per block per pass. Without a measurement (`feasible_prefill_levels`;
# serving measures, see `calibrate_decode_collective_blocks`), decode keeps a block per
# this many tokens of its largest step: at up to this many tokens per block (passes) the
# pair's latency stays within ~7% of the full grid's (28 vs 30 us at 128 tokens per rank,
# 32 blocks, docs of the decode-collectives benchmark); 8 blocks there doubled it.
TOKENS_PER_DECODE_COLLECTIVE_BLOCK = 4


def decode_collective_blocks(decode_sms: int, max_tokens: Optional[int]) -> int:
    """Grid cap of decode's spinning collectives beside a prefill role.

    Enough blocks for decode's largest step (`max_tokens` per rank, None for unknown) at
    `TOKENS_PER_DECODE_COLLECTIVE_BLOCK` tokens each, but at most half of decode's fewest
    SMs; prefill levels get what remains (`prefill_collective_blocks`). One cap serves
    every decode graph set: ranks may replay different sets, and a collective's ranks must
    launch the same grid.
    """
    limit = min(SYMM_MEM_KERNEL_CONFIG.max_num_blocks, max(1, decode_sms // 2))
    if max_tokens is None:
        return limit
    return max(1, min(limit, -(-max_tokens // TOKENS_PER_DECODE_COLLECTIVE_BLOCK)))


def prefill_collective_blocks(
    prefill_sms: int, decode_blocks: int, decode_sms: Sequence[int], disjoint_from: int = 0
) -> int:
    """Grid cap of prefill's spinning collectives on a level of `prefill_sms` SMs, or 0 if
    the level cannot run beside decode without risking a cross-role deadlock.

    Every block of these collectives spins until its peers on the other GPUs arrive, so
    the two roles' spinning blocks must always fit together; then none waits for a slot
    held by the other role's spinners, and compute blocks retire. Counting one block per
    SM (what any launchable block gets once an SM's other blocks retire): beside a decode
    level of q SMs that overlaps this level, decode's `decode_blocks` spinners may sit in
    this level's SMs and prefill's in decode's, so `P + decode_blocks <= min(p, q)`. The
    decode level `disjoint_from` (the partition this level complements, 0 for none)
    shares no SMs, so it only needs `P <= p`. `decode_sms` lists every decode level,
    the whole GPU included.
    """
    blocks = prefill_sms
    for decode_level in decode_sms:
        if decode_level != disjoint_from:
            blocks = min(blocks, min(prefill_sms, decode_level) - decode_blocks)
    return max(0, min(blocks, SYMM_MEM_KERNEL_CONFIG.max_num_blocks))


def feasible_prefill_levels(
    prefill_sms: Sequence[int],
    decode_sms: Sequence[int],
    total_sms: int,
    decode_max_tokens: Optional[int] = None,
) -> list:
    """The prefill levels (SM counts) that can run beside the decode levels without risking a
    cross-role collective deadlock (see `prefill_collective_blocks`), for SM policies that
    generate levels; `decode_max_tokens` is decode's largest step per rank (its max
    requests), None for unknown."""
    decode_levels = sorted(set(decode_sms) | {total_sms})
    decode_blocks = decode_collective_blocks(decode_levels[0], decode_max_tokens)
    return [
        sms
        for sms in prefill_sms
        if prefill_collective_blocks(sms, decode_blocks, decode_levels) > 0
    ]


# ---------------------------------------------------------------------------
# Green contexts: both roles in one process per GPU
# ---------------------------------------------------------------------------


@dataclass
class GreenGroups:
    """Both roles' process groups in a green-context world of one rank per GPU.

    Every group is the role's own: the two roles' collectives may run at the same time,
    so they never share a communicator, even where they connect the same ranks.
    """

    decode: ProcessGroupCollection
    """The engine's model-parallel groups (contiguous expert-parallel blocks)."""
    prefill: ProcessGroupCollection
    """The prefill model's groups. Its expert-parallel groups interleave within each
    engine block, so every GPU's prefill shard holds the experts of its engine shard."""
    engine_group: dist.ProcessGroup
    """Every rank, for the engine's coordinator."""
    checkpoint_group: dist.ProcessGroup
    """Every rank, for the prefill model's checkpoint load."""
    lockstep: Optional[dist.ProcessGroup]
    """Gloo group of the prefill executors that run collectives together; None alone."""
    agreement: Optional[dist.ProcessGroup] = None
    """Gloo group of every rank, for the prefill threads to agree on startup choices."""


def assign_green_rank(decode_ep: int, prefill_ep: int, tp: int) -> CoResidentLayout:
    """This torchrun worker's place in a green-context launch (one worker per GPU)."""
    world = int(os.environ["WORLD_SIZE"])
    return CoResidentLayout(world, decode_ep, prefill_ep, tp, int(os.environ["RANK"]), "green")


def build_green_groups(layout: CoResidentLayout) -> GreenGroups:
    """Create both roles' process groups; collective over the world."""
    gpus, tp = layout.gpus, layout.tp
    replicas = layout.decode_ep // layout.prefill_ep

    def collection(ep, interleave):
        return build_inference_pg_collection(
            gpus,
            tp_size=tp,
            pp_size=1,
            cp_size=1,
            ep_size=ep,
            expt_tp_size=1,
            expert_interleave=interleave,
        )

    decode = collection(layout.decode_ep, 1)
    prefill = collection(layout.prefill_ep, replicas)
    # The placement `prefill_device_order` describes.
    if get_pg_rank(prefill.ep) != layout.gpu % layout.decode_ep // replicas:
        raise RuntimeError("Prefill expert-parallel groups do not cover the engine's experts")
    engine_group = dist.new_group(list(range(gpus)))
    checkpoint_group = dist.new_group(list(range(gpus)))
    if replicas > 1:
        # TP1: the executors of one prefill expert-parallel group run collectives together.
        members = [
            [block + expert * replicas + replica for expert in range(layout.prefill_ep)]
            for block in range(0, gpus, layout.decode_ep)
            for replica in range(replicas)
        ]
    else:
        size = math.lcm(tp, layout.prefill_ep)
        members = [list(range(start, start + size)) for start in range(0, gpus, size)]
    lockstep = None
    if len(members[0]) > 1:
        lockstep, _ = dist.new_subgroups_by_enumeration(members, backend="gloo")
    # Both roles' communicators exist before either serves (see `connect_nccl_groups`).
    connect_nccl_groups([decode, prefill, engine_group, checkpoint_group])
    agreement = dist.new_group(list(range(gpus)), backend="gloo")
    return GreenGroups(decode, prefill, engine_group, checkpoint_group, lockstep, agreement)


def _use_stream(stream: torch.cuda.Stream) -> None:
    """Run this thread's CUDA work, including graph capture, on `stream`, after the work
    already queued on the thread's current stream (the next work reads its results)."""
    stream.wait_stream(torch.cuda.current_stream())
    torch.cuda.set_stream(stream)
    # The capture stream fixes the SMs a graph replays on; see `green_context`.
    CudaGraphManager.global_capture_stream = stream


def _largest_prefill_graph(context) -> Optional[int]:
    """Token count of the largest CUDA graph that serves steps with prompt tokens."""
    return max(
        (
            dims.token_count
            for dims in context.cuda_graph_batch_dimensions_list
            if dims.prefill_req_count > 0
        ),
        default=None,
    )


def _all_ranks_have(free_bytes: int, group: dist.ProcessGroup) -> bool:
    """Whether every rank of `group` has `free_bytes` of device memory free."""
    free = torch.tensor([torch.cuda.mem_get_info()[0]], dtype=torch.int64)
    dist.all_reduce(free, op=dist.ReduceOp.MIN, group=group)
    return int(free) >= free_bytes


def _run_green_prefill(
    args, layout, groups, channel, levels, prefill_graphs, monitor, fit_levels=False
) -> None:
    """The prefill thread: load the checkpoint, share it and serve prefill waves on the
    `SmLevel`s `levels` (the last, the default graph set, the largest), with
    `prefill_graphs` evenly spaced prefill CUDA graph sizes (None: the server's). With
    `fit_levels`, serves only the largest levels whose graph sets fit in memory."""
    set_inference_role("prefill")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    _use_stream(levels[-1].stream)
    model = get_model_for_inference(
        pg_collection=groups.prefill, checkpoint_group=groups.checkpoint_group
    )
    model = unwrap_model(model).eval()
    tensors, _ = local_decode_weights(model, layout.gpu % layout.decode_ep, layout.decode_ep)
    torch.cuda.synchronize()
    # Packing the expert stacks freed the per-expert checkpoint storage on this thread's
    # stream; the engine allocates the KV memory on its own stream, which cannot reuse it.
    torch.cuda.empty_cache()
    channel.send((tensors, trtllm_expert_state(model), get_pg_rank(groups.prefill.tp)))
    config = get_inference_config_from_model_and_args(model, args)
    config.pg_collection = groups.prefill
    # A device allocation while serving can synchronize the GPU's other role.
    config.preallocate_step_temporaries = True
    if config.use_cuda_graphs_for_non_decode_steps:
        if config.max_tokens is not None and not config.cuda_graph_all_prefills:
            # Waves never exceed the largest prefill CUDA graph (below), so size the step
            # buffers for it: the MoE dispatch buffers scale with max_tokens x EP x top-k,
            # and every graph set holds its own.
            config.max_tokens = min(
                config.max_tokens, max(config.cuda_graph_max_tokens, config.max_requests or 0)
            )
        if prefill_graphs and config.num_cuda_graphs is not None:
            # Every wave replays the smallest graph that holds it. Wave sizes vary
            # continuously, so evenly spaced sizes bound the padding by one step instead of
            # up to half the wave, as an exponential ladder does.
            config.cuda_graph_sizing_distribution = CudaGraphSizingDistribution.LINEAR
            config.num_cuda_graphs = prefill_graphs
    arenas, ready = receive_engine_memory(channel)
    reserved = torch.cuda.memory_reserved()
    # Each level's graphs capture its collective grid cap.
    CollectiveGridLimit.max_blocks = levels[-1].collective_blocks
    torch.cuda.reset_peak_memory_stats()
    engine = build_dynamic_inference_engine(
        model=model,
        tokenizer=get_tokenizer(),
        inference_config=config,
        engine_cls=PrefillExecutorEngine,
        shared_cache=arenas,
    )
    logger.info(
        "Prefill engine with its default CUDA graph set: %.2f GiB",
        (torch.cuda.memory_reserved() - reserved) / 2**30,
    )
    # Building the engine captured the last level's graphs; every other level replays
    # its own, captured on its stream. With `fit_levels`, levels are captured from the
    # largest down while the memory the last capture took at its peak is free on every
    # rank, and the rest are dropped.
    needed = torch.cuda.max_memory_reserved() - reserved
    captured = [levels[-1]]
    for level in reversed(levels[:-1]):
        if fit_levels and not _all_ranks_have(needed, groups.agreement):
            break
        _use_stream(level.stream)
        engine.context.cuda_graph_set = level.graph_set
        CollectiveGridLimit.max_blocks = level.collective_blocks
        reserved = torch.cuda.memory_reserved()
        torch.cuda.reset_peak_memory_stats()
        engine.create_cuda_graphs()
        needed = torch.cuda.max_memory_reserved() - reserved
        logger.info(
            "Prefill CUDA graphs for the %d-SM partition: %.2f GiB (peak %.2f GiB)",
            level.sms,
            (torch.cuda.memory_reserved() - reserved) / 2**30,
            needed / 2**30,
        )
        captured.append(level)
    levels = sorted(captured, key=lambda level: level.sms)
    engine.context.cuda_graph_set = levels[-1].graph_set
    _use_stream(levels[-1].stream)
    # Waves no larger than the largest prefill graph never run eagerly, so this thread
    # spends little time holding the interpreter lock.
    wave_tokens = _largest_prefill_graph(engine.context)
    if wave_tokens is None:
        logger.warning("No CUDA graph serves prefill steps: prefill waves run eagerly")
    print(
        f"green prefill rank={layout.gpu}: SM levels {[level.sms for level in levels]}, "
        f"waves of up to {wave_tokens} tokens",
        flush=True,
    )
    PrefillExecutor(
        engine,
        channel,
        ready,
        groups.lockstep,
        max_wave_tokens=wave_tokens,
        wait_on_host=True,
        sm_levels=levels,
        context_sync_monitor=monitor,
    ).run()


def _prefill_thread_main(*args) -> None:
    try:
        with torch.no_grad():
            _run_green_prefill(*args)
    except BaseException:
        # The engine would wait for this thread forever: stop the process.
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)


def build_green_engine(
    args: Namespace,
    layout: CoResidentLayout,
    groups: GreenGroups,
    channel: ThreadChannel,
    drain_time: float = 0.2,
    decode_partitions: Optional[dict] = None,
    sm_scheduler: Optional[Callable] = None,
) -> tuple[torch.nn.Module, InferenceConfig]:
    """The engine's model, over the prefill thread's weights, and its config."""
    _check_parallelism(args)
    pgs = groups.decode
    if get_pg_rank(pgs.ep) != layout.gpu % layout.decode_ep:
        raise ValueError("The engine's expert-parallel groups must be contiguous GPU blocks")
    tensors, trtllm_state, tp_rank = channel.recv()
    if tp_rank != get_pg_rank(pgs.tp):
        raise ValueError("The prefill model on this GPU holds another tensor-parallel shard")
    decode_args = copy(args)
    decode_args.perform_initialization = False
    decode_args.init_model_with_meta_device = True
    builder = get_model_builder(decode_args, get_run_config().tokenizer, pg_collection=pgs)
    with _MetaFactories(), torch.device("meta"):
        model = builder.build_model(pg_collection=pgs)
    model = bind_decode_tensors(model, tensors, trtllm_state)
    del tensors
    config = get_inference_config_from_model_and_args(model, args)
    config.pg_collection = pgs
    # A device allocation while serving can synchronize the GPU's other role.
    config.preallocate_step_temporaries = True
    config.prefill_offload = PrefillOffloadConfig(
        channel=channel,
        engine_group=groups.engine_group,
        prefill_drain_time=drain_time,
        decode_partitions=decode_partitions or {},
        sm_scheduler=sm_scheduler,
    )
    return model, config


def _decode_collective_grids(
    args, groups, max_tokens, decode_fewest_sms, prefill_fewest_sms, tolerance_us
) -> dict:
    """Grid caps of decode's spinning collectives, per family ("ep", "tp"; see
    `CollectiveGridLimit`). Each family whose group spans ranks is measured at its own
    messages for decode's largest step (`calibrate_decode_collective_blocks`,
    `calibrate_decode_tp_collective_blocks`): the smallest grid within `tolerance_us` of the
    most decode may have, which is no more blocks than its largest step's tokens and half
    of its fewest SMs and, with `prefill_fewest_sms` (fixed prefill levels), one fewer than
    the smallest level's SMs, so every level keeps room. Without a measurement the grid is
    derived from the tokens (`decode_collective_blocks`). Generated levels pass None and are
    filtered by the result instead. Decode runs one collective at a time, so its spinning
    blocks never exceed the largest of the caps."""
    ep, tp = groups.decode.ep, groups.decode.tp
    if not max_tokens or not any(group is not None and group.size() > 1 for group in (ep, tp)):
        return {"ep": decode_collective_blocks(decode_fewest_sms, max_tokens)}
    limit = min(SYMM_MEM_KERNEL_CONFIG.max_num_blocks, max_tokens, max(1, decode_fewest_sms // 2))
    if prefill_fewest_sms is not None:
        limit = min(limit, max(1, prefill_fewest_sms - 1))
    grids = {}
    with inference_role("decode"):
        if ep is not None and ep.size() > 1:
            grids["ep"] = calibrate_decode_collective_blocks(
                ep,
                groups.engine_group,
                max_tokens,
                getattr(args, "moe_latent_size", None) or args.hidden_size,
                args.moe_router_topk,
                limit,
                tolerance_us,
            )
        if tp is not None and tp.size() > 1:
            grids["tp"] = calibrate_decode_tp_collective_blocks(
                tp, groups.engine_group, max_tokens, args.hidden_size, limit, tolerance_us
            )
    return grids


def serve_green(
    args: Namespace,
    layout: CoResidentLayout,
    groups: GreenGroups,
    serve_fn,
    decode_sms: Sequence[int] = (),
    prefill_sms: Union[Sequence[int], str] = (),
    sm_scheduler: Optional[Callable] = None,
    switch_interval: Optional[float] = None,
    drain_time: float = 0.2,
    prefill_graphs: Optional[int] = None,
    prefill_whole_gpu: bool = False,
    decode_collective_tolerance_us: float = 2.0,
) -> None:
    """Serve with the engine on this thread and the prefill executor on a worker thread.

    The engine runs on an ordinary stream over every SM, and with `prefill_whole_gpu`
    prefill rounds run on the whole GPU while no decode request runs. Otherwise the
    engine's SM scheduler (see
    `megatron.core.inference.coresident.sm_scheduler`; `sm_scheduler` builds it, default
    `default_sm_scheduler(drain_time)`) picks the SMs of each step and round among CUDA
    green contexts: with `decode_sms`, disjoint pairs of a decode partition of each count
    and a prefill partition of the remaining SMs, so decode steps beside a round replay
    graphs confined to their partition; with `prefill_sms`, prefill partitions of each
    count while decode steps use every SM. `prefill_sms="auto"` derives those counts from
    the device (the largest partition that leaves decode one SM group and its halvings),
    adds the whole GPU, and keeps the largest levels whose graph sets fit in memory on
    every rank. With `prefill_graphs`, prefill captures that
    many evenly spaced CUDA graph sizes. `serve_fn(args, model, config)` serves HTTP
    requests until the server stops. `switch_interval` sets the interpreter's thread
    switch interval, which bounds how long one thread's Python can delay the other's.
    `decode_collective_tolerance_us` is how much slower than with the most blocks it may
    have decode's spinning collectives may run with the fewest blocks, which leave prefill's
    the most room (see `calibrate_decode_collective_blocks`).
    """
    _check_parallelism(args)
    if bool(decode_sms) == bool(prefill_sms):
        raise ValueError("Confine either decode (decode_sms) or prefill (prefill_sms)")
    # "auto": prefill levels from the device's SM count and partition granularity, those
    # that can run beside decode and fit in memory, with the whole GPU while no decode
    # request runs.
    fit_levels = prefill_sms == "auto"
    total = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
    max_tokens = getattr(args, "inference_dynamic_batching_max_requests", None)
    decode_blocks = None
    if fit_levels:
        # Decode runs on every SM. Measure its collective grid first, then keep the levels
        # with room for prefill's collectives beside that grid.
        total_sms, granularity = sm_granularity()
        candidates = halving_sm_counts(total_sms, granularity)
        decode_grids = _decode_collective_grids(
            args, groups, max_tokens, total, None, decode_collective_tolerance_us
        )
        decode_blocks = max(decode_grids.values())
        prefill_sms = [
            sms for sms in candidates if prefill_collective_blocks(sms, decode_blocks, [total]) > 0
        ]
        prefill_whole_gpu = True
    if switch_interval is not None:
        sys.setswitchinterval(switch_interval)
    decode_partitions = {}
    prefill_partitions = []
    if decode_sms:
        for count in sorted(set(decode_sms)):
            decode_partition, prefill_partition = split_device_sms(count)
            decode_partitions[decode_partition.sm_count] = decode_partition.stream
            prefill_partitions.append(prefill_partition)
    else:
        prefill_partitions = sm_partitions(sorted(set(prefill_sms)))
    # Prefill captures a graph set per partition, named by its SM count; the whole GPU
    # uses the default set.
    levels = [
        SmLevel(partition.sm_count, partition.stream, graph_set=partition.sm_count)
        for partition in sorted(prefill_partitions, key=lambda partition: partition.sm_count)
    ]
    if prefill_whole_gpu:
        # Its own work queues, like every other role stream (see whole_device_partition).
        levels.append(SmLevel(total, whole_device_partition().stream))
    # The largest level captures the default graph set.
    levels[-1].graph_set = None
    # Before either role captures CUDA graphs: the caps are part of the captured grids.
    decode_levels = sorted(decode_partitions) + [total]
    if decode_blocks is None:
        decode_grids = _decode_collective_grids(
            args,
            groups,
            max_tokens,
            decode_levels[0],
            min(level.sms for level in levels),
            decode_collective_tolerance_us,
        )
        decode_blocks = max(decode_grids.values())
    with inference_role("decode"):
        CollectiveGridLimit.family_blocks = decode_grids
        # Families without a cap of their own (e.g. ordered reductions) get the largest.
        CollectiveGridLimit.max_blocks = decode_blocks
    complements = {total - sms: sms for sms in decode_partitions}
    for level in levels:
        level.collective_blocks = prefill_collective_blocks(
            level.sms, decode_blocks, decode_levels, complements.get(level.sms, 0)
        )
    infeasible = [level.sms for level in levels if level.collective_blocks == 0]
    if infeasible:
        raise ValueError(
            f"Prefill levels of {infeasible} SMs leave no room for prefill's collectives beside "
            f"decode's {decode_blocks} blocks; drop them (see feasible_prefill_levels)"
        )
    if (
        InferenceGroupedGemmBackend.from_config(args.inference_grouped_gemm_backend)
        == InferenceGroupedGemmBackend.TRTLLM_BF16_ROUTED
    ):
        fit_routing_to_sms(min([total, *decode_partitions, *(level.sms for level in levels)]), total)
    print(
        f"green rank={layout.gpu}: decode SMs {sorted(decode_partitions) + [total]}, "
        f"prefill SMs {[level.sms for level in levels]}, "
        f"collective blocks decode {decode_grids}, prefill "
        f"{[level.collective_blocks for level in levels]}, "
        f"switch interval {sys.getswitchinterval() * 1e6:.0f} us",
        flush=True,
    )
    check = os.environ.get("MCORE_INFERENCE_CONTEXT_SYNC_CHECK", "warn")
    if check not in ("off", "warn", "strict", "trace"):
        raise ValueError("MCORE_INFERENCE_CONTEXT_SYNC_CHECK must be off, warn, strict or trace")
    monitor = None
    if check != "off":
        monitor = ContextSyncMonitor(strict=check == "strict", trace=check == "trace")
    # Decode runs on every SM, with work queues of its own (see whole_device_partition).
    decode_stream = whole_device_partition().stream
    if monitor is not None:
        monitor.name_stream(decode_stream, "the decode stream")
        for sms, stream in decode_partitions.items():
            monitor.name_stream(stream, f"the {sms}-SM decode stream")
        for level in levels:
            monitor.name_stream(level.stream, f"the {level.sms}-SM prefill stream")
    engine_end, prefill_end = ThreadChannel.pair()
    thread = threading.Thread(
        target=_prefill_thread_main,
        args=(args, layout, groups, prefill_end, levels, prefill_graphs, monitor, fit_levels),
        name="prefill",
        daemon=True,
    )
    thread.start()
    set_inference_role("decode")
    _use_stream(decode_stream)
    serve_fn(
        args,
        *build_green_engine(
            args, layout, groups, engine_end, drain_time, decode_partitions, sm_scheduler
        ),
    )
    thread.join(timeout=60)
