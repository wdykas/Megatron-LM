# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Launch helpers for serving with co-resident prefill and decode ranks on CUDA MPS.

One `torch.distributed` world runs two processes on every GPU: an engine rank
(HTTP serving, scheduling, prefix cache, decode forwards) and a prefill rank. Global
ranks `[0, G)` are the engine ranks, one per GPU in GPU order; ranks `[G, 2G)` are the
prefill ranks. Each role has its own process groups, so collectives never mix two
processes of one GPU. The prefill ranks' expert-parallel size divides the engine's,
which divides the GPU count G. The prefill rank loads the checkpoint; the engine rank
maps its weights and allocates the KV and recurrent-state memory the prefill rank then
maps. The two ranks of a GPU exchange handles and prefill rounds over a `PairChannel`.
"""

import math
import os
from argparse import Namespace
from dataclasses import dataclass
from datetime import timedelta
from typing import Optional

import torch
import torch.distributed as dist
from torch.utils._python_dispatch import TorchDispatchMode

from megatron.core.inference.config import InferenceConfig, PrefillOffloadConfig
from megatron.core.inference.engine_factory import build_dynamic_inference_engine
from megatron.core.inference.mps.channel import PairChannel
from megatron.core.inference.mps.ipc import (
    bind_decode_weights,
    export_decode_weights,
    prefill_device_order,
    verify_mps_client,
)
from megatron.core.inference.mps.prefill_executor import (
    PrefillExecutor,
    PrefillExecutorEngine,
    receive_engine_memory,
)
from megatron.core.inference.shards import build_inference_pg_collections_for_shards
from megatron.core.inference.shards_spec import InferenceShardSpec
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.utils import get_pg_rank, unwrap_model
from megatron.inference.utils import (
    get_inference_config_from_model_and_args,
    get_model_builder,
    get_model_for_inference,
)
from megatron.training.global_vars import get_run_config, get_tokenizer

# Covers the engine rank waiting while its prefill rank loads the checkpoint and
# captures its CUDA graphs.
PAIR_TIMEOUT = timedelta(hours=1)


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

    def prefill_rank(self, gpu: int) -> int:
        """Global rank of the prefill process on GPU `gpu`."""
        block, slot = divmod(gpu, self.decode_ep)
        order = prefill_device_order(self.prefill_ep, self.decode_ep)
        return self.gpus + block * self.decode_ep + order.index(slot)


def assign_coresident_rank(role: str, decode_ep: int, prefill_ep: int, tp: int) -> CoResidentLayout:
    """Place this torchrun worker in the co-resident layout.

    Call before `torch.distributed` initializes. torchrun starts two workers per GPU;
    this sets `RANK` to the worker's place in the layout and `LOCAL_RANK` to its GPU.
    """
    local_world = int(os.environ["LOCAL_WORLD_SIZE"])
    world = int(os.environ["WORLD_SIZE"])
    if local_world % 2 or world % local_world:
        raise ValueError("Co-resident serving starts two workers per GPU on every node")
    per_node = local_world // 2
    local_gpu = int(os.environ["LOCAL_RANK"]) % per_node
    gpu = int(os.environ["GROUP_RANK"]) * per_node + local_gpu
    layout = CoResidentLayout(world // 2, decode_ep, prefill_ep, tp, gpu, role)
    os.environ["RANK"] = str(gpu if role == "decode" else layout.prefill_rank(gpu))
    os.environ["LOCAL_RANK"] = str(local_gpu)
    return layout


@dataclass
class CoResidentGroups:
    """This rank's process groups in a co-resident world."""

    pg_collection: ProcessGroupCollection
    """Model-parallel groups among the ranks of this role."""
    role_group: dist.ProcessGroup
    """Every rank of this role."""
    channel: PairChannel
    """To the other rank on this GPU."""
    lockstep: Optional[dist.ProcessGroup]
    """Gloo group of the prefill ranks that run collectives with this one (expert- and
    tensor-parallel peers); None for engine ranks and for a prefill rank alone."""


def build_coresident_groups(layout: CoResidentLayout) -> CoResidentGroups:
    """Create every role's process groups; collective over the world."""
    gpus = layout.gpus
    roles = [
        InferenceShardSpec(tp=layout.tp, ep=ep, dp=gpus // layout.tp, expt_tp=1)
        for ep in (layout.decode_ep, layout.prefill_ep)
    ]
    shard = next(
        shard
        for shard in build_inference_pg_collections_for_shards(2 * gpus, roles)
        if shard.pg_collection is not None
    )
    channel = PairChannel.build(
        [(gpu, layout.prefill_rank(gpu)) for gpu in range(gpus)], timeout=PAIR_TIMEOUT
    )
    # Tensor- and expert-parallel groups are contiguous blocks of prefill ranks, so the
    # ranks they connect form blocks of the least common multiple of both sizes.
    block = math.lcm(layout.tp, layout.prefill_ep)
    lockstep = None
    if block > 1:
        lockstep, _ = dist.new_subgroups_by_enumeration(
            [list(range(gpus + start, gpus + start + block)) for start in range(0, gpus, block)],
            backend="gloo",
        )
    return CoResidentGroups(shard.pg_collection, shard.process_group, channel, lockstep)


def _check_parallelism(args: Namespace) -> None:
    if args.pipeline_model_parallel_size != 1:
        raise ValueError("Co-resident MPS serving runs PP1")
    if args.expert_tensor_parallel_size != 1:
        raise ValueError("Co-resident MPS serving runs expert tensor parallelism 1")


class _MetaFactories(TorchDispatchMode):
    """Redirect explicit CUDA factory calls in the model constructor to the meta device."""

    def __torch_dispatch__(self, op, types, args=(), kwargs=None):
        kwargs = dict(kwargs or {})
        if kwargs.get("device") is not None and torch.device(kwargs["device"]).type == "cuda":
            kwargs["device"] = torch.device("meta")
        return op(*args, **kwargs)


def build_engine(
    args: Namespace, layout: CoResidentLayout, groups: CoResidentGroups
) -> tuple[torch.nn.Module, InferenceConfig]:
    """The engine rank's model, over the weights its prefill rank loaded, and config."""
    _check_parallelism(args)
    pgs = groups.pg_collection
    if get_pg_rank(pgs.ep) != layout.gpu % layout.decode_ep:
        raise ValueError("The engine's expert-parallel groups must be contiguous GPU blocks")
    weights, tp_rank = groups.channel.recv()
    if tp_rank != get_pg_rank(pgs.tp):
        raise ValueError("The prefill rank on this GPU holds another tensor-parallel shard")
    verify_mps_client("engine")
    args.perform_initialization = False
    args.init_model_with_meta_device = True
    builder = get_model_builder(args, get_run_config().tokenizer, pg_collection=pgs)
    with _MetaFactories(), torch.device("meta"):
        model = builder.build_model(pg_collection=pgs)
    model = bind_decode_weights(model, weights)
    config = get_inference_config_from_model_and_args(model, args)
    config.pg_collection = pgs
    config.prefill_offload = PrefillOffloadConfig(
        channel=groups.channel, engine_group=groups.role_group
    )
    return model, config


def run_prefill_worker(args: Namespace, layout: CoResidentLayout, groups: CoResidentGroups):
    """Load the checkpoint, share it with this GPU's engine and serve its prefill waves."""
    _check_parallelism(args)
    model = get_model_for_inference(
        pg_collection=groups.pg_collection, checkpoint_group=groups.role_group
    )
    model = unwrap_model(model).eval()
    verify_mps_client("prefill")
    weights, _, _ = export_decode_weights(model, layout.gpu % layout.decode_ep, layout.decode_ep)
    torch.cuda.synchronize()
    # Packing the expert stacks freed the per-expert checkpoint storage. A single
    # process would reuse that cached memory for its KV buffer; here the KV buffer is
    # allocated by the engine process, so hand the memory back to the device.
    torch.cuda.empty_cache()
    groups.channel.send((weights, get_pg_rank(groups.pg_collection.tp)))
    config = get_inference_config_from_model_and_args(model, args)
    config.pg_collection = groups.pg_collection
    arenas, ready = receive_engine_memory(groups.channel)
    engine = build_dynamic_inference_engine(
        model=model,
        tokenizer=get_tokenizer(),
        inference_config=config,
        engine_cls=PrefillExecutorEngine,
        shared_cache=arenas,
    )
    PrefillExecutor(engine, groups.channel, ready, groups.lockstep).run()
