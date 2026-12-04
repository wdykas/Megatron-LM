# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Launch helpers for serving with co-resident prefill and decode processes on CUDA MPS.

Each GPU runs one engine process (scheduling, prefix cache, decode forwards) and one
prefill process. Both are ranks of their own `torch.distributed` jobs spanning every
GPU: the prefill job's expert-parallel size divides the engine job's, which divides
the GPU count. The prefill process loads the checkpoint; the
engine maps its weights and allocates the KV and recurrent-state memory the prefill
process then maps.
"""

import os
import pickle
from argparse import Namespace

import torch
import torch.distributed as dist
from torch.utils._python_dispatch import TorchDispatchMode

from megatron.core import parallel_state
from megatron.core.inference.engine_factory import build_dynamic_inference_engine
from megatron.core.inference.mps.ipc import (
    bind_decode_weights,
    export_decode_weights,
    prefill_device_order,
    verify_mps_client,
)
from megatron.core.inference.mps.prefill_executor import PrefillExecutor, PrefillExecutorEngine
from megatron.core.inference.mps.prefill_offload import pair_store
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.utils import unwrap_model
from megatron.inference.utils import (
    get_inference_config_from_model_and_args,
    get_model_builder,
    get_model_for_inference,
)
from megatron.training.global_vars import get_run_config, get_tokenizer

GPU_RANK_ENV = "MPS_GPU_RANK"
DECODE_EP_ENV = "MPS_DECODE_EP"


def _check_parallelism(args: Namespace) -> None:
    if args.tensor_model_parallel_size != 1 or args.pipeline_model_parallel_size != 1:
        raise ValueError("Co-resident MPS serving runs TP1 and PP1")


def assign_prefill_rank(prefill_ep: int, decode_ep: int) -> None:
    """Place this prefill rank so its experts cover its GPU's decode experts.

    Call before `torch.distributed` initializes. The engine's expert-parallel groups are
    contiguous blocks of `decode_ep` GPUs, and its rank on GPU r serves a contiguous
    slice of the experts. The prefill rank sharing GPU r must own a superset of that
    slice so the engine can map its weights (see `prefill_device_order`); each block of
    GPUs holds `decode_ep // prefill_ep` prefill replicas.
    """
    gpu_rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    if decode_ep % prefill_ep or world % decode_ep:
        raise ValueError(
            f"Prefill expert parallelism ({prefill_ep}) must divide the engine's "
            f"({decode_ep}), which must divide the GPU count ({world})"
        )
    block, slot = divmod(gpu_rank, decode_ep)
    os.environ[GPU_RANK_ENV] = str(gpu_rank)
    os.environ[DECODE_EP_ENV] = str(decode_ep)
    order = prefill_device_order(prefill_ep, decode_ep)
    os.environ["RANK"] = str(block * decode_ep + order.index(slot))


class _MetaFactories(TorchDispatchMode):
    """Redirect explicit CUDA factory calls in the model constructor to the meta device."""

    def __torch_dispatch__(self, op, types, args=(), kwargs=None):
        kwargs = dict(kwargs or {})
        if kwargs.get("device") is not None and torch.device(kwargs["device"]).type == "cuda":
            kwargs["device"] = torch.device("meta")
        return op(*args, **kwargs)


def build_engine_model(args: Namespace, store_path: str):
    """Build the engine's model over the weights its prefill process loaded."""
    _check_parallelism(args)
    gpu_rank = dist.get_rank()
    decode_ep = args.expert_model_parallel_size
    if parallel_state.get_expert_model_parallel_rank() != gpu_rank % decode_ep:
        raise ValueError("The engine's expert-parallel groups must be contiguous GPU blocks")
    weights = pickle.loads(pair_store(store_path, gpu_rank).get("weights"))
    verify_mps_client("engine")
    groups = ProcessGroupCollection.use_mpu_process_groups()
    args.perform_initialization = False
    args.init_model_with_meta_device = True
    builder = get_model_builder(args, get_run_config().tokenizer, pg_collection=groups)
    with _MetaFactories(), torch.device("meta"):
        model = builder.build_model(pg_collection=groups)
    return bind_decode_weights(model, weights)


def _expert_parallel_gloo_group():
    """A CPU group over this rank's expert-parallel peers, or None without peers."""
    ep_group = parallel_state.get_expert_model_parallel_group()
    if dist.get_world_size(ep_group) == 1:
        return None
    groups = [None] * dist.get_world_size()
    dist.all_gather_object(groups, tuple(dist.get_process_group_ranks(ep_group)))
    mine = None
    for ranks in sorted(set(groups)):
        group = dist.new_group(list(ranks), backend="gloo")
        if dist.get_rank() in ranks:
            mine = group
    return mine


def run_prefill_worker(args: Namespace, store_path: str) -> None:
    """Load the checkpoint, share it with this GPU's engine and serve its prefill waves."""
    _check_parallelism(args)
    gpu_rank = int(os.environ[GPU_RANK_ENV])
    decode_ep = int(os.environ[DECODE_EP_ENV])
    model = unwrap_model(get_model_for_inference()).eval()
    verify_mps_client("prefill")
    store = pair_store(store_path, gpu_rank)
    weights, _, _ = export_decode_weights(model, gpu_rank % decode_ep, decode_ep)
    torch.cuda.synchronize()
    # Packing the expert stacks freed the per-expert checkpoint storage. A single
    # process would reuse that cached memory for its KV buffer; here the KV buffer is
    # allocated by the engine process, so hand the memory back to the device.
    torch.cuda.empty_cache()
    store.set("weights", pickle.dumps(weights))
    config = get_inference_config_from_model_and_args(model, args)
    engine = build_dynamic_inference_engine(
        model=model,
        tokenizer=get_tokenizer(),
        inference_config=config,
        engine_cls=PrefillExecutorEngine,
        shared_cache=PrefillExecutor.engine_memory(store_path, gpu_rank),
    )
    ep_group = _expert_parallel_gloo_group()
    PrefillExecutor(engine, store_path, gpu_rank, ep_group).run()
