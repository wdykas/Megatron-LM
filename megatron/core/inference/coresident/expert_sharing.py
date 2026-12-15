# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run prefill with a smaller expert-parallel size than decode, sharing the expert weights.

Let decode use expert-parallel size `d` and prefill size `p`, where `p` divides `d`, and
let `R = d // p`. Each block of `R` neighbouring decode ranks holds the experts of one
prefill rank, so each GPU's prefill experts are a superset of its decode experts.

Example: decode EP8 and prefill EP4, so `R = 2`. GPUs 0 and 1 together hold the experts of
prefill rank 0, GPUs 2 and 3 those of prefill rank 1, and so on. Each GPU gathers its
pair's experts into one larger stack. Prefill then runs two EP4 groups, {0, 2, 4, 6} and
{1, 3, 5, 7}, and each GPU computes its pair's experts.

Each grouped-expert module's weight stacks are gathered over the block into one superset
stack per GPU. BF16 decode stacks become views of the local rows, for R times the
decode-only memory. FlashInfer routed MXFP8 keeps its decode stacks because the refit
callbacks capture their storage, for R + 1 times the decode-only expert memory. Dense
weights are stored once. A refit updates the decode weights and gathers all the prefill
rows again before the worker resumes.
"""

from dataclasses import replace
from typing import Dict, List, Tuple

import torch
import torch.distributed as dist

from megatron.core.inference.moe.flashinfer_mxfp8 import FlashInferRoutedMXFP8Weight
from megatron.core.transformer.moe.experts import InferenceGroupedMLP
from megatron.core.transformer.moe.moe_layer import MoELayer
from megatron.core.utils import get_pg_rank, get_pg_size

Partition = List[Tuple[int, ...]]

# Collection fields of the groups along the expert grid's expert-parallel axis, and of the
# groups along its data-parallel axis, for expert tensor and pipeline parallel sizes of 1.
# Other groups keep their ranks. These include the dense groups and the distributed
# optimizer's training-only groups.
EXPERT_PARALLEL_FIELDS = ("ep", "tp_ep", "tp_ep_pp", "tp_ep_pp_with_egtp_remat")
EXPERT_DATA_PARALLEL_FIELDS = ("expt_dp", "expt_dp_gtp_remat")


def check_prefill_expert_parallel_size(prefill_size: int, decode_size: int) -> None:
    """Raise unless prefill can run at `prefill_size` beside decode at `decode_size`."""
    # The divisibility check below also rejects a larger size. This one comes first for the
    # clearer message.
    if prefill_size < 1 or prefill_size > decode_size:
        raise ValueError(
            f"Co-resident prefill expert-parallel size {prefill_size} must be between 1 and "
            f"the model's (decode) expert-parallel size {decode_size}: each GPU's prefill "
            "holds a superset of its decode experts"
        )
    if decode_size % prefill_size:
        raise ValueError(
            f"Co-resident prefill expert-parallel size {prefill_size} must divide the "
            f"model's (decode) expert-parallel size {decode_size}"
        )


def prefill_layout(
    expert_parallel: Partition, replicas: int
) -> Tuple[Dict[str, Partition], Partition]:
    """Derive the prefill copy's expert groups from decode's expert-parallel groups.

    `expert_parallel` lists decode's groups as rank tuples, each sorted in ascending order.
    Each prefill rank holds the experts of `replicas` decode ranks. Because the result is
    derived from decode's groups, prefill follows whatever layout the model uses.

    Returns the partitions of the prefill copy's expert groups, keyed by collection field,
    and the blocks of decode ranks whose experts one prefill rank holds.
    """
    prefill, blocks, data_parallel = [], [], {}
    for ranks in expert_parallel:
        prefill += [ranks[r::replicas] for r in range(replicas)]
        blocks += [ranks[k : k + replicas] for k in range(0, len(ranks), replicas)]
        for k, rank in enumerate(ranks):
            data_parallel.setdefault(k // replicas, []).append(rank)
    layout = dict.fromkeys(EXPERT_PARALLEL_FIELDS, sorted(prefill))
    expert_data_parallel = sorted(tuple(sorted(ranks)) for ranks in data_parallel.values())
    layout.update(dict.fromkeys(EXPERT_DATA_PARALLEL_FIELDS, expert_data_parallel))
    return layout, blocks


def _grouped_experts(model) -> List[InferenceGroupedMLP]:
    return [m for m in model.modules() if isinstance(m, InferenceGroupedMLP)]


def check_shareable(module: InferenceGroupedMLP) -> None:
    """Check both projections before modifying any of the module's weights."""
    if module._nvfp4_weights is not None or (
        module._uses_mxfp8_weights
        and not all(
            isinstance(getattr(module, name, None), FlashInferRoutedMXFP8Weight)
            for name in ("_fc1_weight", "_fc2_weight")
        )
    ):
        raise ValueError(
            "Expert stacks for this format are not built yet. Smaller prefill EP supports "
            "BF16 or FlashInfer routed MXFP8 weights."
        )


def _parts(stack):
    """Only the packed tensors hold live weights after FlashInfer installs writeback."""
    if isinstance(stack, FlashInferRoutedMXFP8Weight):
        return (stack.data, stack.scale)
    return (stack,)


def expert_stacks(model) -> List[torch.Tensor]:
    """Return the live tensors in projection order, with each packed weight before its scales."""
    return [
        part
        for module in _grouped_experts(model)
        for _, stack_name in module._EXPERT_WEIGHT_GROUPS
        for part in _parts(getattr(module, stack_name))
    ]


def _bind_stack(module: InferenceGroupedMLP, linear_name: str, stack_name: str, stack) -> None:
    """Make `stack` the module's weight stack, with its per-expert weights as views of rows."""
    setattr(module, stack_name, stack)
    linear = getattr(module, linear_name)
    for i in range(stack.shape[0]):
        getattr(linear, f"weight{i}").data = stack[i]


@torch.inference_mode(False)
@torch.no_grad()
def share_experts(model, block: dist.ProcessGroup) -> List[torch.Tensor]:
    """Gather the expert weight stacks of `model` over `block` into superset stacks.

    Each superset is in block rank order. BF16 weights become views of local rows.
    Keep the packed decode weights at their original addresses because the per-expert
    writeback callbacks capture views into them. Gather both data and scales for prefill.
    """
    modules = _grouped_experts(model)
    for module in modules:
        module.build_inference_weights()
        check_shareable(module)
    replicas, position = block.size(), block.rank()
    stacks = []
    for module in modules:
        for linear_name, stack_name in module._EXPERT_WEIGHT_GROUPS:
            stack = getattr(module, stack_name)
            if isinstance(stack, FlashInferRoutedMXFP8Weight):
                for part in _parts(stack):
                    shape = (replicas * part.shape[0], *part.shape[1:])
                    superset = part.new_empty(shape)
                    # Preserve the exact FP8 bit patterns, including the swizzled scales.
                    dist.all_gather_into_tensor(
                        superset.view(torch.uint8), part.view(torch.uint8), group=block
                    )
                    stacks.append(superset)
                continue
            count = stack.shape[0]
            superset = stack.new_empty((replicas * count, *stack.shape[1:]))
            rows = superset.narrow(0, position * count, count)
            rows.copy_(stack)
            dist.all_gather_into_tensor(superset, rows, group=block)
            _bind_stack(module, linear_name, stack_name, rows)
            stacks.append(superset)
    return stacks


@torch.inference_mode(False)
@torch.no_grad()
def unshare_experts(model) -> None:
    """Give `model`'s grouped-expert modules their own stacks again.

    Copy BF16 views out of the prefill supersets so those supersets can be freed.
    Packed MXFP8 decode stacks already have independent storage.
    """
    for module in _grouped_experts(model):
        for linear_name, stack_name in module._EXPERT_WEIGHT_GROUPS:
            stack = getattr(module, stack_name)
            if not isinstance(stack, FlashInferRoutedMXFP8Weight):
                _bind_stack(module, linear_name, stack_name, stack.clone())


@torch.no_grad()
def gather_experts(stacks: List[torch.Tensor], block: dist.ProcessGroup, model) -> None:
    """Refresh the prefill supersets from each rank's live decode weights after refit."""
    for superset, local in zip(stacks, expert_stacks(model), strict=True):
        dist.all_gather_into_tensor(
            superset.view(torch.uint8), local.view(torch.uint8), group=block
        )


def widen_experts(model, stacks: List[torch.Tensor], pg_collection) -> None:
    """Make the MoE layers of the prefill copy `model` compute with the superset `stacks`.

    The copy's expert-parallel groups are those of `pg_collection`. `stacks` come from
    `share_experts` on the model it copies, and hold this rank's experts in
    `pg_collection.ep`.
    """
    parts = iter(stacks)
    for module in _grouped_experts(model):
        for _, stack_name in module._EXPERT_WEIGHT_GROUPS:
            current = getattr(module, stack_name)
            data = next(parts)
            if isinstance(current, FlashInferRoutedMXFP8Weight):
                stack = replace(current, data=data, scale=next(parts))
            else:
                stack = data
            setattr(module, stack_name, stack)
        module.num_local_experts = data.shape[0]
        if module._uses_mxfp8_weights:
            module._build_flashinfer_clamp_limit(data.device)
    assert next(parts, None) is None, "the copy's experts differ from the shared ones"
    ep_size, ep_rank = get_pg_size(pg_collection.ep), get_pg_rank(pg_collection.ep)
    for layer in model.modules():
        if not isinstance(layer, MoELayer):
            continue
        count = layer.config.num_moe_experts // ep_size
        if layer.experts.num_local_experts != count:
            raise ValueError(
                "A co-resident prefill expert-parallel size below the model's requires "
                "grouped inference experts in every MoE layer"
            )
        layer.num_local_experts = count
        layer.local_expert_indices = list(range(ep_rank * count, (ep_rank + 1) * count))
        old = layer._inference_token_dispatcher
        dispatcher = type(old)(
            count,
            layer.local_expert_indices,
            config=layer.config,
            pg_collection=pg_collection,
            runs_metadata_sync=old._runs_metadata_sync,
        )
        if old.shared_experts is not None:
            dispatcher.set_shared_experts(old.shared_experts)
            dispatcher._external_shared_expert_launch = old._external_shared_expert_launch
        if layer.token_dispatcher is old:
            layer.token_dispatcher = dispatcher
        layer._inference_token_dispatcher = dispatcher
