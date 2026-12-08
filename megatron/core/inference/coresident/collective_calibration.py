# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pick the grids of decode's spinning collectives from their measured latency.

Co-resident serving caps both roles' spinning collective grids so that they always fit
together (`CollectiveGridLimit`); every block decode keeps is one prefill can't have. Each
family of decode collectives (expert-parallel all-gather-v / reduce-scatter-v, tensor-
parallel all-gather / reduce-scatter) strides over its data, so a smaller grid makes more
passes. The calibrations time a family's pair at decode's largest step for growing grids
and keep the smallest whose latency is within a tolerance of the largest allowed grid's.
"""

import torch
import torch.distributed as dist

from megatron.core.inference.communication.torch_symm_triton.collectives import (
    multimem_all_gather,
    multimem_reduce_scatter,
)
from megatron.core.inference.communication.torch_symm_triton.variable_collectives import (
    multimem_all_gatherv_3tensor,
    multimem_reduce_scatter_v,
)
from megatron.core.inference.symmetric_memory import SymmetricMemoryManager

_KEYS = ("calibration_hidden", "calibration_routing", "calibration_probs", "calibration_rsv")


def _buffer(key, shape, dtype, group):
    nbytes = torch.empty(0, dtype=dtype).element_size()
    for size in shape:
        nbytes *= size
    size_mb = max(1, -(-nbytes // (1 << 20)))
    return SymmetricMemoryManager.get_buffer(key, process_group=group, size_mb=size_mb).maybe_get_tensor(
        list(shape), dtype=dtype
    )


def calibrate_decode_collective_blocks(
    ep_group: dist.ProcessGroup,
    agree_group: dist.ProcessGroup,
    tokens: int,
    hidden_size: int,
    topk: int,
    max_blocks: int,
    tolerance_us: float,
    iterations: int = 20,
) -> int:
    """The smallest grid, among powers of two up to `max_blocks` (and `max_blocks`), whose
    all-gather-v + reduce-scatter-v pair over `ep_group` at `tokens` tokens per rank takes
    at most `tolerance_us` microseconds longer than with `max_blocks` blocks.

    Each grid's latency is the median over `iterations` pairs, taken as the maximum over
    `agree_group`, so every rank of it picks the same grid (a collective's ranks must
    launch the same grid). Collective over `agree_group`; uses and frees symmetric buffers
    of its own.
    """
    world = ep_group.size()
    rank = ep_group.rank()
    rows = tokens * world
    hidden = _buffer(_KEYS[0], (rows, hidden_size), torch.bfloat16, ep_group)
    routing = _buffer(_KEYS[1], (rows, topk), torch.int64, ep_group)
    probs = _buffer(_KEYS[2], (rows, topk), torch.float32, ep_group)
    rsv = _buffer(_KEYS[3], (rows, hidden_size), torch.float32, ep_group)
    local_hidden = torch.randn(tokens, hidden_size, device="cuda", dtype=torch.bfloat16)
    local_routing = torch.zeros(tokens, topk, device="cuda", dtype=torch.int64)
    local_probs = torch.rand(tokens, topk, device="cuda")
    output = torch.empty(tokens, hidden_size, device="cuda", dtype=torch.float32)
    offset = torch.tensor([rank * tokens], device="cuda", dtype=torch.int32)
    ep_max = torch.tensor([tokens], device="cuda", dtype=torch.int32)

    def pair(blocks):
        multimem_all_gatherv_3tensor(
            hidden["tensor"],
            routing["tensor"],
            probs["tensor"],
            local_hidden,
            local_routing,
            local_probs,
            hidden["handle"],
            routing["handle"],
            probs["handle"],
            rank_token_offset=offset,
            ep_max_tokens=ep_max,
            per_rank_max_tokens=tokens,
            max_num_blocks=blocks,
        )
        multimem_reduce_scatter_v(
            output,
            rsv["tensor"],
            rsv["handle"],
            rank_token_offset=offset,
            ep_max_tokens=ep_max,
            per_rank_max_tokens=tokens,
            max_num_blocks=blocks,
        )

    try:
        return _smallest_grid(pair, max_blocks, agree_group, tolerance_us, iterations)
    finally:
        for key in _KEYS:
            SymmetricMemoryManager.destroy(key)


def calibrate_decode_tp_collective_blocks(
    tp_group: dist.ProcessGroup,
    agree_group: dist.ProcessGroup,
    tokens: int,
    hidden_size: int,
    max_blocks: int,
    tolerance_us: float,
    iterations: int = 20,
) -> int:
    """The smallest grid, among powers of two up to `max_blocks` (and `max_blocks`), whose
    tensor-parallel all-gather + reduce-scatter pair over `tp_group` (sequence-parallel
    activations of a decode step of `tokens` tokens and `hidden_size` features, bf16) takes
    at most `tolerance_us` microseconds longer than with `max_blocks` blocks. Agreed and
    collective over `agree_group`, like `calibrate_decode_collective_blocks`."""
    world = tp_group.size()
    local = -(-tokens // world)
    gathered = _buffer(_KEYS[0], (local * world, hidden_size), torch.bfloat16, tp_group)
    local_input = torch.randn(local, hidden_size, device="cuda", dtype=torch.bfloat16)
    output = torch.empty(local, hidden_size, device="cuda", dtype=torch.bfloat16)

    def pair(blocks):
        multimem_all_gather(
            gathered["tensor"], local_input, gathered["handle"], max_num_blocks=blocks
        )
        multimem_reduce_scatter(
            output, gathered["tensor"], gathered["handle"], max_num_blocks=blocks
        )

    try:
        return _smallest_grid(pair, max_blocks, agree_group, tolerance_us, iterations)
    finally:
        SymmetricMemoryManager.destroy(_KEYS[0])


def _smallest_grid(pair, max_blocks, agree_group, tolerance_us, iterations) -> int:
    """Time `pair(blocks)` for power-of-two grids up to `max_blocks` (and `max_blocks`),
    take each grid's median as the maximum over `agree_group`, and return the smallest grid
    within `tolerance_us` of `max_blocks`'s latency."""
    grids = sorted({1 << i for i in range(max_blocks.bit_length()) if 1 << i <= max_blocks} | {max_blocks})
    latencies = torch.zeros(len(grids), device="cuda")
    for index, blocks in enumerate(grids):
        for _ in range(3):
            pair(blocks)
        times = []
        for _ in range(iterations):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            pair(blocks)
            end.record()
            end.synchronize()
            times.append(start.elapsed_time(end) * 1e3)
        latencies[index] = sorted(times)[len(times) // 2]
    dist.all_reduce(latencies, op=dist.ReduceOp.MAX, group=agree_group)
    limit = latencies[-1].item() + tolerance_us
    return next(blocks for blocks, latency in zip(grids, latencies.tolist()) if latency <= limit)
