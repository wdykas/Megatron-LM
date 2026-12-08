# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Confine the co-resident roles of one process to shares of a GPU's SMs with green contexts.

`split_device_sms` gives two roles green contexts over disjoint sets of SMs, each able
to run thread-block clusters;
`sm_partitions` gives one role several partitions of increasing size to choose from,
while the other runs on an ordinary stream over every SM. Each green context has its own
work queues (balanced work-queue scope, so its launches never queue behind another
context's) and a stream. Kernels run on the SMs of the context of the stream they are launched or
captured on: a CUDA graph captured on a role's stream runs within that role's SMs
wherever it is replayed, while a graph captured on an ordinary stream may use every SM.
"""

from dataclasses import dataclass
from typing import Any, Optional

import torch


@dataclass
class GreenPartition:
    """One role's share of a GPU."""

    sm_count: int
    """SMs the role's kernels run on."""
    stream: torch.cuda.ExternalStream
    """A non-blocking stream of the role's green context."""
    context: Any
    """The `CUgreenCtx`; owns `stream`."""


def _check(result):
    error, *values = result
    from cuda.bindings import driver

    if error != driver.CUresult.CUDA_SUCCESS:
        _, name = driver.cuGetErrorName(error)
        raise RuntimeError(f"CUDA driver call failed: {name.decode() if name else error}")
    return values[0] if len(values) == 1 else values


def _device_sms(device: Optional[int]):
    from cuda.bindings import driver

    if device is None:
        device = torch.cuda.current_device()
    # The primary context must exist before green contexts are derived from the device.
    torch.cuda.init()
    torch.empty(0, device=torch.device("cuda", device))
    cu_device = _check(driver.cuDeviceGet(device))
    sms = _check(
        driver.cuDeviceGetDevResource(cu_device, driver.CUdevResourceType.CU_DEV_RESOURCE_TYPE_SM)
    )
    return device, cu_device, sms


def _partition(device: int, cu_device, resource) -> GreenPartition:
    """A green context over the SMs of `resource`, with balanced work queues, and its stream."""
    from cuda.bindings import driver

    queues = _check(
        driver.cuDeviceGetDevResource(
            cu_device, driver.CUdevResourceType.CU_DEV_RESOURCE_TYPE_WORKQUEUE_CONFIG
        )
    )
    queues.wqConfig.sharingScope = (
        driver.CUdevWorkqueueConfigScope.CU_WORKQUEUE_SCOPE_GREEN_CTX_BALANCED
    )
    description = _check(driver.cuDevResourceGenerateDesc([resource, queues], 2))
    context = _check(
        driver.cuGreenCtxCreate(
            description, cu_device, driver.CUgreenCtxCreate_flags.CU_GREEN_CTX_DEFAULT_STREAM
        )
    )
    stream = _check(
        driver.cuGreenCtxStreamCreate(context, driver.CUstream_flags.CU_STREAM_NON_BLOCKING, 0)
    )
    return GreenPartition(
        sm_count=resource.sm.smCount,
        stream=torch.cuda.ExternalStream(int(stream), device=torch.device("cuda", device)),
        context=context,
    )


def sm_granularity(device: Optional[int] = None) -> tuple:
    """(SMs of `device`, the SM count green-context partitions are multiples of)."""
    from cuda.bindings import driver

    device, _, sms = _device_sms(device)
    groups, _, _ = _check(driver.cuDevSmResourceSplitByCount(1, sms, 0, 1))
    return sms.sm.smCount, groups[0].sm.smCount


def halving_sm_counts(total: int, granularity: int) -> list:
    """Partition sizes for a role whose share should range over orders of magnitude: the
    largest partition that leaves the other role one SM group, then halvings of it,
    rounded up to whole groups, down to one group. Largest first."""
    counts = [total - granularity]
    while counts[-1] > granularity:
        half = max(granularity, -(-(counts[-1] // 2) // granularity) * granularity)
        if half >= counts[-1]:
            break
        counts.append(half)
    return counts


def sm_partitions(sm_counts, device: Optional[int] = None) -> list:
    """Green contexts over `sm_counts` SMs each of `device` (default: the current device).

    Each count is rounded up to the device's SM-group granularity. The partitions are cut
    independently from the whole device, so they overlap: they are alternatives for one
    role, not shares for several. Returns the `GreenPartition`s in the order of the counts.
    """
    from cuda.bindings import driver

    device, cu_device, sms = _device_sms(device)
    partitions = []
    for count in sm_counts:
        if not 0 < count < sms.sm.smCount:
            raise ValueError(f"Expected between 1 and {sms.sm.smCount - 1} SMs, got {count}")
        groups, _, _ = _check(driver.cuDevSmResourceSplitByCount(1, sms, 0, count))
        partitions.append(_partition(device, cu_device, groups[0]))
    return partitions


def split_device_sms(first_sms: int, device: Optional[int] = None) -> tuple:
    """Two green contexts over disjoint SMs of `device` (default: the current device).

    The first gets `first_sms` SMs, rounded to the device's SM-group granularity, the
    second every remaining SM. Returns both `GreenPartition`s, first first.

    The smaller share is cut as a split group and the larger is the remainder: a split
    group's SMs are co-scheduled, so they can run thread-block clusters, while the
    remainder of a split has no such guarantee. A small remainder can consist of SMs
    without a cluster partner, where cluster launches (cuBLASLt's 2-CTA GEMMs, NCCL's
    kernels) fail; a large one spans whole GPU processing clusters.
    """
    from cuda.bindings import driver

    device, cu_device, sms = _device_sms(device)
    total = sms.sm.smCount
    if not 0 < first_sms < total:
        raise ValueError(f"Expected between 1 and {total - 1} SMs, got {first_sms}")
    first_is_smaller = 2 * first_sms <= total
    group_sms = first_sms if first_is_smaller else total - first_sms
    groups, count, rest = _check(driver.cuDevSmResourceSplitByCount(1, sms, 0, group_sms))
    if count != 1 or rest.sm.smCount == 0:
        raise ValueError(f"Cannot split {total} SMs into {first_sms} and the rest")
    group = _partition(device, cu_device, groups[0])
    remainder = _partition(device, cu_device, rest)
    return (group, remainder) if first_is_smaller else (remainder, group)


def whole_device_partition(device: Optional[int] = None) -> GreenPartition:
    """A green context over every SM of `device` (default: the current device), with its
    own work queues.

    A role that runs on the whole GPU gets one so that its work never shares a hardware
    queue with the other role's: streams of the primary context map onto
    CUDA_DEVICE_MAX_CONNECTIONS queues (one with the common setting of 1), so work on one
    role's stream could wait behind the other role's kernels, including collectives that
    spin until peer GPUs, whose matching work may wait the same way.
    """
    device, cu_device, sms = _device_sms(device)
    return _partition(device, cu_device, sms)
