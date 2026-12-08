# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""SMs available to a stream, for kernels sized to the hardware they actually run on.

A stream created from a CUDA green context runs its kernels on that context's SMs only.
Kernels whose launch configuration assumes the whole device, persistent GEMMs above all,
then run more waves of work than the partition holds. ``stream_sm_count`` reads a stream's
partition from the driver; ``matmul_sm_target`` sizes the cuBLAS and CUTLASS GEMMs that
PyTorch launches inside its scope to the partition of a given stream, which is how CUDA
graphs captured on a partition stream keep partition-sized GEMMs.
"""

from contextlib import contextmanager
from typing import Optional

import torch

# Stream handle -> SMs of its green context (None: not a green-context stream). Streams in
# inference serving live as long as the process, so the handle is a stable key.
_stream_sms: dict = {}


def stream_sm_count(stream: Optional[torch.cuda.Stream] = None) -> Optional[int]:
    """SMs of the green context ``stream`` (default: the current stream) belongs to, or None
    for a stream of an ordinary context or without the driver query."""
    stream = torch.cuda.current_stream() if stream is None else stream
    key = stream.cuda_stream
    if key not in _stream_sms:
        _stream_sms[key] = _query_green_sms(key)
    return _stream_sms[key]


def _query_green_sms(stream_handle: int) -> Optional[int]:
    try:
        from cuda.bindings import driver
    except ImportError:
        return None
    if not hasattr(driver, "cuStreamGetGreenCtx"):
        return None
    error, green_ctx = driver.cuStreamGetGreenCtx(driver.CUstream(stream_handle))
    if error != driver.CUresult.CUDA_SUCCESS or int(green_ctx) == 0:
        return None
    error, resource = driver.cuGreenCtxGetDevResource(
        green_ctx, driver.CUdevResourceType.CU_DEV_RESOURCE_TYPE_SM
    )
    if error != driver.CUresult.CUDA_SUCCESS:
        return None
    return int(resource.sm.smCount)


@contextmanager
def matmul_sm_target(stream: Optional[torch.cuda.Stream] = None):
    """Within the scope, size PyTorch's GEMMs to the SMs of ``stream``'s green context.

    Sets PyTorch's SM carveout (the SMs a GEMM leaves unused) to the SMs outside the
    partition, so persistent GEMMs launch one CTA per partition SM instead of per device SM;
    on an ordinary stream it changes nothing. The carveout is process-wide while the scope
    is open, so open it around work of one stream at a time (e.g. a CUDA graph capture).
    """
    partition = stream_sm_count(stream)
    device_sms = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
    if partition is None or partition >= device_sms:
        yield
        return
    previous = torch._C._get_sm_carveout_experimental()
    torch._C._set_sm_carveout_experimental(device_sms - partition)
    try:
        yield
    finally:
        torch._C._set_sm_carveout_experimental(previous)
