# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Keep co-resident roles of one process from synchronizing their shared CUDA context.

When the prefill executor and the decode engine are threads of one process, some CUDA
calls on either thread wait for every kernel of the context, including the other role's.
Those kernels can be collectives that wait for peer GPUs, whose matching launches can be
held back by the same kind of call there: a deadlock across ranks. Such calls are a
device-wide synchronize, the caching allocator releasing memory (`cudaFree`, on an
out-of-memory retry or `empty_cache`), loading a kernel module, and creating an NCCL
communicator. Startup does all of them before the roles serve together:
`connect_nccl_groups` creates every communicator, and capturing the CUDA graphs loads the
kernels and grows the allocator's pools. `ContextSyncMonitor` reports any that happen
while serving.
"""

import logging
import threading
import time
import traceback
from typing import Iterable, Optional

import torch
import torch.distributed as dist

from megatron.core.inference.roles import get_inference_role

logger = logging.getLogger(__name__)


def connect_nccl_groups(owners: Iterable) -> None:
    """Create the NCCL communicator of every process group `owners` hold, now.

    `owners` are process groups or objects whose attributes are (e.g. a
    `ProcessGroupCollection`). NCCL creates a group's communicator at its first
    collective; created while another role's collectives run, it allocates device memory
    and blocks this thread on the group's peers. Every rank must pass the same structure,
    so that the collectives here match across ranks.
    """
    groups, seen = [], set()
    for owner in owners:
        values = [owner] if isinstance(owner, dist.ProcessGroup) else list(vars(owner).values())
        for group in values:
            if not isinstance(group, dist.ProcessGroup) or id(group) in seen:
                continue
            seen.add(id(group))
            if group.size() > 1 and dist.get_backend(group) == dist.Backend.NCCL:
                groups.append(group)
    probe = torch.zeros(1, device="cuda")
    for group in groups:
        dist.all_reduce(probe, group=group)
    torch.cuda.synchronize()


class ContextSyncMonitor:
    """Report context-synchronizing CUDA work that happens while the roles serve.

    Watches the caching allocator's device allocations and frees (cudaMalloc/cudaFree),
    out-of-memory retries and full-stream synchronizations, with the stream and pool of each
    new memory segment, and Triton kernel loads, with the role, thread and call site that
    loaded them. `arm()` starts watching; `check()` reports what happened since the last
    check, as warnings or, with `strict`, as an error; `maybe_check()` does so at most
    every `interval` seconds.
    """

    _COUNTERS = ("num_device_alloc", "num_device_free", "num_alloc_retries", "num_sync_all_streams")

    def __init__(self, strict: bool = False, interval: float = 1.0, trace: bool = False):
        self.strict = strict
        self.trace = trace
        self.interval = interval
        self._last_check = 0.0
        self._baseline: Optional[dict] = None
        self._loads: list = []
        self._lock = threading.Lock()
        self._segments: set = set()
        self._stream_names: dict = {}

    def name_stream(self, stream: torch.cuda.Stream, name: str) -> None:
        """Name `stream` in reports of the memory segments allocated on it."""
        self._stream_names[stream.cuda_stream] = name

    def arm(self) -> None:
        """Start watching; call once both roles serve."""
        if self._baseline is not None:
            return
        self._baseline = self._counters()
        if self.trace:
            # Python call stacks of allocations, for the sites of new segments (slow).
            torch.cuda.memory._record_memory_history(stacks="python", context="all")
        self._segments = {segment["address"] for segment in torch.cuda.memory_snapshot()}
        logger.info("Watching for context-synchronizing CUDA work from now on")
        try:
            from triton import knobs

            knobs.runtime.kernel_load_start_hook.add(self._on_kernel_load)
        except (ImportError, AttributeError):
            logger.warning("This Triton cannot report kernel loads; only allocator events")

    def _counters(self) -> dict:
        stats = torch.cuda.memory_stats()
        return {name: stats.get(name, 0) for name in self._COUNTERS}

    def _on_kernel_load(self, module, function, name, metadata_group, hash) -> None:
        site = "".join(traceback.format_stack(limit=8)[:-1])
        with self._lock:
            self._loads.append(
                (name, get_inference_role(), threading.current_thread().name, site)
            )

    def _new_segments(self) -> str:
        """The memory segments allocated since the last call: size, stream and pool, and
        with `trace` the Megatron frames of the allocation that grew the pool."""
        sites = {}
        if self.trace:
            snapshot = torch.cuda.memory._snapshot()
            segments = snapshot["segments"]
            for trace in snapshot["device_traces"][torch.cuda.current_device()]:
                if trace["action"] == "segment_alloc":
                    sites[trace["addr"]] = trace.get("frames", ())
        else:
            segments = torch.cuda.memory_snapshot()
        new = [segment for segment in segments if segment["address"] not in self._segments]
        self._segments = {segment["address"] for segment in segments}
        return ", ".join(
            f"{segment['total_size'] / 2**20:.0f} MiB on "
            f"{self._stream_names.get(segment['stream'], hex(segment['stream']))}"
            + (" (graph pool)" if segment.get("segment_pool_id", (0, 0)) != (0, 0) else "")
            + self._site(sites.get(segment["address"], ()))
            for segment in new
        )

    @staticmethod
    def _site(frames) -> str:
        frames = [
            f"{frame['filename'].rsplit('megatron/', 1)[-1]}:{frame['line']} {frame['name']}"
            for frame in frames
            if "megatron/" in frame["filename"]
        ]
        return " [" + " <- ".join(frames[:5]) + "]" if frames else ""

    def maybe_check(self) -> list:
        """`check()` if `interval` seconds passed since the last check; otherwise nothing."""
        now = time.monotonic()
        if now - self._last_check < self.interval:
            return []
        self._last_check = now
        return self.check()

    def check(self) -> list:
        """Report and return the events since the last check: (kind, detail) pairs."""
        if self._baseline is None:
            return []
        events = []
        counters = self._counters()
        for name, value in counters.items():
            if value > self._baseline[name]:
                events.append((name, value - self._baseline[name]))
        if counters["num_device_alloc"] > self._baseline["num_device_alloc"]:
            events.append(("new_segments", self._new_segments()))
        self._baseline = counters
        with self._lock:
            loads, self._loads = self._loads, []
        for name, role, thread, site in loads:
            events.append(("kernel_load", f"{name} (role {role}, thread {thread})\n{site}"))
        for kind, detail in events:
            message = f"Context-synchronizing CUDA work while co-resident roles serve: {kind} {detail}"
            if self.strict:
                raise RuntimeError(message)
            logger.warning(message)
        return events
