# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Messages between an engine rank and the co-resident prefill rank on its GPU."""

from concurrent.futures import Future, ThreadPoolExecutor
from datetime import timedelta
from typing import Any, Optional

import torch.distributed as dist


class PairChannel:
    """Small Python objects between two ranks of one world over CPU (gloo) point-to-point.

    Each direction has its own two-rank gloo group, so a receive in flight on a helper
    thread never shares a group with a send on the caller's thread. Gloo receives make
    no progress until waited on (`Work.is_completed()` stays False before `wait()`), so
    a receive the caller polls runs on that helper thread (`recv_async`). Nothing here
    touches the GPU.

    Args:
        peer (int): Global rank of the other end.
        send_group: Gloo group this end sends on.
        recv_group: Gloo group this end receives on.
    """

    def __init__(self, peer: int, send_group, recv_group):
        self.peer = peer
        self._send_group = send_group
        self._recv_group = recv_group
        self._receiver: Optional[ThreadPoolExecutor] = None

    @staticmethod
    def build(pairs, timeout: timedelta) -> Optional["PairChannel"]:
        """Connect every `(first, second)` pair of global ranks; returns this rank's channel.

        Collective over the world: every rank calls it with the same pairs, and each rank
        belongs to at most one pair. `timeout` bounds every send and receive, including
        the startup handshake.
        """
        forward, _ = dist.new_subgroups_by_enumeration(pairs, timeout=timeout, backend="gloo")
        backward, _ = dist.new_subgroups_by_enumeration(pairs, timeout=timeout, backend="gloo")
        rank = dist.get_rank()
        for first, second in pairs:
            if rank == first:
                return PairChannel(second, forward, backward)
            if rank == second:
                return PairChannel(first, backward, forward)
        return None

    def send(self, obj: Any) -> None:
        dist.send_object_list([obj], dst=self.peer, group=self._send_group)

    def recv(self) -> Any:
        box = [None]
        dist.recv_object_list(box, src=self.peer, group=self._recv_group)
        return box[0]

    def recv_async(self) -> Future:
        """Receive the next object on a helper thread; poll the future with `done()`."""
        if self._receiver is None:
            self._receiver = ThreadPoolExecutor(1, thread_name_prefix="pair-channel")
        return self._receiver.submit(self.recv)

    def close(self) -> None:
        if self._receiver is not None:
            self._receiver.shutdown(wait=False, cancel_futures=True)
            self._receiver = None
