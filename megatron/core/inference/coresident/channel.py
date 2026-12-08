# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Messages between a decode engine and the co-resident prefill executor on its GPU.

`ThreadChannel` connects the engine and executor threads of one process (green contexts).
It also says how tensors and CUDA events cross to the other side: as themselves.
"""

import queue
from typing import Any

import torch


class _QueuedReceive:
    """The next object of a queue, polled with `done()` like a `Future`."""

    _EMPTY = object()

    def __init__(self, source: queue.SimpleQueue):
        self._source = source
        self._value = self._EMPTY

    def done(self) -> bool:
        if self._value is self._EMPTY:
            try:
                self._value = self._source.get_nowait()
            except queue.Empty:
                return False
        return True

    def result(self) -> Any:
        if self._value is self._EMPTY:
            self._value = self._source.get()
        return self._value


class ThreadChannel:
    """A message channel between two threads of one process, over queues.

    Objects are passed by reference, so tensors and events are shared as themselves. A
    sender must not modify an object after sending it. At most one `recv_async` result
    may be pending at a time.
    """

    def __init__(self, send_queue: queue.SimpleQueue, recv_queue: queue.SimpleQueue):
        self._send_queue = send_queue
        self._recv_queue = recv_queue

    @staticmethod
    def pair() -> tuple["ThreadChannel", "ThreadChannel"]:
        """Both ends of a new channel."""
        forward, backward = queue.SimpleQueue(), queue.SimpleQueue()
        return ThreadChannel(forward, backward), ThreadChannel(backward, forward)

    def send(self, obj: Any) -> None:
        self._send_queue.put(obj)

    def recv(self) -> Any:
        return self._recv_queue.get()

    def recv_async(self) -> _QueuedReceive:
        """The next object; poll it with `done()` and read it with `result()`."""
        return _QueuedReceive(self._recv_queue)

    def close(self) -> None:
        pass

    @staticmethod
    def share(tensor: torch.Tensor) -> torch.Tensor:
        return tensor

    @staticmethod
    def open(tensor: torch.Tensor) -> torch.Tensor:
        return tensor

    @staticmethod
    def share_tokens(tokens: torch.Tensor) -> torch.Tensor:
        return tokens

    @staticmethod
    def new_event() -> torch.cuda.Event:
        return torch.cuda.Event()

    @staticmethod
    def share_event(event: torch.cuda.Event) -> torch.cuda.Event:
        return event

    @staticmethod
    def open_event(event: torch.cuda.Event) -> torch.cuda.Event:
        return event
