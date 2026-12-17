# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

from types import SimpleNamespace

import torch

from megatron.core.inference.coresident import prefill_worker as worker


def test_prefill_sampling_rng_survives_rebuild():
    prefill = worker.PrefillWorker.__new__(worker.PrefillWorker)
    prefill._sampling_rng = None
    decode = torch.Generator().manual_seed(123)
    first = torch.Generator().manual_seed(123)
    controller = SimpleNamespace(sampling_rng=first)
    prefill._init_sampling_rng(controller)
    assert controller.sampling_rng is first
    assert first.initial_seed() != decode.initial_seed()
    assert decode.initial_seed() == 123
    torch.rand(17, generator=first)

    # A rebuilt executor warms up with a fresh controller before restoring the worker.
    second = torch.Generator().manual_seed(123)
    torch.rand(5, generator=second)
    prefill._init_sampling_rng(SimpleNamespace(sampling_rng=second))
    assert prefill._sampling_rng is second
    assert torch.equal(torch.rand(32, generator=first), torch.rand(32, generator=second))


def test_prefill_sampling_rng_optional_and_close(monkeypatch):
    prefill = worker.PrefillWorker.__new__(worker.PrefillWorker)
    # Closing a released worker must not read RNG state or require a live CUDA device.
    sentinel = object()
    prefill._sampling_rng = sentinel
    prefill._init_sampling_rng(SimpleNamespace())
    prefill._init_sampling_rng(SimpleNamespace(sampling_rng=None))
    assert prefill._sampling_rng is sentinel
    prefill.executor = prefill._lockstep = None
    prefill._groups, prefill._expert_stacks, prefill.levels = [], [], []
    monkeypatch.setattr(worker, "reset_thread_state", lambda state: None)
    monkeypatch.setattr(worker, "release_partitions", lambda levels: None)
    prefill.close()
    assert prefill._sampling_rng is None
