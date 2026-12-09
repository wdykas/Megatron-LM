# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Messages between the decode engine thread and the prefill executor thread on one GPU.

Each round the engine sends a `Round`, or None to stop. The executor answers with a
`RoundStarted` when its joint forward starts and a `RoundResult` when it ends. If its
thread fails, it sends a `PrefillFailure` instead. Messages pass by reference through one
`queue.SimpleQueue` in each direction, so a sender must not change a message after
sending it.
"""

from dataclasses import dataclass
from typing import Any, List, Optional, Tuple


@dataclass
class PlannedPrompt:
    """A prompt chunk the engine planned for the executor to compute in place."""

    request_id: int
    prompt_tokens: Any
    sampling_params: Any
    block_hashes: Any
    start: int
    """Number of prompt tokens the request's earlier chunks already computed."""
    matched_prefix_blocks: int
    plan: Any
    """The engine's `PlannedPrefill`, which both threads only read."""


@dataclass
class Round:
    """Engine to executor: the prompts queued since the last round."""

    prompts: List[PlannedPrompt]
    level: int
    """Index of the SM level the engine asks for."""
    tokens: int
    """Number of prompt tokens to compute for `prompts`."""


@dataclass
class RoundStarted:
    """Executor to engine: the round's joint forward started on SM level `level`."""

    level: int


@dataclass
class RoundResult:
    """Executor to engine: the round ended."""

    first_tokens: Optional[List[int]]
    """One sampled token per prompt, or None when the engine sent no prompts."""
    commit: Optional[Tuple]
    """Prefix-cache states the forward extracted, for the engine to commit."""
    scores: Optional[List]
    """First-token log-probs where requested, or None."""
    tokens: int
    """Prompt tokens in the joint forward, or 0 when none ran."""
    seconds: float
    """Time of the joint forward in seconds, not counting the wait for the engine's writes."""


@dataclass
class PrefillFailure:
    """The error that stopped the executor thread, sent in place of an answer."""

    error: BaseException
