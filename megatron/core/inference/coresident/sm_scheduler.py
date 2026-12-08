# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Decide, every engine step, which SMs co-resident decode steps and prefill rounds use.

The mechanism (green contexts in one process, or a confined prefill process) offers a
few SM levels for each role, as SM counts; the whole GPU is always one of them. A
decode level below the whole GPU is a partition disjoint from the prefill level that
complements it, so the two never compete for SMs; the whole GPU may or may not be a
prefill level. A `CoresidentSmScheduler` owns the
choice: its engine calls `decide` once per step and reports what it measured, so
policies can be swapped and compared without touching the mechanism.

Policies here:

- `LatencySmScheduler`: gives each prefill round the
  share that adds the least request latency, from models fitted online (see the class).
- `RateSmScheduler` (default with decode over every SM): compares the shares by the rate
  at which each costs request latency in steady state, from what each share was measured
  to do.
- `FixedSplitScheduler`: a baseline; while decode requests run, prefill rounds use one
  fixed share and decode steps the rest.
- `DemandSmScheduler` (default): gives prefill the smallest share, but at least about
  half the GPU, that keeps the prompt queue stable, i.e. computes the arriving prompt
  tokens plus the queued ones within a drain time. Round times are modelled as a fixed
  cost per round plus the tokens over a throughput proportional to the share, fitted
  online, so the estimate falls monotonically with the share. Decode gets the rest,
  but no less than it needs at its batch size (the fewest SMs whose measured step time
  is within a tolerance of its step time over every SM) unless that would push prefill
  under its floor. A prompt queued too long gets the largest share regardless. The
  floor exists because a request's latency includes its time to first token: starving
  prefill to speed decode steps lengthens it more than it saves.
- `DrainSmScheduler`: for unconfined decode (decode always over every SM); gives prefill
  the smallest share that drains the demand in time.

Every policy gives prefill its largest level while no decode request runs, and decode
the whole GPU while no prefill round runs.
"""

import math
from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple


@dataclass(frozen=True)
class SmState:
    """What the engine knows when it decides."""

    now: float
    """Seconds (any monotonic clock)."""
    decode_requests: int
    """Requests in the decode batch."""
    round_prefill_sms: int
    """SMs of the prefill round running now, 0 when none runs."""
    round_tokens: int
    """Prompt tokens of the round this step would start, 0 when it starts none."""
    queued_tokens: int
    """Prompt tokens queued behind that round."""
    oldest_wait: float
    """Seconds the longest-queued prompt has waited for a round (0 when none waits)."""
    round_requests: int = 0
    """Prompts of the round this step would start."""
    queued_requests: int = 0
    """Prompts queued behind that round."""


@dataclass(frozen=True)
class SmDecision:
    """SMs for decode steps now and for a prefill round started now."""

    decode_sms: int
    prefill_sms: int


class RoundTimeModel:
    """Seconds of a prefill round: a fixed cost per round plus its prompt tokens over a
    throughput proportional to its SMs, fitted by least squares over exponentially
    weighted round measurements (`smoothing`: weight of the newest)."""

    def __init__(self, smoothing: float = 0.2):
        self.smoothing = smoothing
        # Weighted sums of (1, x, x^2, t, x*t) over rounds, x = tokens / SMs, t = seconds.
        self._sums: Optional[Tuple[float, float, float, float, float]] = None

    def observe(self, prefill_sms: int, tokens: int, seconds: float) -> None:
        """A round of `tokens` prompt tokens on `prefill_sms` SMs took `seconds`."""
        if tokens and seconds > 0 and prefill_sms:
            x = tokens / prefill_sms
            new = (1.0, x, x * x, seconds, x * seconds)
            old = self._sums or (0.0,) * 5
            keep = 1 - self.smoothing
            self._sums = tuple(keep * a + b for a, b in zip(old, new))

    def model(self) -> Optional[Tuple[float, float]]:
        """(Seconds per round, seconds per token per SM), or None before any round.

        Both are non-negative, so a round's estimated time falls with its share."""
        if self._sums is None:
            return None
        n, sx, sxx, st, sxt = self._sums
        variance = n * sxx - sx * sx
        slope = (n * sxt - sx * st) / variance if variance > 1e-9 * n * sxx else 0.0
        if slope <= 0:  # rounds of one size only, or noise: no fixed cost is resolved
            return 0.0, st / sx
        cost = (st - slope * sx) / n
        if cost < 0:
            return 0.0, sxt / sxx
        return cost, slope

    def seconds(self, prefill_sms: int, tokens: int) -> Optional[float]:
        """Estimated seconds of a round of `tokens` prompt tokens on `prefill_sms` SMs."""
        model = self.model()
        if model is None:
            return None
        cost, per_token = model
        return cost + per_token * tokens / prefill_sms


class CoresidentSmScheduler:
    """Base class of the policies: the levels and the bookkeeping they share.

    Args:
        total_sms: SMs of the GPU.
        decode_levels: SM counts decode steps can be confined to (the whole GPU added).
        prefill_levels: SM counts prefill rounds can run on.
    """

    def __init__(self, total_sms: int, decode_levels: Sequence[int], prefill_levels: Sequence[int]):
        self.total_sms = total_sms
        self.decode_levels = sorted(set(decode_levels) | {total_sms})
        self.prefill_levels = sorted(set(prefill_levels))

    def decide(self, state: SmState) -> SmDecision:
        """Decode SMs for this step and prefill SMs for a round started now."""
        prefill = self.prefill_levels[-1]
        if state.decode_requests and state.round_tokens:
            prefill = self.choose_prefill(state)
        running = prefill if state.round_tokens else state.round_prefill_sms
        decode = self.decode_beside(running) if running else self.total_sms
        return SmDecision(decode_sms=decode, prefill_sms=prefill)

    def choose_prefill(self, state: SmState) -> int:
        """Prefill SMs of a round started while decode requests run."""
        raise NotImplementedError

    def decode_beside(self, prefill_sms: int) -> int:
        """The most decode SMs disjoint from `prefill_sms` prefill SMs (when none is, the
        fewest decode SMs: some prefill thread blocks then share decode's SMs)."""
        fitting = [level for level in self.decode_levels if level + prefill_sms <= self.total_sms]
        return max(fitting) if fitting else self.decode_levels[0]

    def observe_step(
        self, decode_sms: int, decode_requests: int, seconds: float, prefill_sms: int = 0
    ) -> None:
        """A decode step of `decode_requests` requests on `decode_sms` SMs took `seconds`
        while a prefill round ran on `prefill_sms` SMs (0: none ran)."""

    def observe_round(self, prefill_sms: int, tokens: int, seconds: float) -> None:
        """A prefill round of `tokens` prompt tokens on `prefill_sms` SMs took `seconds`."""

    def observe_decode_step(
        self, decode_requests: int, seconds: float, prefill_sms: int
    ) -> None:
        """Every decode step: `decode_requests` requests took `seconds` while the prefill
        round it started beside ran on `prefill_sms` SMs (0: none ran), however much of
        the step the round covered."""

    def observe_arrival(self, now: float, tokens: int) -> None:
        """Prompts of `tokens` tokens arrived."""


class FixedSplitScheduler(CoresidentSmScheduler):
    """While decode requests run, prefill rounds use `prefill_sms` and decode the rest."""

    def __init__(self, total_sms, decode_levels, prefill_levels, prefill_sms: int):
        super().__init__(total_sms, decode_levels, prefill_levels)
        below = [level for level in self.prefill_levels if level <= prefill_sms]
        self.prefill_sms = max(below) if below else self.prefill_levels[0]

    def choose_prefill(self, state: SmState) -> int:
        return self.prefill_sms


def _smooth(old: Optional[float], new: float, weight: float) -> float:
    return new if old is None else old + weight * (new - old)


class DemandSmScheduler(CoresidentSmScheduler):
    """Prefill gets the fewest SMs, at least `min_prefill_share` of the GPU, that keep
    the prompt queue stable; decode the rest, bounded below by decode's measured SM
    demand at its batch size.

    A round of `tokens` prompt tokens on `sms` SMs is modelled to take
    `round_cost + tokens / (rate_per_sm * sms)` seconds; both parameters are fitted by
    least squares over exponentially weighted round measurements.

    Args:
        drain_time: Seconds within which prefill should compute the queued prompt tokens.
        min_prefill_share: Share of the SMs prefill gets at least while prompts wait.
        decode_tolerance: Decode step time increase over the whole GPU that a decode
            level may cost and still meet decode's demand.
        decode_share_prior: Share of the SMs decode is assumed to need at a batch size
            whose step times are not measured yet.
        max_wait: Seconds a prompt may wait before prefill gets its largest share.
        smoothing: Weight of a new measurement in the running estimates.
    """

    def __init__(
        self,
        total_sms,
        decode_levels,
        prefill_levels,
        drain_time: float = 0.2,
        min_prefill_share: float = 0.45,
        decode_tolerance: float = 0.1,
        decode_share_prior: float = 0.5,
        max_wait: float = 2.0,
        smoothing: float = 0.2,
    ):
        super().__init__(total_sms, decode_levels, prefill_levels)
        self.drain_time = drain_time
        self.min_prefill_share = min_prefill_share
        self.decode_tolerance = decode_tolerance
        self.decode_share_prior = decode_share_prior
        self.max_wait = max_wait
        self.smoothing = smoothing
        self._round_time = RoundTimeModel(smoothing)
        self._arrival_rate: Optional[float] = None  # prompt tokens per second
        self._last_arrival: Optional[float] = None
        # (decode SMs, batch bucket) -> step seconds
        self._step_time: Dict[Tuple[int, int], float] = {}

    @staticmethod
    def _bucket(requests: int) -> int:
        return 1 << max(0, math.ceil(math.log2(max(1, requests))))

    def observe_step(self, decode_sms, decode_requests, seconds, prefill_sms=0):
        if decode_requests and seconds > 0:
            key = (decode_sms, self._bucket(decode_requests))
            self._step_time[key] = _smooth(self._step_time.get(key), seconds, self.smoothing)

    def observe_round(self, prefill_sms, tokens, seconds):
        self._round_time.observe(prefill_sms, tokens, seconds)

    def round_model(self) -> Optional[Tuple[float, float]]:
        """See `RoundTimeModel.model`."""
        return self._round_time.model()

    def round_seconds(self, prefill_sms: int, tokens: int) -> Optional[float]:
        """See `RoundTimeModel.seconds`."""
        return self._round_time.seconds(prefill_sms, tokens)

    def observe_arrival(self, now, tokens):
        last, self._last_arrival = self._last_arrival, now
        if last is not None and now > last:
            self._arrival_rate = _smooth(self._arrival_rate, tokens / (now - last), self.smoothing)

    def decode_demand(self, decode_requests: int) -> int:
        """Fewest decode SMs within tolerance of the whole GPU at this batch size."""
        bucket = self._bucket(decode_requests)
        full = self._step_time.get((self.total_sms, bucket))
        prior = self.decode_share_prior * self.total_sms
        for level in self.decode_levels:
            time = self._step_time.get((level, bucket))
            if full is not None and time is not None:
                if time <= full * (1 + self.decode_tolerance):
                    return level
            elif level >= prior:
                return level
        return self.total_sms

    def choose_prefill(self, state):
        partitions = [level for level in self.prefill_levels if level < self.total_sms]
        if not partitions:
            return self.total_sms
        floor = self.min_prefill_share * self.total_sms
        partitions = [p for p in partitions if p >= floor] or partitions[-1:]
        if state.oldest_wait > self.max_wait:
            return partitions[-1]
        decode_floor = self.decode_demand(state.decode_requests)
        allowed = [p for p in partitions if self.decode_beside(p) >= decode_floor]
        allowed = allowed or partitions[:1]
        if self.round_model() is None:
            return allowed[-1]
        # The round's throughput must cover the arrivals plus the backlog over the drain time.
        demand = (self._arrival_rate or 0.0) + (
            state.round_tokens + state.queued_tokens
        ) / self.drain_time
        for p in allowed:
            if state.round_tokens / self.round_seconds(p, state.round_tokens) >= demand:
                return p
        return allowed[-1]


class DrainSmScheduler(CoresidentSmScheduler):
    """For decode over every SM: prefill gets the smallest share whose measured rate
    computes the round's and the queued prompt tokens within `drain_time`, else the
    largest share below the whole GPU (decode needs some SMs prefill cannot occupy).
    Only rounds of at least `min_tokens` measure a share's rate; an unmeasured share is
    estimated in proportion to its size."""

    def __init__(
        self,
        total_sms,
        decode_levels,
        prefill_levels,
        drain_time: float = 0.2,
        min_tokens: int = 1,
        smoothing: float = 0.2,
    ):
        super().__init__(total_sms, decode_levels, prefill_levels)
        self.drain_time = drain_time
        self.min_tokens = max(1, min_tokens)
        self.smoothing = smoothing
        self._rate: Dict[int, float] = {}  # prefill SMs -> prompt tokens per second

    def observe_round(self, prefill_sms, tokens, seconds):
        if tokens >= self.min_tokens and seconds > 0:
            rate = tokens / seconds
            self._rate[prefill_sms] = _smooth(self._rate.get(prefill_sms), rate, self.smoothing)

    def rate(self, prefill_sms: int) -> Optional[float]:
        """Prompt tokens per second on `prefill_sms` SMs, measured or estimated."""
        if prefill_sms in self._rate:
            return self._rate[prefill_sms]
        per_sm = [rate / sms for sms, rate in self._rate.items()]
        return max(per_sm) * prefill_sms if per_sm else None

    def choose_prefill(self, state):
        partitions = [level for level in self.prefill_levels if level < self.total_sms]
        if not partitions:
            return self.total_sms
        demand = state.round_tokens + state.queued_tokens
        for level in partitions:
            rate = self.rate(level)
            if rate is None or demand <= rate * self.drain_time:
                return level
        return partitions[-1]


class LatencySmScheduler(CoresidentSmScheduler):
    """For decode over every SM: each prefill round gets the share that adds the least
    request latency.

    A round of `n` prompt tokens on `p` SMs takes `R(p) = c + a * n / p` seconds (a fixed
    cost per round plus the tokens over a throughput proportional to the share). While it
    runs, decode steps take `s(p) = 1 + k * p` times as long as without it: prefill's
    blocks keep up to `p` SMs from decode. Over the round, every prompt in it or queued
    behind it waits `R(p)` for its first token, and every decoding request loses
    `R(p) * (1 - 1 / s(p))` of progress, so a share `p` costs

        R(p) * (prompts waiting + decoding requests * (1 - 1 / s(p)))

    request-seconds; the round gets the share of least cost. `c`, `a` and `k` are fitted
    online from the rounds and the decode steps beside them (`k` starts at 1 / total SMs:
    decode losing every SM prefill holds), and a level whose own rounds or decode steps
    were measured uses those: its round times scaled by how far its rounds ran from the
    fit, and its measured slowdown. The policy has no tuned constants; it trades off in
    the units of the latency it reduces. While no decode request runs, prefill gets its
    largest level.
    """

    def __init__(self, total_sms, decode_levels, prefill_levels, smoothing: float = 0.2):
        super().__init__(total_sms, decode_levels, prefill_levels)
        self.smoothing = smoothing
        self.rounds = RoundTimeModel(smoothing)
        # Batch bucket -> decode step seconds without a prefill round.
        self._alone: Dict[int, float] = {}
        self._slowdown_per_sm: float = 1.0 / total_sms
        # Prefill SMs -> measured round time over the fit's, and decode slowdown beside it.
        self._round_ratio: Dict[int, float] = {}
        self._level_slowdown: Dict[int, float] = {}

    @staticmethod
    def _bucket(requests: int) -> int:
        return 1 << max(0, math.ceil(math.log2(max(1, requests))))

    def observe_round(self, prefill_sms, tokens, seconds):
        if not tokens or seconds <= 0 or not prefill_sms:
            return
        self.rounds.observe(prefill_sms, tokens, seconds)
        fitted = self.rounds.seconds(prefill_sms, tokens)
        if fitted:
            ratios = self._round_ratio
            ratios[prefill_sms] = _smooth(ratios.get(prefill_sms), seconds / fitted, self.smoothing)

    def observe_step(self, decode_sms, decode_requests, seconds, prefill_sms=0):
        if not decode_requests or seconds <= 0 or decode_sms != self.total_sms:
            return
        bucket = self._bucket(decode_requests)
        if not prefill_sms:
            self._alone[bucket] = _smooth(self._alone.get(bucket), seconds, self.smoothing)
            return
        alone = self._alone.get(bucket)
        if alone is not None:
            slowdown = max(1.0, seconds / alone)
            per_sm = (slowdown - 1.0) / prefill_sms
            self._slowdown_per_sm = _smooth(self._slowdown_per_sm, per_sm, self.smoothing)
            levels = self._level_slowdown
            levels[prefill_sms] = _smooth(levels.get(prefill_sms), slowdown, self.smoothing)

    def slowdown(self, prefill_sms: int) -> float:
        """Decode step time beside a round on `prefill_sms` SMs over the time without one."""
        measured = self._level_slowdown.get(prefill_sms)
        return measured if measured is not None else 1.0 + self._slowdown_per_sm * prefill_sms

    def round_seconds(self, prefill_sms: int, tokens: int) -> float:
        """Estimated seconds of a round of `tokens` prompt tokens on `prefill_sms` SMs."""
        return self.rounds.seconds(prefill_sms, tokens) * self._round_ratio.get(prefill_sms, 1.0)

    def cost(self, prefill_sms: int, state: SmState) -> float:
        """Request-seconds a round of the state's tokens on `prefill_sms` SMs adds."""
        seconds = self.round_seconds(prefill_sms, state.round_tokens)
        waiting = state.round_requests + state.queued_requests
        lost = state.decode_requests * (1.0 - 1.0 / self.slowdown(prefill_sms))
        return seconds * (waiting + lost)

    def choose_prefill(self, state):
        partitions = [level for level in self.prefill_levels if level < self.total_sms]
        if not partitions:
            return self.total_sms
        if self.rounds.model() is None:
            return partitions[-1]
        return min(partitions, key=lambda level: self.cost(level, state))



class RateSmScheduler(CoresidentSmScheduler):
    """For decode over every SM: prefill gets the share that costs request latency at the
    lowest rate, judged from what each share was measured to do.

    Under steady load the prefill ranks run rounds back to back (a joint forward runs
    whenever any engine of the expert-parallel group has prompts), so a share's effect on
    decode lasts as long as the share is used, not as long as one round. Per second, a
    share `p` costs

        D * (1 - r_min / r_p) + lambda * 1.5 * R_p(n) / (1 - rho_p)

    request-seconds: `D` decoding requests progress `r_min / r_p` as fast as beside the
    share that slows them least (`r_p`: decode step time beside rounds on `p` SMs over the
    mean step time at the same batch size), and prompts arriving at `lambda` per second
    each wait for the round running when they arrive (half a round on average) and for
    their own (`R_p(n)`: a round of the `n` round and queued prompt tokens on `p` SMs,
    fitted per share as a fixed cost plus a cost per token), stretched by queueing as the
    share's busy fraction `rho_p` (arriving tokens per second times its seconds per
    token) nears 1; a share that cannot keep up costs without bound. A request's latency
    includes its time to first token, so both terms count alike.

    Every term is measured, so the shares are measured first: rounds run on each share
    from the largest down for `block` rounds each, then on the share of least cost, ending
    every `period` rounds with `block` rounds on a neighbouring share (alternately smaller
    and larger) to keep the estimates current. The schedule counts the joint rounds,
    which every engine of an expert-parallel group sees alike, so their survey and probe
    rounds coincide. `block` and `period` set how long estimates take to settle, not
    where they settle."""

    def __init__(
        self,
        total_sms,
        decode_levels,
        prefill_levels,
        block: int = 8,
        period: int = 64,
        smoothing: float = 0.2,
    ):
        super().__init__(total_sms, decode_levels, prefill_levels)
        self.partitions = [level for level in self.prefill_levels if level < total_sms]
        self.block = block
        self.period = period
        self.smoothing = smoothing
        self._rounds: Dict[int, RoundTimeModel] = {}
        self._mean_step: Dict[int, float] = {}  # batch bucket -> mean decode step seconds
        self._ratio: Dict[int, float] = {}  # prefill SMs (0: none) -> r_p
        self._joint_rounds = 0
        self._probe_up = False
        self._best = self.partitions[-1] if self.partitions else total_sms
        self._starts = []  # (seconds, prompts) of this engine's recent rounds

    @staticmethod
    def _bucket(requests: int) -> int:
        return 1 << max(0, math.ceil(math.log2(max(1, requests))))

    def observe_round(self, prefill_sms, tokens, seconds):
        if tokens and seconds > 0 and prefill_sms:
            self._joint_rounds += 1
            model = self._rounds.setdefault(prefill_sms, RoundTimeModel(self.smoothing))
            model.observe(prefill_sms, tokens, seconds)

    def observe_decode_step(self, decode_requests, seconds, prefill_sms):
        if not decode_requests or seconds <= 0:
            return
        bucket = self._bucket(decode_requests)
        mean = _smooth(self._mean_step.get(bucket), seconds, self.smoothing / 8)
        self._mean_step[bucket] = mean
        level = prefill_sms if prefill_sms < self.total_sms else 0
        self._ratio[level] = _smooth(self._ratio.get(level), seconds / mean, self.smoothing / 8)

    def arrival_rate(self, now: float) -> Tuple[float, float]:
        """Prompts and prompt tokens per second this engine started rounds for, over its
        recent rounds."""
        starts = self._starts
        if len(starts) < 2 or now <= starts[0][0]:
            return 0.0, 0.0
        span = now - starts[0][0]
        return (
            sum(prompts for _, prompts, _ in starts) / span,
            sum(tokens for _, _, tokens in starts) / span,
        )

    def rate_cost(self, prefill_sms: int, state: SmState) -> Optional[float]:
        """Request-seconds per second that using `prefill_sms` SMs costs, or None when
        the share is not yet measured."""
        model = self._rounds.get(prefill_sms)
        ratio = self._ratio.get(prefill_sms)
        if model is None or model.model() is None or ratio is None:
            return None
        best = min(self._ratio.values())
        decode = state.decode_requests * (1.0 - best / ratio)
        prompts_per_second, tokens_per_second = self.arrival_rate(state.now)
        # The share's busy fraction: arriving tokens times its seconds per token (rounds
        # batch what arrives, so the fixed cost per round does not limit throughput).
        busy = tokens_per_second * model.model()[1] / prefill_sms
        if busy >= 1.0:
            return math.inf
        wait = 1.5 * model.seconds(prefill_sms, state.round_tokens + state.queued_tokens)
        return decode + prompts_per_second * wait / (1.0 - busy)

    def _scheduled(self) -> Optional[int]:
        """The share the survey or a probe prescribes for the next round, if any."""
        survey = self.block * len(self.partitions)
        rounds = self._joint_rounds
        if rounds < survey:
            return self.partitions[-1 - rounds // self.block]
        phase = (rounds - survey) % self.period
        if phase < self.period - self.block:
            return None
        index = self.partitions.index(self._best)
        if phase == self.period - self.block:
            self._probe_up = not self._probe_up
        step = 1 if self._probe_up else -1
        if not 0 <= index + step < len(self.partitions):
            step = -step
        if not 0 <= index + step < len(self.partitions):
            return None
        return self.partitions[index + step]

    def choose_prefill(self, state):
        if not self.partitions:
            return self.total_sms
        self._starts.append((state.now, state.round_requests, state.round_tokens))
        del self._starts[: -self.period]
        costs = {level: self.rate_cost(level, state) for level in self.partitions}
        known = {level: cost for level, cost in costs.items() if cost is not None}
        if known:
            # Every measured share saturated: the largest keeps the queue shortest.
            self._best = min(known, key=lambda level: (known[level], -level))
        scheduled = self._scheduled()
        return self._best if scheduled is None else scheduled
