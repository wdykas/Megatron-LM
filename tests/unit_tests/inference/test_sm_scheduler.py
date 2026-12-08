# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The co-resident SM schedulers: which SMs decode steps and prefill rounds use."""

import pytest

from megatron.core.inference.coresident.sm_scheduler import (
    DemandSmScheduler,
    DrainSmScheduler,
    FixedSplitScheduler,
    RateSmScheduler,
    SmState,
)

TOTAL = 152
# Disjoint splits: decode partitions and the prefill partitions of the remaining SMs.
DECODE = [40, 72, 112]
PREFILL = [TOTAL - sms for sms in DECODE]


def state(decode=32, running=0, round_tokens=0, queued=0, wait=0.0):
    return SmState(
        now=0.0,
        decode_requests=decode,
        round_prefill_sms=running,
        round_tokens=round_tokens,
        queued_tokens=queued,
        oldest_wait=wait,
    )


def test_whole_gpu_for_each_role_when_the_other_is_idle():
    scheduler = FixedSplitScheduler(TOTAL, DECODE, PREFILL + [TOTAL], prefill_sms=80)
    # No decode request: a round gets the whole GPU, or the largest prefill level.
    assert scheduler.decide(state(decode=0, round_tokens=1000)).prefill_sms == TOTAL
    partitions_only = FixedSplitScheduler(TOTAL, DECODE, PREFILL, prefill_sms=80)
    assert partitions_only.decide(state(decode=0, round_tokens=1000)).prefill_sms == 112
    # No round running or starting: decode steps get the whole GPU.
    assert scheduler.decide(state()).decode_sms == TOTAL
    # A round starting now and one running keep decode on the disjoint partition.
    decision = scheduler.decide(state(round_tokens=1000))
    assert (decision.decode_sms, decision.prefill_sms) == (72, 80)
    assert scheduler.decide(state(running=112)).decode_sms == 40
    assert scheduler.decide(state(running=TOTAL)).decode_sms == 40


def test_demand_keeps_the_queue_stable_with_the_fewest_prefill_sms():
    scheduler = DemandSmScheduler(
        TOTAL, DECODE, PREFILL, drain_time=0.1, decode_share_prior=0.2
    )
    # Before any round is measured, prefill gets the largest share decode can spare.
    assert scheduler.decide(state(round_tokens=4000)).prefill_sms == 112
    scheduler.observe_round(40, tokens=4000, seconds=0.1)  # 1000 tokens/s per SM
    # Prefill never gets less than about half the GPU while prompts wait (not 40).
    assert scheduler.decide(state(round_tokens=3000)).prefill_sms == 80
    assert scheduler.decide(state(round_tokens=3000, queued=4000)).prefill_sms == 80
    assert scheduler.decide(state(round_tokens=8000, queued=50_000)).prefill_sms == 112
    # Arrivals add to the demand.
    scheduler.observe_arrival(0.0, 0)
    scheduler.observe_arrival(1.0, 100_000)
    assert scheduler.decide(state(round_tokens=1000)).prefill_sms == 112


def test_demand_models_a_fixed_cost_per_round():
    scheduler = DemandSmScheduler(
        TOTAL, DECODE, PREFILL, drain_time=0.1, decode_share_prior=0.2
    )
    # 20 ms per round plus 1 ms per token per SM.
    scheduler.observe_round(80, tokens=800, seconds=0.03)
    scheduler.observe_round(80, tokens=8000, seconds=0.12)
    cost, per_token = scheduler.round_model()
    assert (cost, per_token) == (pytest.approx(0.02), pytest.approx(0.001))
    assert scheduler.round_seconds(112, 2000) < scheduler.round_seconds(80, 2000)
    # 2000 tokens on 80 SMs: 44k tokens/s covers a 20k demand but not a 50k one.
    assert scheduler.decide(state(round_tokens=2000)).prefill_sms == 80
    assert scheduler.decide(state(round_tokens=2000, queued=3000)).prefill_sms == 112


def test_demand_bounds_prefill_by_measured_decode_needs():
    scheduler = DemandSmScheduler(TOTAL, DECODE, PREFILL, drain_time=0.1)
    scheduler.observe_round(40, tokens=4000, seconds=0.1)
    for sms, seconds in ((TOTAL, 0.010), (112, 0.0105), (72, 0.013), (40, 0.02)):
        scheduler.observe_step(sms, 32, seconds)
    # Decode needs 112 SMs at 32 requests, but prefill keeps its floor of about half...
    assert scheduler.decode_demand(32) == 112
    assert scheduler.decide(state(round_tokens=8000, queued=50_000)).prefill_sms == 80
    # ...and gets the largest share once a prompt waited too long.
    assert scheduler.decide(state(round_tokens=8000, wait=5.0)).prefill_sms == 112
    # A smaller floor lets decode demand win.
    relaxed = DemandSmScheduler(TOTAL, DECODE, PREFILL, drain_time=0.1, min_prefill_share=0)
    relaxed.observe_round(40, tokens=4000, seconds=0.1)
    for sms, seconds in ((TOTAL, 0.010), (112, 0.0105), (72, 0.013), (40, 0.02)):
        relaxed.observe_step(sms, 32, seconds)
    assert relaxed.decide(state(round_tokens=8000, queued=50_000)).prefill_sms == 40


def test_drain_confines_only_prefill():
    scheduler = DrainSmScheduler(TOTAL, [], [40, 72, 136], drain_time=0.1, min_tokens=1000)
    assert scheduler.decide(state(round_tokens=1000)).decode_sms == TOTAL
    scheduler.observe_round(40, tokens=500, seconds=0.1)  # too small to measure
    assert scheduler.rate(40) is None
    scheduler.observe_round(40, tokens=2000, seconds=0.1)  # 20k tokens/s
    assert scheduler.rate(72) == pytest.approx(36_000)
    assert scheduler.decide(state(round_tokens=1500)).prefill_sms == 40
    assert scheduler.decide(state(round_tokens=3000)).prefill_sms == 72
    # While decodes run, the largest partition below the whole GPU is the ceiling.
    assert scheduler.decide(state(round_tokens=8000, queued=50_000)).prefill_sms == 136


def test_latency_trades_decode_slowdown_against_prompt_waits():
    from megatron.core.inference.coresident.sm_scheduler import LatencySmScheduler

    levels = [40, 72, 144]
    scheduler = LatencySmScheduler(TOTAL, [], levels)
    # Before any round is measured, prefill gets its largest partition.
    assert scheduler.decide(state(round_tokens=4000, decode=8)).prefill_sms == 144
    # 10 ms per round plus 1 ms per token per SM; decode 30% slower beside 40 prefill SMs.
    for sms, tokens in ((40, 400), (40, 4000), (144, 14_400)):
        scheduler.observe_round(sms, tokens, 0.01 + 1e-3 * tokens / sms)
    for _ in range(200):
        scheduler.observe_step(TOTAL, 32, 0.010)
        scheduler.observe_step(TOTAL, 32, 0.013, prefill_sms=40)
    assert scheduler.slowdown(40) == pytest.approx(1.3)
    # An unmeasured level's slowdown follows the slowdown per SM.
    assert scheduler.slowdown(144) == pytest.approx(1 + 0.3 * 144 / 40)

    def choice(**kwargs):
        return scheduler.decide(SmState(now=0.0, oldest_wait=0.0, round_prefill_sms=0,
                                        queued_tokens=0, **kwargs)).prefill_sms

    # A small round beside many decodes: its time is mostly the fixed cost, so the
    # smallest share, which slows decode least, costs least.
    assert choice(decode_requests=64, round_tokens=400, round_requests=1) == 40
    # Many long prompts waiting: the time to compute them dominates.
    assert choice(
        decode_requests=8, round_tokens=8000, round_requests=4, queued_requests=200
    ) == 144
    # Without decode requests prefill gets its largest level.
    assert choice(decode_requests=0, round_tokens=400, round_requests=1) == 144


def test_halving_sm_counts():
    from megatron.core.inference.coresident.green_context import halving_sm_counts

    assert halving_sm_counts(152, 8) == [144, 72, 40, 24, 16, 8]
    assert halving_sm_counts(132, 4) == [128, 64, 32, 16, 8, 4]


def test_latency_uses_each_levels_own_measurements():
    from megatron.core.inference.coresident.sm_scheduler import LatencySmScheduler

    scheduler = LatencySmScheduler(TOTAL, [], [24, 40, 144])
    for sms, tokens in ((40, 400), (40, 4000), (144, 14_400)):
        scheduler.observe_round(sms, tokens, 0.01 + 1e-3 * tokens / sms)
    fitted = scheduler.round_seconds(24, 2400)
    # Rounds on 24 SMs run twice as long as the fit predicts.
    for _ in range(200):
        scheduler.observe_round(24, 2400, 2 * fitted)
    assert scheduler.round_seconds(24, 2400) == pytest.approx(2 * fitted, rel=0.05)




def test_rate_surveys_every_share_then_picks_the_cheapest_rate():
    levels = [16, 40, 72, 144, TOTAL]
    # Per share: round seconds (fixed + per 2000 tokens) and decode step time beside it.
    measured = {144: (0.010, 0.005, 0.0076), 72: (0.012, 0.010, 0.0072),
                40: (0.015, 0.018, 0.0069), 16: (0.040, 0.045, 0.00695)}

    def run(scheduler, rounds, tokens):
        chosen, now = [], 0.0
        for _ in range(rounds):
            now += 0.05
            level = scheduler.decide(SmState(
                now=now, decode_requests=64, round_prefill_sms=0, round_tokens=tokens,
                queued_tokens=0, oldest_wait=0.0, round_requests=1)).prefill_sms
            chosen.append(level)
            fixed, per_token, step = measured[level]
            for _ in range(6):
                scheduler.observe_decode_step(64, step, level)
            scheduler.observe_round(level, tokens, fixed + per_token * tokens / 2000)
        return chosen

    # Light prompt load (500 tokens per 50 ms): after surveying each share for a block,
    # largest first, slowed decodes dominate and 40 SMs is cheapest (16 is no faster for
    # decode and its rounds are slow).
    chosen = run(RateSmScheduler(TOTAL, [], levels, block=2, period=8), 11, 500)
    assert chosen[:8] == [144, 144, 72, 72, 40, 40, 16, 16]
    assert chosen[8] == 40
    # Heavy prompt load (2000 tokens per 50 ms): small shares cannot keep up and queueing
    # makes a larger share cheaper.
    assert run(RateSmScheduler(TOTAL, [], levels, block=2, period=8), 11, 2000)[8] > 40
