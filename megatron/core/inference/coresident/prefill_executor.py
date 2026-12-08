# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run the prompt prefills a co-resident `PrefillOffloadEngine` plans.

The executor's context maps the engine's KV pages and recurrent-state buffers. It
places each planned prompt with `add_request(req, plan=plan)` (no matching, allocation
or registration), runs the forward, and returns the first tokens together with the
prefix-cache states the forward extracted, which the engine commits.

Executors whose prefill ranks form one expert-parallel group agree on every forward
the way native engine ranks do: an executor without a wave runs a dummy forward
whenever a peer prefills.

An executor may offer several SM levels, each a stream confined to some of the GPU's
SMs; its engine picks one per round (see `megatron.core.inference.coresident.sm_scheduler`).
"""

import logging
import time
from dataclasses import dataclass
from typing import Hashable, Optional

import torch
import torch.distributed as dist

from megatron.core.inference.communication.torch_symm_triton.kernel_config import (
    CollectiveGridLimit,
)

from megatron.core.inference.contexts.attention_context.mamba_metadata import (
    PrefixCachedMambaMetadata,
)
from megatron.core.inference.engines.dynamic.engine import DynamicInferenceEngine
from megatron.core.inference.inference_request import DynamicInferenceRequest

logger = logging.getLogger(__name__)


class PrefillExecutorEngine(DynamicInferenceEngine):
    """Holds the executor's controller and context; its request loop is never run.

    Reserves the same dummy recurrent-state slot as `PrefillOffloadEngine`, so both
    contexts lay out the shared recurrent-state buffers identically.
    """

    requires_recurrent_state_dummy_slot = True


def receive_engine_memory(channel) -> tuple[dict, object]:
    """Receive the paired engine's memory: its KV and recurrent-state buffers mapped
    for `shared_cache`, and the shared form of the event that orders its writes."""
    info = channel.recv()
    return {name: channel.open(desc) for name, desc in info["arenas"].items()}, info["ready"]


# The first message of a round whose joint forward runs: ("started", level index).
ROUND_STARTED = "started"


@dataclass
class SmLevel:
    """SMs a prefill round can be confined to."""

    sms: int
    """Number of SMs (the GPU's count for the whole GPU)."""
    stream: torch.cuda.Stream
    """Stream whose kernels run on those SMs."""
    graph_set: Optional[Hashable] = None
    """The context's CUDA graph set captured on `stream` (a graph runs on the SMs of the
    stream it was captured on)."""
    collective_blocks: Optional[int] = None
    """Grid cap of prefill's spinning collectives on this level (`CollectiveGridLimit`);
    None for the config's."""


class PrefillExecutor:
    """Serve prefill waves for the engine rank on this GPU.

    Args:
        engine: An engine built over the paired engine's memory (see
            `receive_engine_memory`); only its controller and context are used.
        channel: `ThreadChannel` to the engine on this GPU.
        ready_handle: The engine's ready event, as the channel shares it.
        lockstep_group: Gloo group of the prefill ranks whose forwards run collectives with
            this executor's (expert- and tensor-parallel peers), or None when it runs alone.
        max_wave_tokens: Cap on the prompt tokens of one wave below the context's step
            budget, e.g. the largest CUDA-graphed prefill step; None for no cap.
        wait_on_host: Wait on the host for the engine's writes before a wave, and for each
            forward right after launching it, instead of ordering the work on the stream.
            Set it when the engine is another thread of this process: then this thread
            never blocks in a CUDA call on work that depends on another thread. Blocking
            copies serialize within a process (e.g. through the driver's staging buffers
            for pageable memory), so a copy here that waited for a forward, whose
            collectives wait for peer GPUs, or for the engine's progress, could hold up
            the engine thread's copies; and a peer's engine that waits for this one
            closes a cycle across ranks.
        sm_levels: `SmLevel`s of increasing size, the last the whole GPU, that the engine
            may confine each round to; default the current stream only.
        context_sync_monitor: A `ContextSyncMonitor` to arm when serving starts and to check
            between rounds, or None.
    """

    # Waves between two log lines of the executor's statistics.
    LOG_INTERVAL = 200

    def __init__(
        self,
        engine,
        channel,
        ready_handle,
        lockstep_group=None,
        max_wave_tokens=None,
        wait_on_host=False,
        sm_levels=None,
        context_sync_monitor=None,
    ):
        self.controller = engine.controller
        self._context_sync_monitor = context_sync_monitor
        total = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
        self.sm_levels = sm_levels or [SmLevel(total, torch.cuda.current_stream())]
        self.context = engine.context
        self.lockstep_group = lockstep_group
        self._channel = channel
        self._ready = channel.open_event(ready_handle)
        self._wait_on_host = wait_on_host
        self._forward_done = torch.cuda.Event()
        metadata = self.context.mamba_metadata
        scratch = {}
        if isinstance(metadata, PrefixCachedMambaMetadata):
            scratch = dict(
                intermediate_ssm=channel.share(metadata.intermediate_ssm_out),
                intermediate_conv=channel.share(metadata.intermediate_conv_out),
            )
        max_tokens = self.context.max_tokens
        if max_wave_tokens is not None:
            max_tokens = min(max_tokens, max_wave_tokens)
        channel.send(
            dict(
                scratch=scratch,
                max_tokens=max_tokens,
                max_requests=self.context.max_requests,
                prefill_sms=[level.sms for level in self.sm_levels],
            )
        )
        # Statistics since the last log line: waves, graphed waves, prompt tokens, the wall
        # time of waves, the part of it spent preparing and launching the forward (host
        # work, mostly Python, that a co-resident engine thread competes with), the part of
        # that spent waiting for the engine's writes, and the time from launching the
        # forward to its end (with `wait_on_host`).
        self._stats = [0, 0, 0, 0.0, 0.0, 0.0, 0.0]
        self._forward_seconds = 0.0
        self._ready_wait = 0.0

    def run(self) -> None:
        """Serve prefill rounds until the engine and every lockstep peer's engine stop.

        Each round, this process asks its engine for work and receives every prompt that
        accumulated since the previous round, possibly none. The ranks sharing experts run
        one joint forward if any of them has prompts; ranks without prompts join with a
        dummy forward. Prompts arriving during a forward wait for the next round, so
        rounds batch whatever load arrives while the previous one computes. A stopped
        engine sends None; its prefill rank keeps joining rounds without prompts until
        every peer's engine has stopped too.

        Each engine also names an SM level and its wave's prompt tokens. The joint forward
        runs on the largest level any of its engines asked for, apart from the whole GPU,
        which engines name while they run no decode request: the whole GPU only when every
        engine names it, so no engine's decode steps compete with it. Before a joint forward
        runs, each engine learns its level (`ROUND_STARTED`), so its decode steps can keep
        off those SMs. Each answer carries the largest wave's tokens (0 when no forward
        ran) and the seconds the joint forward took, apart from waiting for the engine,
        which the engine's scheduler measures.
        """
        flags = torch.zeros(4, dtype=torch.int32)
        stopped = False
        level = self.sm_levels[-1]
        monitor = self._context_sync_monitor
        if monitor is not None:
            monitor.arm()
        self._channel.send((None, 0, 0.0))
        while True:
            message = None if stopped else self._channel.recv()
            if message is None:
                stopped, wave, index, tokens = True, [], 0, 0
            else:
                wave, index, tokens = message
            if self.lockstep_group is not None:
                top = len(self.sm_levels) - 1
                flags[0], flags[1], flags[3] = bool(wave), not stopped, tokens
                flags[2] = index if index < top else -1
                dist.all_reduce(flags, op=dist.ReduceOp.MAX, group=self.lockstep_group)
                any_wave, any_running = bool(flags[0]), bool(flags[1])
                index = int(flags[2]) if flags[2] >= 0 else top
                tokens = int(flags[3])
            else:
                any_wave, any_running = bool(wave), not stopped
            if not any_running:
                return
            reply = None
            seconds = 0.0
            if any_wave:
                if not stopped:
                    self._channel.send((ROUND_STARTED, index))
                start = time.perf_counter()
                self._ready_wait = 0.0
                # The previous round may still run on another level's stream.
                previous, level = level, self.sm_levels[index]
                level.stream.wait_stream(previous.stream)
                self.context.cuda_graph_set = level.graph_set
                # Eager steps launch with the level's cap; its graphs were captured with it.
                # A level without its own cap keeps the process's cap.
                if level.collective_blocks is not None:
                    CollectiveGridLimit.max_blocks = level.collective_blocks
                with torch.cuda.stream(level.stream):
                    if wave:
                        reply = self._prefill(wave)
                    else:
                        self._reset_rows(self.controller.dummy_forward)
                        self._wait_for_forward()
                seconds = time.perf_counter() - start - self._ready_wait
            if not stopped:
                self._channel.send((reply, tokens if any_wave else 0, seconds))
            if monitor is not None:
                monitor.maybe_check()

    def _reset_rows(self, step=None) -> None:
        """Clear rows without touching slots: the engine owns every live recurrent state."""
        context = self.context
        if context.is_hybrid_model:
            context.mamba_metadata.request_to_mamba_state_idx.fill_(-1)
        if step is None:
            context.reset(preserve_prefix_cache=True)
        else:
            step()

    def _prefill(self, wave):
        start = time.perf_counter()
        reply = self._prefill_wave(wave)
        stats = self._stats
        stats[0] += 1
        stats[2] += sum(entry[-1].chunk_length for entry in wave)
        stats[3] += time.perf_counter() - start
        stats[4] += self._launched - start
        stats[5] += self._ready_wait
        stats[6] += self._forward_seconds
        if stats[0] == self.LOG_INTERVAL:
            waves, graphed, tokens, wall, launch, ready, forward = stats
            logger.info(
                "prefill executor: %d waves (%d as CUDA graphs), %.0f prompt tokens, "
                "%.2f ms per wave, %.2f ms of it until the forward is launched "
                "(%.2f ms waiting for the engine), %.2f ms from launch to its end",
                waves,
                graphed,
                tokens / waves,
                wall / waves * 1e3,
                launch / waves * 1e3,
                ready / waves * 1e3,
                forward / waves * 1e3,
            )
            self._stats = [0, 0, 0, 0.0, 0.0, 0.0, 0.0]
        return reply

    def _prefill_wave(self, wave):
        context = self.context
        controller = self.controller
        self._reset_rows()
        # The engine initialized new pages and committed earlier prefix-cache states.
        if self._wait_on_host:
            start = time.perf_counter()
            self._ready.synchronize()
            self._ready_wait = time.perf_counter() - start
        else:
            self._ready.wait()
        for request_id, tokens, sampling_params, hashes, start, matched, plan in wave:
            if plan.new_block_ids is not None:
                plan.new_block_ids = torch.tensor(plan.new_block_ids, dtype=torch.int32)
            request = DynamicInferenceRequest(
                request_id=request_id,
                prompt_tokens=torch.as_tensor(tokens, device="cuda"),
                sampling_params=sampling_params,
                block_size_tokens=context.block_size_tokens,
                enable_prefix_caching=context.enable_prefix_caching,
                precomputed_block_hashes=hashes,
            )
            # Resume where the request's earlier chunks stopped.
            request.finished_chunk_token_count = start
            request.remaining_prompt_tokens = request.prompt_tokens[start:]
            request.num_matched_prefix_blocks = matched
            context.add_request(request, plan.chunk_length, plan=plan)
        inputs, positions, _ = controller._dynamic_step_context_init()
        self._stats[1] += context.using_cuda_graph_this_step()
        controller._dynamic_step_forward_logits(inputs, positions)
        self._launched = time.perf_counter()
        self._wait_for_forward()
        self._forward_seconds = time.perf_counter() - self._launched
        commit = self._collect_cache_states()
        controller._dynamic_step_sample_logits()
        first_tokens = controller._sampled_tokens_cuda[: len(wave)].tolist()
        return first_tokens, commit, self._first_token_scores(len(wave))

    def _wait_for_forward(self) -> None:
        """With `wait_on_host`, wait until the forward and its collectives finish."""
        if self._wait_on_host:
            self._forward_done.record()
            self._forward_done.synchronize()

    def _first_token_scores(self, count):
        """Log-prob and top-n log-probs of each request's sampled token, where requested.

        Returns None when no request asked for them; otherwise one `(log_prob, top_n)`
        entry per request, with `top_n` as `(log_probs, token_ids)` lists or None. For a
        prompt chunk that is not the last, the entry is ignored by the engine.
        """
        controller = self.controller
        return_log_probs, return_top_n = controller._dynamic_step_log_probs_bookkeeping()
        if not (return_log_probs or return_top_n):
            return None
        log_probs, log_probs_tensor = controller._dynamic_step_calculate_log_probs()
        top_n = (
            controller._dynamic_step_calculate_top_n_logprobs(log_probs_tensor)
            if return_top_n
            else None
        ) or {}
        scores = []
        for row in range(count):
            row_top = top_n.get(row)
            if row_top:
                values, indices = row_top[-1]
                row_top = (values.tolist(), indices.tolist())
            scores.append((log_probs[row][-1], row_top or None))
        return scores

    def _collect_cache_states(self):
        """Describe the prefix-cache states this forward extracted for the engine to commit."""
        context = self.context
        metadata = context.mamba_metadata
        if not isinstance(metadata, PrefixCachedMambaMetadata):
            return [], [], [], []
        intermediate_bids, src_offsets, eos_bids, eos_rows = metadata.collect_commit_records(
            context
        )
        eos_live_slots = metadata.request_to_mamba_state_idx[
            torch.tensor(eos_rows, dtype=torch.int64)
        ].tolist()
        metadata.clear_intermediate_state(context)
        return intermediate_bids, src_offsets, eos_bids, eos_live_slots
