# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A dynamic inference engine whose prompt prefills run in a co-resident executor.

The executor runs on another thread of this process, in its own green context on the
same GPU, and addresses the same KV pages and
recurrent-state buffers. The engine keeps scheduling, page allocation, the
prefix cache and the request lifecycle, and runs decode forwards only. For each wave
of new prompts it plans pages and recurrent-state slots (`DynamicInferenceContext.
plan_prefill`) and sends the plans to the prefill executor on its GPU, which computes
them in place while the engine keeps decoding. Finished prompts join the decode batch
through the same admission path a KV handoff uses.
"""

import logging
import time
from collections import deque
from dataclasses import replace

import torch

from megatron.core.inference.contexts.dynamic_context import ContextOverflowError
from megatron.core.inference.disaggregation.decode_admission import (
    additional_decode_blocks,
    admit_prefilled_decode,
    can_admit_prefilled_decode,
)
from megatron.core.inference.engines.dynamic.engine import DynamicInferenceEngine
from megatron.core.inference.inference_request import (
    DynamicInferenceEvent,
    DynamicInferenceEventType,
    Status,
)
from megatron.core.inference.coresident.ipc import inference_state_arenas
from megatron.core.inference.coresident.prefill_executor import ROUND_STARTED
from megatron.core.inference.coresident.sm_scheduler import (
    DemandSmScheduler,
    RateSmScheduler,
    SmDecision,
    SmState,
)
from megatron.core.transformer.cuda_graphs import CudaGraphManager

logger = logging.getLogger(__name__)


def default_sm_scheduler(drain_time: float):
    """The SM scheduler of an engine: `DemandSmScheduler` when decode steps can be confined
    to partitions, else `RateSmScheduler` (decode always over every SM)."""

    def build(total_sms, decode_levels, prefill_levels, wave_tokens):
        if len(decode_levels) > 1:
            return DemandSmScheduler(
                total_sms, decode_levels, prefill_levels, drain_time=drain_time
            )
        return RateSmScheduler(total_sms, decode_levels, prefill_levels)

    return build


class PrefillOffloadEngine(DynamicInferenceEngine):
    """Decode-only engine paired with a prefill rank that shares its memory."""

    # The prefill rank's expert-parallel dummy forwards use the reserved slot, so they
    # never write a recurrent-state slot that belongs to a live request.
    requires_recurrent_state_dummy_slot = True

    def __init__(self, controller, context):
        config = context.config
        offload = config.prefill_offload
        if context.num_speculative_tokens:
            raise ValueError("prefill_offload does not support speculative decoding")
        if not context.enable_prefix_caching:
            raise ValueError("prefill_offload requires prefix caching")
        super().__init__(controller, context)
        # Decode steps confined to an SM partition (disjoint from the prefill level that
        # complements it) replay their own CUDA graphs, captured on the partition's stream:
        # a graph runs on the SMs of the stream it was captured on.
        total_sms = torch.cuda.get_device_properties(
            torch.cuda.current_device()
        ).multi_processor_count
        self._total_sms = total_sms
        for sms, stream in sorted(offload.decode_partitions.items()):
            self._capture_decode_graphs(sms, stream)
        # Planned prompts hold pages and recurrent-state slots before they own a row.
        context.kv_transfer_enabled = True
        self._offloaded = deque()  # request ids waiting for a prefill wave
        self._offload_times = {}  # request id -> when it first waited for a round
        self._wave = None  # [(request_id, plan)] the prefill rank is computing
        self._round_done = False
        # (request_id, blocks, mamba_idx, first_token, first-token scores) ready for decode.
        self._prefilled = deque()
        # Requests between prompt chunks: request_id -> (blocks so far, recurrent-state slot).
        self._chunked = {}

        # Hand the prefill rank this engine's KV and recurrent-state memory, then map
        # the buffers its forward extracts prefix-cache states into.
        self._channel = offload.channel
        self._engine_group = offload.engine_group
        channel = self._channel
        self._ready = channel.new_event()
        self._ready.record()
        channel.send(
            dict(
                arenas={n: channel.share(t) for n, t in inference_state_arenas(context).items()},
                ready=channel.share_event(self._ready),
            )
        )
        peer = channel.recv()
        self._scratch = {name: channel.open(desc) for name, desc in peer["scratch"].items()}
        # A wave must fit the prefill rank's step budget, not this engine's.
        self._wave_tokens = peer["max_tokens"]
        self._wave_requests = peer["max_requests"]
        # Which SMs decode steps and prefill rounds use, decided every step.
        self._prefill_levels = list(peer["prefill_sms"])
        decode_levels = sorted(offload.decode_partitions) + [total_sms]
        factory = offload.sm_scheduler or default_sm_scheduler(offload.prefill_drain_time)
        self.sm_scheduler = factory(
            total_sms, decode_levels, self._prefill_levels, self._wave_tokens
        )
        self._wave_token_count = 0
        self._round_prefill_sms = 0  # SMs of the joint prefill forward running now
        self._decode_sms = total_sms  # SMs of the decode steps since the last step
        self._step_prefill_sms = 0  # SMs of the prefill round beside them (0: none)
        self._round_started_at = None  # when the running round's forward started
        self._steps_beside = []  # (start, end, decode SMs, requests) of steps beside it
        self._last_step = None
        self._level_rounds = {}
        self._level_steps = {}  # decode SMs -> [decode steps, seconds]
        # The prefill rank's answer to the current round (the first asks for a wave).
        self._reply = self._channel.recv_async()

    def _capture_decode_graphs(self, sms: int, stream: torch.cuda.Stream) -> None:
        """Capture the decode graphs again on `stream`, as the graph set of `sms` SMs."""
        previous = torch.cuda.current_stream()
        capture_stream = CudaGraphManager.global_capture_stream
        stream.wait_stream(previous)
        torch.cuda.set_stream(stream)
        CudaGraphManager.global_capture_stream = stream
        try:
            self.context.cuda_graph_set = sms
            self.create_cuda_graphs()
        finally:
            self.context.cuda_graph_set = None
            CudaGraphManager.global_capture_stream = capture_stream
            torch.cuda.set_stream(previous)
            previous.wait_stream(stream)

    def _poll_reply(self, wait: bool) -> bool:
        """Whether the prefill rank answered its round; records the levels of joint
        forwards that started meanwhile. With `wait`, waits for the answer."""
        while wait or self._reply.done():
            message = self._reply.result()
            if not (isinstance(message, tuple) and message[0] == ROUND_STARTED):
                return True
            self._round_prefill_sms = self._prefill_levels[message[1]]
            self._round_started_at = time.perf_counter()
            self._reply = self._channel.recv_async()
        return False

    # ------------------------------------------------------------------
    # Engine-loop hooks
    # ------------------------------------------------------------------

    @property
    def pending_kv_import_count(self) -> int:
        """Prompts queued for, or being computed by, the prefill rank."""
        return len(self._offloaded) + len(self._wave or ()) + len(self._prefilled)

    @property
    def max_prompt_tokens(self) -> int:
        """Longer prompts than one prefill step holds run as consecutive chunks."""
        return self.context.max_sequence_length

    def _unsupported_request_error(self, request):
        """Prompt log-probs are not produced by the prefill rank."""
        params = request.sampling_params
        if (params.return_log_probs or params.top_n_logprobs > 0) and not (
            params.skip_prompt_log_probs
        ):
            return ValueError("prefill_offload serves generated-token log-probs only")
        return None

    @property
    def has_admittable_kv_import(self) -> bool:
        """Whether a prefilled prompt is waiting at the decode admission point."""
        return bool(self._prefilled)

    def schedule_requests(self) -> int:
        """Receive requests, collect prefill results and answer the prefill rank."""
        # Requests the last step evicted for memory; they resume first, as natively,
        # behind a prompt that is between chunks.
        evicted = list(self.waiting_request_ids)
        self.waiting_request_ids.clear()
        result = super().schedule_requests()
        if evicted:
            chunked = []
            while self._offloaded and self._offloaded[0] in self._chunked:
                chunked.append(self._offloaded.popleft())
            self._offloaded.extendleft(reversed(chunked + evicted))
        # Every new or evicted prompt goes to the prefill rank, so the engine's own
        # admission path only ever sees prefilled requests.
        scheduler = self.sm_scheduler
        now = time.perf_counter()
        if self._last_step is not None:
            seconds = now - self._last_step
            step = (self._last_step, now, self._decode_sms, self.context.total_request_count)
            scheduler.observe_decode_step(
                step[3], seconds, self._step_prefill_sms or self._round_prefill_sms
            )
            if self._step_prefill_sms or self._round_prefill_sms:
                # Attributed to the round once its forward's time is known.
                self._steps_beside.append(step)
            else:
                scheduler.observe_step(step[2], step[3], seconds)
            if self.context.total_request_count:
                steps = self._level_steps.setdefault(self._decode_sms, [0, 0.0])
                steps[0] += 1
                steps[1] += seconds
        self._last_step = now
        arrived = 0
        for request_id in self.waiting_request_ids:
            if request_id not in self._offload_times:
                self._offload_times[request_id] = now
                arrived += self.get_request(request_id).remaining_prompt_length
        if arrived:
            scheduler.observe_arrival(now, arrived)
        self._offloaded.extend(self.waiting_request_ids)
        self.waiting_request_ids.clear()
        round_tokens, started = 0, False
        if self._round_done:
            self._round_done = False
            # The model-parallel coordinator saw its prefill rank answer; every peer's
            # prefill rank finished the same joint forward, so its answer is there too.
            self._poll_reply(wait=True)
            reply, done_tokens, done_seconds = self._reply.result()
            if done_tokens:
                scheduler.observe_round(self._round_prefill_sms, done_tokens, done_seconds)
            # Decode steps that ran entirely within the round's forward measure the
            # slowdown beside it; steps that only partly overlapped it measure neither.
            if self._round_prefill_sms and self._round_started_at is not None:
                end = self._round_started_at + done_seconds
                for start, stop, decode_sms, requests in self._steps_beside:
                    if start >= self._round_started_at and stop <= end:
                        scheduler.observe_step(
                            decode_sms,
                            requests,
                            stop - start,
                            prefill_sms=self._round_prefill_sms,
                        )
            self._steps_beside.clear()
            self._round_started_at = None
            self._round_prefill_sms = 0
            if reply is not None:
                self._collect_wave(reply)
            # Each answer is one round of the prefill replica: every engine sends what
            # accumulated since the last round, possibly nothing, and the prefill ranks run
            # one joint forward if any of them has prompts.
            wave = self._start_wave()
            round_tokens, started = self._wave_token_count, True
        decision = scheduler.decide(
            SmState(
                now=now,
                decode_requests=self.context.total_request_count,
                round_prefill_sms=self._round_prefill_sms,
                round_tokens=round_tokens,
                queued_tokens=sum(
                    self.get_request(request_id).remaining_prompt_length
                    for request_id in self._offloaded
                ),
                oldest_wait=(
                    now - self._offload_times.get(self._offloaded[0], now)
                    if self._offloaded
                    else 0.0
                ),
                round_requests=len(wave) if started else 0,
                queued_requests=len(self._offloaded),
            )
        )
        if started:
            self._channel.send(
                (wave, self._prefill_levels.index(decision.prefill_sms), round_tokens)
            )
            self._reply = self._channel.recv_async()
            if wave:
                self._count_level(decision)
        # This step's decode SMs: the whole GPU, or a partition beside the running round.
        self._decode_sms = decision.decode_sms
        # The SMs of the prefill round that runs beside this step, if any.
        self._step_prefill_sms = (
            decision.prefill_sms if started and round_tokens else self._round_prefill_sms
        )
        self.context.cuda_graph_set = (
            None if decision.decode_sms == self._total_sms else decision.decode_sms
        )
        return result

    def _count_level(self, decision: SmDecision) -> None:
        rounds = self._level_rounds
        key = (decision.decode_sms, decision.prefill_sms)
        rounds[key] = rounds.get(key, 0) + 1
        if sum(rounds.values()) == 500:
            steps = self._level_steps
            total = sum(count for count, _ in steps.values()) or 1
            logger.info(
                "co-resident SM levels (decode SMs, prefill SMs) of the last 500 rounds: %s; "
                "decode steps since then per decode SMs: %s",
                dict(sorted(rounds.items())),
                {
                    sms: f"{count / total:.1%} of {total}, {1e3 * seconds / count:.2f} ms"
                    for sms, (count, seconds) in sorted(steps.items())
                },
            )
            rounds.clear()
            steps.clear()

    def _engine_world_group(self):
        return self._engine_group

    def _prefill_round_done(self) -> bool:
        return self._poll_reply(wait=False)

    def _poll_prefill_progress(self) -> None:
        # Every rank, not only the model-parallel coordinator, learns of its prefill
        # rank's rounds starting (and answers a due DECODE_OFF while idle).
        self._poll_reply(wait=False)

    def _on_prefill_round_done(self) -> None:
        # Model-parallel peers must admit the same prompts and plan the same waves at the
        # same step, so they act on the coordinator's broadcast decision.
        self._round_done = True

    async def shutdown(self):
        """Stop the prefill rank once it answers its current round."""
        await super().shutdown()
        self._poll_reply(wait=True)
        self._channel.send(None)
        self._channel.close()

    def schedule_waiting_requests(self) -> None:
        """Admit prefilled prompts into the decode batch."""
        context = self.context
        while self._prefilled and can_admit_prefilled_decode(context, 1):
            request_id, prompt_blocks, mamba_idx, token, score = self._prefilled[0]
            request = self.get_request(request_id)
            count = additional_decode_blocks(
                len(request.prompt_tokens), 1, context.block_size_tokens
            )
            continuation = []
            if count:
                allocated = context.kv_block_allocator.allocate_memory_blocks(count)
                if allocated is None:
                    return
                continuation = allocated.tolist()
                context._queue_kv_page_zeroing(continuation)
            self._prefilled.popleft()
            self._admit(request, prompt_blocks, mamba_idx, token, score, continuation)

    # ------------------------------------------------------------------
    # Prefill waves
    # ------------------------------------------------------------------

    def _start_wave(self) -> list:
        context = self.context
        rows = min(
            self._wave_requests,
            context.max_requests - context.total_request_count - len(self._prefilled),
        )
        tokens = 0
        wave = []
        messages = []
        while self._offloaded and len(wave) < rows:
            request = self.get_request(self._offloaded[0])
            if request.generated_tokens:
                raise NotImplementedError("prefill_offload does not recompute evicted decodes")
            if request.sampling_params.num_tokens_to_generate == 0:
                # Aborted before its prefill finished.
                self._offloaded.popleft()
                self._offload_times.pop(request.request_id, None)
                self._release_chunked(request.request_id)
                self._complete_without_forward(request)
                continue
            # Prompts longer than the prefill budget run as consecutive chunks, one per wave.
            chunk = self._chunk_length(request, self._wave_tokens - tokens, first=not wave)
            if chunk is None:
                break
            # Admit as native scheduling does: a new prompt waits while decode requests are
            # paused for memory, and any chunk needs pages beyond the decode reserve.
            # (The token check is the decode step budget; prefill tokens have their own.)
            continuing = request.request_id in self._chunked
            can_add, _, kv_available = context.check_availability(request, chunk)
            if not kv_available or not (continuing or can_add):
                break
            if not continuing:
                # A planned prompt holds its pages until it joins the decode batch; keep the
                # next page of every running request free so decodes are not evicted for it.
                allocator = context.kv_block_allocator
                needed = context._compute_prefix_match(request, chunk).num_blocks_from_pool
                if allocator.get_allocatable_count() < needed + context.total_request_count:
                    break
            prior, mamba_idx = self._chunked.get(request.request_id, ([], None))
            if request.finished_chunk_token_count and not prior:
                raise RuntimeError(
                    f"Request {request.request_id} resumes at token "
                    f"{request.finished_chunk_token_count} without its earlier chunks"
                )
            start = request.finished_chunk_token_count
            matched_prefix_blocks = request.num_matched_prefix_blocks
            try:
                plan = context.plan_prefill(
                    request, chunk, prior_block_ids=prior, mamba_idx=mamba_idx
                )
            except ContextOverflowError:
                break
            self._offloaded.popleft()
            wave.append((request.request_id, plan))
            # Plain lists only: a tensor would be pickled with its storage.
            blocks = plan.new_block_ids.tolist() if plan.new_block_ids is not None else None
            messages.append(
                (
                    request.request_id,
                    self._channel.share_tokens(request.prompt_tokens),
                    request.sampling_params,
                    request.precomputed_block_hashes,
                    start,
                    matched_prefix_blocks,
                    replace(plan, new_block_ids=blocks),
                )
            )
            tokens += plan.match.effective_prefill_chunk_length
            if tokens >= self._wave_tokens:
                break
        self._wave_token_count = tokens
        if wave:
            # The prefill rank waits for this engine's page initialization and
            # prefix-cache commits before writing the same memory.
            self._ready.record()
            self._wave = wave
        return messages

    def _chunk_length(self, request, budget: int, first: bool):
        """Prompt tokens the request's next chunk spans, or None to wait for the next wave.

        As in native chunked prefill, a cached prefix does not consume the budget: a first
        chunk spans the skippable prefix plus up to `budget` computed tokens. Otherwise a
        long cached prefix would be recomputed chunk by chunk, since only a first chunk can
        restore a cached recurrent state. A partial chunk ends on a block boundary so the
        recurrent states at later block boundaries stay extractable; the first chunk of a
        wave may end elsewhere when the budget holds less than a block.
        """
        context = self.context
        remaining = request.remaining_prompt_length
        skip = 0
        if request.finished_chunk_token_count == 0:
            skip = context._compute_prefix_match(request, remaining).prefix_skip_tokens
            skip = min(skip, remaining - 1)
        chunk = skip + min(remaining - skip, budget)
        if chunk < remaining:
            block_size = context.block_size_tokens
            end = (request.finished_chunk_token_count + chunk) // block_size * block_size
            if end - request.finished_chunk_token_count > skip:
                chunk = end - request.finished_chunk_token_count
            elif not first:
                return None
        return chunk

    def _collect_wave(self, reply) -> None:
        first_tokens, commit, scores = reply
        context = self.context
        unfinished = []
        scores = scores or [None] * len(first_tokens)
        for (request_id, plan), token, score in zip(
            self._wave, first_tokens, scores, strict=True
        ):
            request = self.get_request(request_id)
            # The prefill rank has written these blocks; let later prompts reuse them.
            context.register_prefill_plan(request, plan)
            blocks = list(plan.prior_block_ids) + list(plan.match.matched_block_ids)
            if plan.new_block_ids is not None:
                blocks += plan.new_block_ids.tolist()
            request.finished_chunk_token_count += plan.chunk_length
            request.remaining_prompt_tokens = request.remaining_prompt_tokens[plan.chunk_length :]
            if request.remaining_prompt_length:
                self._chunked[request_id] = (blocks, plan.mamba_idx)
                unfinished.append(request_id)
            else:
                self._chunked.pop(request_id, None)
                self._offload_times.pop(request_id, None)
                self._prefilled.append((request_id, blocks, plan.mamba_idx, token, score))
        # A chunked prompt continues in the next wave.
        self._offloaded.extendleft(reversed(unfinished))
        if context.mamba_slot_allocator is not None:
            context.mamba_slot_allocator.commit_states(
                *commit, self._scratch["intermediate_ssm"], self._scratch["intermediate_conv"]
            )
        self._wave = None

    # ------------------------------------------------------------------
    # Decode admission
    # ------------------------------------------------------------------

    def _release_chunked(self, request_id) -> None:
        """Return the pages and slot of a request dropped between prompt chunks."""
        blocks, mamba_idx = self._chunked.pop(request_id, ([], None))
        if blocks:
            self.context.kv_block_allocator.release_memory_blocks(
                torch.tensor(blocks, dtype=torch.int32, device="cpu")
            )
        if mamba_idx is not None:
            self.context.mamba_metadata.free_slot(mamba_idx)

    def _admit(self, request, prompt_blocks, mamba_idx, token, score, continuation) -> None:
        """Record a prompt's first token and add it to the decode batch."""
        if request.sampling_params.num_tokens_to_generate > 0:
            request.generated_tokens.append(token)
            self._record_first_token_scores(request, score)
            if self.track_generated_token_events:
                event = request.add_event_generated_token(token)
            else:
                event = DynamicInferenceEvent(
                    type=DynamicInferenceEventType.GENERATED_TOKEN, payload={"token_id": token}
                )
            request.ttft = event.timestamp - request.event_add_engine.timestamp
            stop_word_hit = False
            if request.stop_word_ids:
                stop_word_hit, _, _ = self._check_stop_words_for_request_post_append(request)
            if token in self._terminating_token_ids(request) or stop_word_hit:
                request.finish_reason = "stop"
        finished = request.finish_reason == "stop" or (
            len(request.generated_tokens) >= request.sampling_params.num_tokens_to_generate
        )
        if finished:
            blocks = prompt_blocks + continuation
            self.context.kv_block_allocator.release_memory_blocks(
                torch.tensor(blocks, dtype=torch.int32, device="cpu")
            )
            if mamba_idx is not None:
                self.context.mamba_metadata.free_slot(mamba_idx)
            self._complete_without_forward(request)
            return
        admit_prefilled_decode(
            self.context, request, prompt_blocks, continuation, [token], ssm_state_idx=mamba_idx
        )
        if self.use_coordinator and self.is_mp_coordinator:
            self._try_send_streaming_partials()

    def _record_first_token_scores(self, request, score) -> None:
        """Record the first token's log-probs as a native prefill step would."""
        if score is None:
            return
        log_prob, top_n = score
        if request.sampling_params.return_log_probs:
            request.generated_log_probs = [log_prob]
        if top_n is not None and request.sampling_params.top_n_logprobs > 0:
            detokenize = self.controller.tokenizer.detokenize
            request.generated_top_n_logprobs = [
                {detokenize([token_id]): value for value, token_id in zip(*top_n)}
            ]

    def _complete_without_forward(self, request) -> None:
        entry = self.requests.pop(request.request_id)
        self._set_finish_reason(request)
        request.generated_length = len(request.generated_tokens)
        request.status = Status.COMPLETED
        self._complete_request(entry, reply_now=True)
        if self.use_coordinator and self.is_mp_coordinator:
            self._partial_emit_lengths.pop(request.request_id, None)
