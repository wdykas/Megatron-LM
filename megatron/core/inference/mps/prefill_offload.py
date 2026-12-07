# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A dynamic inference engine whose prompt prefills run in a co-resident process.

Both processes run on the same GPU under CUDA MPS and address one copy of the KV
pages and recurrent-state buffers. The engine keeps scheduling, page allocation, the
prefix cache and the request lifecycle, and runs decode forwards only. For each wave
of new prompts it plans pages and recurrent-state slots (`DynamicInferenceContext.
plan_prefill`) and sends the plans to its prefill process, which computes them in
place while the engine keeps decoding. Finished prompts join the decode batch through
the same admission path a KV handoff uses.
"""

import pickle
from collections import deque
from dataclasses import replace
from datetime import timedelta
from multiprocessing.connection import Client

import torch
import torch.distributed as dist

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
from megatron.core.inference.mps.ipc import inference_state_arenas, ipc, rebuild_ipc


def pair_store(store_path: str, gpu_rank: int) -> dist.PrefixStore:
    """The node-local store an engine and its prefill process rendezvous through."""
    store = dist.PrefixStore(f"gpu{gpu_rank}", dist.FileStore(store_path, -1))
    # Covers the partner loading the checkpoint and capturing its CUDA graphs.
    store.set_timeout(timedelta(hours=1))
    return store


def pair_socket(store_path: str, gpu_rank: int) -> str:
    """The node-local socket the engine sends prefill waves over."""
    return f"{store_path}.{gpu_rank}.sock"


class PrefillOffloadEngine(DynamicInferenceEngine):
    """Decode-only engine paired with a prefill process that shares its memory."""

    # The prefill process's expert-parallel dummy forwards use the reserved slot, so they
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
        self._offloaded = deque()  # request ids waiting for a prefill wave
        self._wave = None  # [(request_id, plan)] the prefill process is computing
        self._round_done = False
        # (request_id, blocks, mamba_idx, first_token, first-token scores) ready for decode.
        self._prefilled = deque()
        # Requests between prompt chunks: request_id -> (blocks so far, recurrent-state slot).
        self._chunked = {}

        # Hand the prefill process this engine's KV and recurrent-state memory, then map
        # the buffers its forward extracts prefix-cache states into.
        store = pair_store(offload.store_path, offload.gpu_rank)
        self._ready = torch.cuda.Event(interprocess=True)
        self._ready.record()
        store.set(
            "engine",
            pickle.dumps(
                dict(
                    arenas={n: ipc(t) for n, t in inference_state_arenas(context).items()},
                    ready=self._ready.ipc_handle(),
                )
            ),
        )
        peer = pickle.loads(store.get("prefill"))
        self._scratch = {name: rebuild_ipc(desc) for name, desc in peer["scratch"].items()}
        # A wave must fit the prefill process's step budget, not this engine's.
        self._wave_tokens = peer["max_tokens"]
        self._wave_requests = peer["max_requests"]
        self._conn = Client(pair_socket(offload.store_path, offload.gpu_rank), family="AF_UNIX")

    # ------------------------------------------------------------------
    # Engine-loop hooks
    # ------------------------------------------------------------------

    @property
    def pending_kv_import_count(self) -> int:
        """Prompts queued for, or being computed by, the prefill process."""
        return len(self._offloaded) + len(self._wave or ()) + len(self._prefilled)

    @property
    def max_prompt_tokens(self) -> int:
        """Longer prompts than one prefill step holds run as consecutive chunks."""
        return self.context.max_sequence_length

    def _unsupported_request_error(self, request):
        """Prompt log-probs are not produced by the prefill process."""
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
        """Receive requests, collect prefill results and answer the prefill process."""
        result = super().schedule_requests()
        # Every new or evicted prompt goes to the prefill process, so the engine's own
        # admission path only ever sees prefilled requests.
        self._offloaded.extend(self.waiting_request_ids)
        self.waiting_request_ids.clear()
        if self._round_done:
            self._round_done = False
            # The model-parallel coordinator saw its prefill process answer; every peer's
            # prefill process finished the same joint forward, so its answer is there too.
            reply = self._conn.recv()
            if reply is not None:
                self._collect_wave(reply)
            # Each answer is one round of the prefill replica: every engine sends what
            # accumulated since the last round, possibly nothing, and the prefill ranks run
            # one joint forward if any of them has prompts.
            self._conn.send(self._start_wave())
        return result

    def _prefill_round_done(self) -> bool:
        return self._conn.poll()

    def _on_prefill_round_done(self) -> None:
        # Model-parallel peers must admit the same prompts and plan the same waves at the
        # same step, so they act on the coordinator's broadcast decision.
        self._round_done = True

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
                context._initialize_mha_value_pages(continuation)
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
                self._release_chunked(request.request_id)
                self._complete_without_forward(request)
                continue
            # Prompts longer than the prefill budget run as consecutive chunks, one per wave.
            chunk = self._chunk_length(request, self._wave_tokens - tokens, first=not wave)
            if chunk is None:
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
            # Plain lists only: tensors would be pickled through shared memory.
            blocks = plan.new_block_ids.tolist() if plan.new_block_ids is not None else None
            messages.append(
                (
                    request.request_id,
                    request.prompt_tokens.tolist(),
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
        if wave:
            # The prefill process waits for this engine's page initialization and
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
            # The prefill process has written these blocks; let later prompts reuse them.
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
