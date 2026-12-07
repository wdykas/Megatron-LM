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
"""

import torch
import torch.distributed as dist

from megatron.core.inference.contexts.attention_context.mamba_metadata import (
    PrefixCachedMambaMetadata,
)
from megatron.core.inference.engines.dynamic.engine import DynamicInferenceEngine
from megatron.core.inference.inference_request import DynamicInferenceRequest
from megatron.core.inference.mps.ipc import ipc, rebuild_ipc


class PrefillExecutorEngine(DynamicInferenceEngine):
    """Holds the executor's controller and context; its request loop is never run.

    Reserves the same dummy recurrent-state slot as `PrefillOffloadEngine`, so both
    contexts lay out the shared recurrent-state buffers identically.
    """

    requires_recurrent_state_dummy_slot = True


def receive_engine_memory(channel) -> tuple[dict, object]:
    """Receive the paired engine's memory: its KV and recurrent-state buffers mapped
    for `shared_cache`, and the IPC handle of the event that orders its writes."""
    info = channel.recv()
    return {name: rebuild_ipc(desc) for name, desc in info["arenas"].items()}, info["ready"]


class PrefillExecutor:
    """Serve prefill waves for the engine rank on this GPU.

    Args:
        engine: An engine built over the paired engine's memory (see
            `receive_engine_memory`); only its controller and context are used.
        channel: `PairChannel` to the engine rank on this GPU.
        ready_handle: IPC handle of the engine's ready event.
        lockstep_group: Gloo group of the prefill ranks whose forwards run collectives with
            this executor's (expert- and tensor-parallel peers), or None when it runs alone.
    """

    def __init__(self, engine, channel, ready_handle, lockstep_group=None):
        self.controller = engine.controller
        self.context = engine.context
        self.lockstep_group = lockstep_group
        self._channel = channel
        self._ready = torch.cuda.Event.from_ipc_handle(torch.cuda.current_device(), ready_handle)
        metadata = self.context.mamba_metadata
        scratch = {}
        if isinstance(metadata, PrefixCachedMambaMetadata):
            scratch = dict(
                intermediate_ssm=ipc(metadata.intermediate_ssm_out),
                intermediate_conv=ipc(metadata.intermediate_conv_out),
            )
        channel.send(
            dict(
                scratch=scratch,
                max_tokens=self.context.max_tokens,
                max_requests=self.context.max_requests,
            )
        )

    def run(self) -> None:
        """Serve prefill rounds until the engine and every lockstep peer's engine stop.

        Each round, this process asks its engine for work and receives every prompt that
        accumulated since the previous round, possibly none. The ranks sharing experts run
        one joint forward if any of them has prompts; ranks without prompts join with a
        dummy forward. Prompts arriving during a forward wait for the next round, so
        rounds batch whatever load arrives while the previous one computes. A stopped
        engine sends None; its prefill rank keeps joining rounds without prompts until
        every peer's engine has stopped too.
        """
        flags = torch.zeros(2, dtype=torch.int32)
        stopped = False
        self._channel.send(None)
        while True:
            wave = [] if stopped else self._channel.recv()
            if wave is None:
                stopped, wave = True, []
            if self.lockstep_group is not None:
                flags[0], flags[1] = bool(wave), not stopped
                dist.all_reduce(flags, op=dist.ReduceOp.MAX, group=self.lockstep_group)
                any_wave, any_running = bool(flags[0]), bool(flags[1])
            else:
                any_wave, any_running = bool(wave), not stopped
            if not any_running:
                return
            reply = None
            if wave:
                reply = self._prefill(wave)
            elif any_wave:
                self._reset_rows(self.controller.dummy_forward)
            if not stopped:
                self._channel.send(reply)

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
        context = self.context
        controller = self.controller
        self._reset_rows()
        # The engine initialized new pages and committed earlier prefix-cache states.
        self._ready.wait()
        for request_id, tokens, sampling_params, hashes, start, matched, plan in wave:
            if plan.new_block_ids is not None:
                plan.new_block_ids = torch.tensor(plan.new_block_ids, dtype=torch.int32)
            request = DynamicInferenceRequest(
                request_id=request_id,
                prompt_tokens=torch.tensor(tokens, device="cuda"),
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
        controller._dynamic_step_forward_logits(inputs, positions)
        commit = self._collect_cache_states()
        controller._dynamic_step_sample_logits()
        first_tokens = controller._sampled_tokens_cuda[: len(wave)].tolist()
        return first_tokens, commit, self._first_token_scores(len(wave))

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
