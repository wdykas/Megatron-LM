# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Serve live HTTP traffic with two co-resident Megatron inference workers."""

import asyncio
import fcntl
import itertools
import math
import pickle
import subprocess
import time
from collections import deque

import numpy as np
from dataclasses import dataclass, field
from datetime import timedelta
from functools import partial
from multiprocessing.connection import Client, Listener
from pathlib import Path

import torch
import torch.distributed as dist
from hypercorn.asyncio import serve
from hypercorn.config import Config
from quart import Quart
from torch.multiprocessing import reductions
from torch.utils._python_dispatch import TorchDispatchMode

from examples.inference.shared_expert_weights import bind_decode_weights, export_decode_weights
from examples.inference.shared_prefill_decode import ipc, verify_mps_client
from megatron.core.inference.async_stream import AsyncStream
from megatron.core.inference.config import MultimodalPromptConfig
from megatron.core.inference.disaggregation.decode_admission import (
    additional_decode_blocks,
    admit_prefilled_decode,
)
from megatron.core.inference.engine_factory import build_dynamic_inference_engine
from megatron.core.inference.engines.dynamic.engine import DynamicInferenceEngine
from megatron.core.inference.inference_request import (
    DynamicInferenceRequest,
    compute_block_hashes_batched,
)
from megatron.core.inference.routing import select_engine
from megatron.core.inference.text_generation_server.dynamic_text_gen_server.endpoints import (
    ChatCompletions,
    Completions,
    Health,
)
from megatron.core.inference.utils import model_eos_token_ids
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.utils import unwrap_model
from megatron.inference.utils import (
    add_inference_args,
    get_dynamic_inference_engine,
    get_inference_config_from_model_and_args,
    get_model_builder,
    get_model_for_inference,
    inference_config_from_args,
)
from megatron.training import get_args, initialize_megatron
from megatron.training.arguments import parse_and_validate_args
from megatron.training.global_vars import get_run_config, get_tokenizer, set_run_config


def arguments(parser):
    add_inference_args(parser)
    parser.add_argument("--shared-role", choices=("prefill", "decode"), required=True)
    parser.add_argument("--pair-store", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5000)
    return parser


class MetaFactories(TorchDispatchMode):
    """Redirect explicit CUDA factory calls in the hybrid model constructor."""

    def __torch_dispatch__(self, op, types, args=(), kwargs=None):
        kwargs = dict(kwargs or {})
        if kwargs.get("device") is not None and torch.device(kwargs["device"]).type == "cuda":
            kwargs["device"] = torch.device("meta")
        return op(*args, **kwargs)


def make_request(ctx, key, tokens, sampling):
    return DynamicInferenceRequest(
        request_id=key,
        prompt_tokens=torch.tensor(tokens, device="cuda"),
        sampling_params=sampling,
        block_size_tokens=ctx.block_size_tokens,
        enable_prefix_caching=ctx.enable_prefix_caching,
    )


def sample(engine, count):
    ctl = engine.controller
    inputs, positions, _ = ctl._dynamic_step_context_init()
    ctl._dynamic_step_forward_logits(inputs, positions)
    # Store prefix-cacheable recurrent states before the next wave reuses the rows.
    ctl._commit_mamba_intermediate_states()
    ctl._dynamic_step_sample_logits()
    return ctl._sampled_tokens_cuda[:count]


def reset_rows(ctx, step=None):
    """Clear request rows (optionally around a step) without returning any page to the pool.

    Pages and recurrent slots of handed-off requests stay live in the peer process, so
    neither a reset nor an expert-parallel dummy step may reclaim them.
    """
    kv = ctx.kv_block_allocator
    bag, avail = kv.block_bag.clone(), kv.pool_avail
    if ctx.is_hybrid_model:
        ctx.mamba_metadata.request_to_mamba_state_idx.fill_(-1)
    if step is None:
        ctx.reset(preserve_prefix_cache=True)
    else:
        step()
    if not ctx.enable_prefix_caching:
        kv.block_bag.copy_(bag)
        kv.pool_avail = avail


def allocatable(kv):
    return int(kv.get_allocatable_count())


def prefill_worker(engine, conn, first):
    """Prefill waves. This process owns the page pool and its prefix cache.

    For each request it pins matched prefix pages, allocates the rest of the prompt and
    the request's decode reservation, restores the cached recurrent state and computes
    only the unmatched suffix. Pages return here when the decoder finishes a request;
    registered prompt pages stay cached until LRU eviction.
    """
    ctx = engine.context
    kv = ctx.kv_block_allocator
    ready = torch.cuda.Event(interprocess=True)
    while True:
        try:
            message = conn.recv()
        except EOFError:
            return
        if message is None:
            return
        batch, released = message
        if released:
            kv.release_memory_blocks(torch.tensor(released, dtype=kv.block_bag.dtype))
        reset_rows(ctx)
        ctx.prefix_cache_lru_clock += 1
        admitted, deferred = [], []
        for key, tokens, sampling, slot, total_blocks in batch:
            req = make_request(ctx, key, tokens, sampling)
            prompt_blocks = math.ceil(len(tokens) / ctx.block_size_tokens)
            reserve = total_blocks - prompt_blocks
            match = ctx._compute_prefix_match(req, len(tokens))
            pinned = 0
            if match.matched_block_ids:
                ids = torch.tensor(match.matched_block_ids, dtype=torch.int32)
                pinned = int((kv.pc_state.block_ref_counts[ids] == 0).sum())
            if (
                deferred
                or ctx.active_token_count + match.effective_prefill_chunk_length > ctx.max_tokens
                or not kv.is_memory_available(
                    match.num_blocks_from_pool + reserve, potential_matched_count=pinned
                )
            ):
                deferred.append(key)
                continue
            ctx.add_request(req, reserved_ssm_slot=slot)
            row = ctx.total_request_count - 1
            pages = ctx.request_to_kv_block_ids[row, :prompt_blocks].tolist()
            continuation = kv.allocate_memory_blocks(reserve).tolist() if reserve else []
            admitted.append((key, pages, continuation, req.num_cached_tokens))
        if admitted:
            first[: len(admitted)].copy_(sample(engine, len(admitted)))
        else:
            # Another expert-parallel rank is prefilling. Join its collectives.
            reset_rows(ctx, engine.controller.dummy_forward)
        ready.record()
        conn.send((ready.ipc_handle(), admitted, deferred, allocatable(kv)))


@dataclass
class Request:
    key: int
    tokens: list
    sampling: object
    result: object
    stream: bool
    blocks: int
    generated: list = field(default_factory=list)
    cancelled: bool = False
    cached_tokens: int = 0

    def advance(self, token, stop_ids):
        """Append one token. Return (keep decoding, finished by EOS or stop token)."""
        self.generated.append(token)
        eos = (self.sampling.termination_id != -1 and token in stop_ids) or token in (
            self.sampling.stop_token_ids or ()
        )
        return len(self.generated) < self.sampling.num_tokens_to_generate and not eos, eos


class LiveRequests:
    """Bridge Megatron's HTTP endpoints to the shared decode engine."""

    def __init__(self, ctx, tokenizer, limit):
        self.ctx = ctx
        self.tokenizer = tokenizer
        self.limit = limit
        # Snapshot the empty pool after both roles have reserved their graph padding pages.
        self.block_capacity = ctx.kv_block_allocator.pool_avail
        self.stop_ids = model_eos_token_ids(tokenizer)
        self.waiting = deque()
        self.requests = {}
        self.ids = itertools.count()
        self.wakeup = asyncio.Event()
        # Keys aborted over HTTP whose owner may be another expert-parallel rank.
        self.aborted = []

    def submit(self, tokens, params, stream, multi_modal_data=None, offload_params=None):
        key = next(self.ids)
        result = (
            AsyncStream(key, partial(self.abort_request, key))
            if stream
            else asyncio.get_running_loop().create_future()
        )
        budget = (
            self.limit - len(tokens)
            if params.num_tokens_to_generate is None
            else params.num_tokens_to_generate
        )
        params.num_tokens_to_generate = budget
        if params.termination_id is None:
            params.termination_id = getattr(self.tokenizer, "eod", -1)
        error = None
        vocab_size = self.tokenizer.vocab_size
        if not tokens or any(type(i) is not int or not 0 <= i < vocab_size for i in tokens):
            error = "Invalid prompt token IDs"
        elif len(tokens) > self.ctx.max_tokens or budget < 1 or len(tokens) + budget > self.limit:
            error = "MaxSequenceLengthOverflowError: prompt or output exceeds the configured limit"
        elif not (
            math.isfinite(params.temperature)
            and params.temperature >= 0
            and 0 <= params.top_p <= 1
            and 0 <= params.top_k <= vocab_size
        ):
            error = "Invalid temperature, top_p or top_k"
        elif (
            multi_modal_data
            or offload_params
            or params.return_log_probs
            or params.stop_words
            or params.seed is not None
            or params.add_BOS
        ):
            error = "This shared server supports text sampling, EOS and stop token IDs"
        blocks = math.ceil((len(tokens) + budget) / self.ctx.block_size_tokens)
        if blocks > self.block_capacity:
            error = "Request exceeds the available KV cache"
        if error:
            message = dict(status="FAILED", events=[dict(type="ERROR_NONTRANSIENT", payload=error)])
            if stream:
                result.put({"final": message})
                result.finish()
            else:
                result.set_result(message)
        else:
            req = Request(key, tokens, params, result, stream, blocks)
            self.waiting.append(req)
            self.requests[key] = req
            self.wakeup.set()
        return key, result

    def add_request_with_id(self, tokens, params, **kwargs):
        return self.submit(tokens, params, False, **kwargs)

    def add_request_streaming(self, tokens, params, **kwargs):
        return self.submit(tokens, params, True, **kwargs)[1]

    def abort_request(self, key):
        if req := self.requests.get(key):
            req.cancelled = True
            self.aborted.append(key)
            if req.stream:
                req.result.finish()
            else:
                req.result.cancel()
            self.wakeup.set()

    def record(self, req, token):
        if req.cancelled:
            self.requests.pop(req.key, None)
            return False
        keep, eos = req.advance(token, self.stop_ids)
        if req.result is None:
            if not keep:
                del self.requests[req.key]
            return keep
        if req.stream and len(req.generated) % req.sampling.streaming_interval == 0:
            req.result.put(
                {"partial": {"new_tokens": req.generated[-req.sampling.streaming_interval :]}}
            )
        if keep:
            return True
        output = dict(
            uid=str(req.key),
            routing_indices=None,
            status="COMPLETED",
            prompt_tokens=req.tokens,
            prompt_length=len(req.tokens),
            generated_tokens=req.generated,
            finish_reason="stop" if eos else "length",
            num_cached_tokens=req.cached_tokens,
        )
        if req.stream:
            req.result.put({"final": output})
            req.result.finish()
        elif not req.result.done():
            req.result.set_result(output)
        del self.requests[req.key]
        return False


class Lockstep:
    """Keep every decode and prefill expert-parallel rank in matching forward passes.

    Decode rank 0 owns HTTP admission and routes each request like Megatron's
    data-parallel coordinator: prefix affinity (the rank holding the longest cached
    prefix) traded against relative load. Once per decode iteration, one CPU
    all-gather exchanges new assignments, aborts, generated tokens and each rank's
    readiness. Every rank derives the same decisions from it: a prefill wave starts
    on all ranks or none, and all ranks run a decode forward whenever any of them
    has live requests. Idle ranks run Megatron's expert-parallel dummy forward.
    """

    def __init__(self, ctx, client, routing_alpha):
        self.ctx = ctx
        self.client = client
        self.rank = dist.get_rank()
        self.world = dist.get_world_size()
        self.group = (
            dist.new_group(backend="gloo", timeout=timedelta(days=1)) if self.world > 1 else None
        )
        self.routing_alpha = routing_alpha
        self.owner = {}
        self.load = np.zeros(self.world, dtype=np.int64)
        # Prompt block hashes each rank has prefilled; the prefix-affinity routing table.
        self.cached = [set() for _ in range(self.world)]
        self.outbox = []

    def route(self, req):
        ranks = list(range(self.world))
        hashes = compute_block_hashes_batched(
            torch.tensor(req.tokens, dtype=torch.int64), self.ctx.block_size_tokens
        )
        depth = np.zeros(self.world)
        alive = np.ones(self.world, dtype=bool)
        for h in hashes:
            alive &= np.array([h in self.cached[r] for r in ranks])
            if not alive.any():
                break
            depth += alive
        affinity = depth / len(hashes) if depth.any() else None
        rank = select_engine(
            ranks, self.load, affinity_scores=affinity, routing_alpha=self.routing_alpha
        )
        self.cached[rank].update(hashes)
        return rank

    def assign(self):
        """Rank 0: route queued HTTP requests to expert ranks."""
        moves = []
        while self.client.waiting:
            req = self.client.waiting.popleft()
            if req.cancelled:
                self.client.requests.pop(req.key, None)
                continue
            rank = self.route(req) if self.world > 1 else 0
            self.load[rank] += 1
            self.owner[req.key] = rank
            moves.append((rank, req))
        return moves

    def exchange(self, status):
        """All-gather one message per rank. Rank 0 also publishes assignments and aborts."""
        local = []
        message = dict(status=status, tokens=self.outbox)
        if self.rank == 0:
            moves = self.assign()
            local = [req for rank, req in moves if rank == 0]
            message["moves"] = [
                (rank, (req.key, req.tokens, req.sampling, req.blocks))
                for rank, req in moves
                if rank != 0
            ]
            message["aborted"] = [k for k in self.client.aborted if self.owner.get(k, 0) != 0]
            for key in message["aborted"]:
                self.client.requests.pop(key, None)
                self.finish(key)
            self.client.aborted.clear()
        self.outbox = []
        if self.group is None:
            return [message], local
        messages = [None] * self.world
        dist.all_gather_object(messages, message, group=self.group)
        if self.rank == 0:
            for peer in messages[1:]:
                for key, token, cached in peer["tokens"]:
                    if req := self.client.requests.get(key):
                        if cached is not None:
                            req.cached_tokens = cached
                        if not self.client.record(req, token):
                            self.finish(key)
                    else:
                        self.finish(key)
        else:
            for rank, (key, tokens, sampling, blocks) in messages[0]["moves"]:
                if rank == self.rank:
                    req = Request(key, tokens, sampling, None, False, blocks)
                    self.client.requests[key] = req
                    local.append(req)
            for key in messages[0]["aborted"]:
                if req := self.client.requests.get(key):
                    req.cancelled = True
        return messages, local

    def finish(self, key):
        rank = self.owner.pop(key, None)
        if rank is not None:
            self.load[rank] -= 1

    def drop(self, req):
        """Forget a request cancelled before this rank prefilled it."""
        self.client.requests.pop(req.key, None)
        if self.rank == 0:
            self.finish(req.key)

    def record(self, req, token, cached=None):
        """Advance a request owned by this rank and queue the token for rank 0."""
        if self.rank != 0:
            self.outbox.append((req.key, token, cached))
        elif cached is not None:
            req.cached_tokens = cached
        keep = self.client.record(req, token)
        if self.rank == 0 and not keep:
            self.finish(req.key)
        return keep


class Pages:
    """Decode's view of the prefill-owned page pool.

    Each admitted request brings its decode reservation; those pages wait in this
    process's allocator until the context draws them for new tokens. Every page the
    context releases, plus reservation a finished request never used, returns to
    prefill with the next wave.
    """

    def __init__(self, ctx, available):
        self.ctx = ctx
        self.kv = ctx.kv_block_allocator
        # Prefill allocates every page; start with an empty local pool.
        self.kv.pool_avail = 0
        self.kv.release_memory_blocks = self.give_back
        self.released = []
        self.reserved = {}
        self.available = available

    def give_back(self, blocks):
        self.released.extend(blocks.tolist())

    def admit(self, key, continuation, total):
        if continuation:
            self.kv._push_to_pool(torch.tensor(continuation, dtype=self.kv.block_bag.dtype))
        self.reserved[key] = total

    def trim(self):
        """Return reservation no live request can still draw."""
        ctx = self.ctx
        rows = ctx.total_request_count
        keys = ctx.request_ids[:rows].tolist()
        live = set(keys)
        for key in [k for k in self.reserved if k not in live]:
            del self.reserved[key]
        need = sum(self.reserved[k] for k in keys) - int(ctx.request_kv_block_counts[:rows].sum())
        excess = self.kv.pool_avail - need
        if excess > 0:
            self.released.extend(self.kv.allocate_memory_blocks(excess).tolist())

    def take_released(self):
        released, self.released = self.released, []
        return released


async def decode_loop(engine, conn, first, client, pages, routing_alpha):
    ctx = engine.context
    kv = ctx.kv_block_allocator
    sync = Lockstep(ctx, client, routing_alpha)
    queue = deque()
    pending = {}
    in_flight = False
    active = {}
    while True:
        if in_flight and conn.poll():
            handle, admitted, deferred, pages.available = conn.recv()
            torch.cuda.Event.from_ipc_handle(torch.cuda.current_device(), handle).wait()
            in_flight = False
            for (key, prompt_pages, continuation, cached), token in zip(
                admitted, first[: len(admitted)].tolist(), strict=True
            ):
                req, slot = pending.pop(key)
                if sync.record(req, token, cached):
                    pages.admit(key, continuation, len(prompt_pages) + len(continuation))
                    extra = additional_decode_blocks(len(req.tokens), 1, ctx.block_size_tokens)
                    more = kv.allocate_memory_blocks(extra).tolist() if extra else []
                    ctx._initialize_mha_value_pages(more)
                    admit_prefilled_decode(
                        ctx,
                        make_request(ctx, req.key, req.tokens, req.sampling),
                        prompt_pages,
                        more,
                        [token],
                        slot,
                    )
                    active[req.key] = req
                else:
                    pages.released.extend(prompt_pages + continuation)
                    if slot is not None:
                        ctx.mamba_metadata.free_slot(slot)
            # Requests that did not fit keep their place at the head of the queue.
            for key in reversed(deferred):
                req, slot = pending.pop(key)
                if slot is not None:
                    ctx.mamba_metadata.free_slot(slot)
                queue.appendleft(req)
            assert not pending
        while queue and queue[0].cancelled:
            sync.drop(queue.popleft())
        headroom = pages.available + len(pages.released)
        ready = bool(
            queue
            and len(active) < ctx.max_requests
            and ctx.mamba_metadata.mamba_state_free_slot_count > 0
            and queue[0].blocks <= headroom
        )
        statuses, arrived = sync.exchange((len(active), ready, in_flight))
        queue.extend(arrived)
        statuses = [m["status"] for m in statuses]
        any_active = any(a for a, _, _ in statuses)
        if not any(f for _, _, f in statuses) and any(r for _, r, _ in statuses):
            # Every rank sends one batch per wave. An empty batch is a dummy prefill.
            batch = []
            tokens = 0
            while queue and len(batch) + len(active) < ctx.max_requests:
                req = queue[0]
                if req.cancelled:
                    sync.drop(queue.popleft())
                    continue
                if tokens + len(req.tokens) > ctx.max_tokens or req.blocks > headroom:
                    break
                slot = ctx.mamba_metadata.allocate_slot() if ctx.is_hybrid_model else None
                if ctx.is_hybrid_model and slot is None:
                    break
                queue.popleft()
                pending[req.key] = (req, slot)
                batch.append((req.key, req.tokens, req.sampling, slot, req.blocks))
                headroom -= req.blocks
                tokens += len(req.tokens)
            conn.send((batch, pages.take_released()))
            in_flight = True
        if active:
            keys = ctx.request_ids[: ctx.total_request_count].tolist()
            sampled = sample(engine, len(keys)).cpu()
            keep = [
                sync.record(active[key], token)
                for key, token in zip(keys, sampled.tolist(), strict=True)
            ]
            ctx.update_requests(torch.tensor(keep, dtype=torch.bool), sampled)
            assert ctx.paused_request_count == 0, "Decode reservations must cover every request"
            for key, live in zip(keys, keep, strict=True):
                if not live:
                    del active[key]
            pages.trim()
        elif any_active:
            reset_rows(ctx, engine.controller.dummy_forward)
        if sync.rank == 0 and not sync.owner and not client.waiting:
            # No request is queued, prefilling or decoding on any rank.
            client.wakeup.clear()
            await client.wakeup.wait()
        else:
            await asyncio.sleep(0.0005 if sync.world == 1 and not active else 0)


async def http_server(engine, conn, first, args):
    # Prefill owns the page pool and reports how many pages it can supply.
    pages = Pages(engine.context, conn.recv())
    client = LiveRequests(engine.context, get_tokenizer(), args.inference_max_seq_length)
    client.block_capacity = pages.available
    alpha = getattr(args, "inference_dynamic_batching_prefix_caching_routing_alpha", 1.0)
    loop = decode_loop(engine, conn, first, client, pages, alpha)
    if dist.get_rank() != 0:
        # Decode rank 0 serves HTTP and assigns requests to the other expert ranks.
        await loop
        return
    app = Quart(__name__)
    app.config.update(
        client=client,
        tokenizer=client.tokenizer,
        verbose=False,
        parsers=[],
        eval_mode=True,
        multimodal_prompt_config=MultimodalPromptConfig(),
    )
    for blueprint in (Completions, ChatCompletions, Health):
        app.register_blueprint(blueprint)
    config = Config()
    config.bind = [f"{args.host}:{args.port}"]
    loop = asyncio.create_task(loop)
    http = asyncio.create_task(serve(app, config))
    try:
        done, _ = await asyncio.wait((loop, http), return_when=asyncio.FIRST_COMPLETED)
        for task in done:
            task.result()
    finally:
        for task in (loop, http):
            task.cancel()
        await asyncio.gather(loop, http, return_exceptions=True)


class SharedEngine(DynamicInferenceEngine):
    """Reserve the recurrent-state slot that idle expert ranks use for dummy forwards.

    Both workers on a GPU address one recurrent-state arena, so a dummy forward must
    never borrow a live request slot from either worker's free list.
    """

    requires_recurrent_state_dummy_slot = True


def verify_mps_client_locked(role, pair_store):
    # Concurrent mps-control queries from several workers can miss a fresh client.
    with open(f"{pair_store}.mps.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for attempt in range(10):
            try:
                return verify_mps_client(role)
            except (RuntimeError, subprocess.CalledProcessError):
                if attempt == 9:
                    raise
                time.sleep(0.2)


@torch.no_grad()
def main():
    args = parse_and_validate_args(
        extra_args_provider=arguments, args_defaults={"no_load_optim": True, "no_load_rng": True}
    )
    if args.tensor_model_parallel_size != 1 or args.pipeline_model_parallel_size != 1:
        raise ValueError("Shared serving runs TP1 attention with one expert rank per GPU")
    set_run_config(inference_config_from_args(args))
    initialize_megatron()
    args = get_args()
    if args.expert_model_parallel_size != dist.get_world_size():
        raise ValueError("Shared serving needs one expert-parallel rank per GPU")
    # Prefill and decode rank r share GPU r, and therefore the same expert rows.
    rank = dist.get_rank()
    store = dist.PrefixStore(f"gpu{rank}", dist.FileStore(args.pair_store, -1))
    store.set_timeout(timedelta(minutes=30))
    sock = str(Path(args.pair_store).with_name(f"control-{rank}.sock"))
    try:
        if args.shared_role == "prefill":
            verify_mps_client_locked("prefill", args.pair_store)
            with Listener(sock, family="AF_UNIX") as listener:
                model = unwrap_model(get_model_for_inference()).eval()
                engine = get_dynamic_inference_engine(model, engine_class=SharedEngine)
                ctx = engine.context
                if ctx.num_speculative_tokens:
                    raise ValueError("Shared serving currently requires MTP disabled")
                names = ["memory_buffer"]
                if ctx.is_hybrid_model:
                    names.extend(("mamba_conv_states", "mamba_ssm_states"))
                first = torch.empty(ctx.max_requests, dtype=torch.long, device="cuda")
                weights, _, _ = export_decode_weights(model, rank, dist.get_world_size())
                torch.cuda.synchronize()
                store.set(
                    "replica",
                    pickle.dumps((weights, {n: ipc(getattr(ctx, n)) for n in names}, ipc(first))),
                )
                with listener.accept() as conn:
                    kv = ctx.kv_block_allocator
                    conn.send(allocatable(kv))
                    prefill_worker(engine, conn, first)
        else:
            weights, arenas, first = pickle.loads(store.get("replica"))
            verify_mps_client_locked("decode", args.pair_store)
            groups = ProcessGroupCollection.use_mpu_process_groups()
            args.perform_initialization = False
            args.init_model_with_meta_device = True
            builder = get_model_builder(args, get_run_config().tokenizer, pg_collection=groups)
            with MetaFactories(), torch.device("meta"):
                model = builder.build_model(pg_collection=groups)
            model = bind_decode_weights(model, weights)
            shared = {name: reductions.rebuild_cuda_tensor(*desc) for name, desc in arenas.items()}
            first = reductions.rebuild_cuda_tensor(*first)
            config = get_inference_config_from_model_and_args(model, args)
            # Prefix matching, page allocation and the recurrent-state cache live in prefill.
            config.enable_prefix_caching = False
            config.prefix_caching_mamba_gb = None
            engine = build_dynamic_inference_engine(
                model=model,
                tokenizer=get_tokenizer(),
                inference_config=config,
                engine_cls=SharedEngine,
                shared_cache=shared,
            )
            torch.cuda.synchronize()
            with Client(sock, family="AF_UNIX") as conn:
                asyncio.run(http_server(engine, conn, first, args))
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
