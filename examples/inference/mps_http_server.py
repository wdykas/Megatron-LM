# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Serve live HTTP traffic with two co-resident Megatron inference workers."""

import asyncio
import itertools
import math
import pickle
from collections import deque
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
from megatron.core.inference.inference_request import DynamicInferenceRequest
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
    )


def sample(engine, count):
    ctl = engine.controller
    inputs, positions, _ = ctl._dynamic_step_context_init()
    ctl._dynamic_step_forward_logits(inputs, positions)
    ctl._dynamic_step_sample_logits()
    return ctl._sampled_tokens_cuda[:count]


def prefill_worker(engine, conn, first):
    ctx = engine.context
    ready = torch.cuda.Event(interprocess=True)
    while True:
        try:
            batch = conn.recv()
        except EOFError:
            return
        if batch is None:
            return
        # The decoder owns all live slots. Reset only the prefill scheduler's
        # metadata; its previous request rows may already be decoding.
        if ctx.is_hybrid_model:
            ctx.mamba_metadata.request_to_mamba_state_idx.fill_(-1)
        ctx.reset()
        for key, tokens, sampling, pages, slot in batch:
            ctx.add_request(
                make_request(ctx, key, tokens, sampling),
                reserved_blocks=torch.tensor(pages, dtype=ctx.kv_block_allocator.block_bag.dtype),
                reserved_ssm_slot=slot,
            )
        first[: len(batch)].copy_(sample(engine, len(batch)))
        ready.record()
        conn.send(ready.ipc_handle())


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
        if not tokens or any(
            type(i) is not int or not 0 <= i < self.tokenizer.vocab_size for i in tokens
        ):
            error = "Invalid prompt token IDs"
        elif len(tokens) > self.ctx.max_tokens or budget < 1 or len(tokens) + budget > self.limit:
            error = "MaxSequenceLengthOverflowError: prompt or output exceeds the configured limit"
        elif not (
            math.isfinite(params.temperature)
            and params.temperature >= 0
            and 0 <= params.top_p <= 1
            and 0 <= params.top_k <= self.tokenizer.vocab_size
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
            if req.stream:
                req.result.finish()
            else:
                req.result.cancel()
            self.wakeup.set()

    def record(self, req, token):
        if req.cancelled:
            self.requests.pop(req.key, None)
            return False
        req.generated.append(token)
        eos = (req.sampling.termination_id != -1 and token in self.stop_ids) or token in (
            req.sampling.stop_token_ids or ()
        )
        if req.stream and len(req.generated) % req.sampling.streaming_interval == 0:
            req.result.put(
                {"partial": {"new_tokens": req.generated[-req.sampling.streaming_interval :]}}
            )
        if len(req.generated) < req.sampling.num_tokens_to_generate and not eos:
            return True
        output = dict(
            uid=str(req.key),
            routing_indices=None,
            status="COMPLETED",
            prompt_tokens=req.tokens,
            prompt_length=len(req.tokens),
            generated_tokens=req.generated,
            finish_reason="stop" if eos else "length",
        )
        if req.stream:
            req.result.put({"final": output})
            req.result.finish()
        elif not req.result.done():
            req.result.set_result(output)
        del self.requests[req.key]
        return False


async def decode_loop(engine, conn, first, client):
    ctx = engine.context
    kv = ctx.kv_block_allocator
    pending = []
    active = {}
    while True:
        if pending and conn.poll():
            event = torch.cuda.Event.from_ipc_handle(torch.cuda.current_device(), conn.recv())
            event.wait()
            for (req, pages, slot), token in zip(
                pending, first[: len(pending)].tolist(), strict=True
            ):
                if client.record(req, token):
                    extra = additional_decode_blocks(len(req.tokens), 1, ctx.block_size_tokens)
                    continuation = kv.allocate_memory_blocks(extra).tolist() if extra else []
                    ctx._initialize_mha_value_pages(continuation)
                    admit_prefilled_decode(
                        ctx,
                        make_request(ctx, req.key, req.tokens, req.sampling),
                        pages,
                        continuation,
                        [token],
                        slot,
                    )
                    active[req.key] = req
                else:
                    kv.release_memory_blocks(torch.tensor(pages, dtype=kv.block_bag.dtype))
                    if slot is not None:
                        ctx.mamba_metadata.free_slot(slot)
            pending.clear()
        if not pending and client.waiting:
            batch = []
            budget = sum(r.blocks for r in active.values())
            tokens = 0
            while client.waiting and len(batch) + len(active) < ctx.max_requests:
                req = client.waiting[0]
                if req.cancelled:
                    client.waiting.popleft()
                    client.requests.pop(req.key, None)
                    continue
                if (
                    tokens + len(req.tokens) > ctx.max_tokens
                    or budget + req.blocks > client.block_capacity
                ):
                    break
                client.waiting.popleft()
                pages = kv.allocate_memory_blocks(
                    math.ceil(len(req.tokens) / ctx.block_size_tokens)
                ).tolist()
                slot = ctx.mamba_metadata.allocate_slot() if ctx.is_hybrid_model else None
                pending.append((req, pages, slot))
                batch.append((req.key, req.tokens, req.sampling, pages, slot))
                budget += req.blocks
                tokens += len(req.tokens)
            if batch:
                conn.send(batch)
        if active:
            keys = ctx.request_ids[: ctx.total_request_count].tolist()
            sampled = sample(engine, len(keys)).cpu()
            keep = [
                client.record(active[key], token)
                for key, token in zip(keys, sampled.tolist(), strict=True)
            ]
            ctx.update_requests(torch.tensor(keep, dtype=torch.bool), sampled)
            for key, live in zip(keys, keep, strict=True):
                if not live:
                    del active[key]
        if not active and not pending and not client.waiting:
            client.wakeup.clear()
            await client.wakeup.wait()
        else:
            await asyncio.sleep(0.0005 if not active else 0)


async def http_server(engine, conn, first, args):
    client = LiveRequests(engine.context, get_tokenizer(), args.inference_max_seq_length)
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
    loop = asyncio.create_task(decode_loop(engine, conn, first, client))
    http = asyncio.create_task(serve(app, config))
    try:
        done, _ = await asyncio.wait((loop, http), return_when=asyncio.FIRST_COMPLETED)
        for task in done:
            task.result()
    finally:
        for task in (loop, http):
            task.cancel()
        await asyncio.gather(loop, http, return_exceptions=True)


@torch.no_grad()
def main():
    args = parse_and_validate_args(
        extra_args_provider=arguments, args_defaults={"no_load_optim": True, "no_load_rng": True}
    )
    if args.world_size != 1:
        raise ValueError("Launch one GPU per shared HTTP replica")
    set_run_config(inference_config_from_args(args))
    initialize_megatron()
    args = get_args()
    store = dist.FileStore(args.pair_store, -1)
    store.set_timeout(timedelta(minutes=30))
    sock = str(Path(args.pair_store).with_name("control.sock"))
    try:
        if args.shared_role == "prefill":
            verify_mps_client("prefill")
            with Listener(sock, family="AF_UNIX") as listener:
                model = unwrap_model(get_model_for_inference()).eval()
                engine = get_dynamic_inference_engine(model)
                ctx = engine.context
                if ctx.enable_prefix_caching or ctx.num_speculative_tokens:
                    raise ValueError(
                        "Shared serving currently requires prefix caching and MTP disabled"
                    )
                names = ["memory_buffer"]
                if ctx.is_hybrid_model:
                    names.extend(("mamba_conv_states", "mamba_ssm_states"))
                first = torch.empty(ctx.max_requests, dtype=torch.long, device="cuda")
                weights, _, _ = export_decode_weights(model, 0, 1)
                torch.cuda.synchronize()
                store.set(
                    "replica",
                    pickle.dumps((weights, {n: ipc(getattr(ctx, n)) for n in names}, ipc(first))),
                )
                with listener.accept() as conn:
                    kv = ctx.kv_block_allocator
                    kv.dummy_block_idx = conn.recv()
                    prefill_worker(engine, conn, first)
        else:
            weights, arenas, first = pickle.loads(store.get("replica"))
            verify_mps_client("decode")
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
            engine = build_dynamic_inference_engine(
                model=model, tokenizer=get_tokenizer(), inference_config=config, shared_cache=shared
            )
            torch.cuda.synchronize()
            with Client(sock, family="AF_UNIX") as conn:
                conn.send(int(engine.context.kv_block_allocator.allocate_memory_blocks(1).item()))
                asyncio.run(http_server(engine, conn, first, args))
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
