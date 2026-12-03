# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Offline Megatron prefill/decode experiment. Launch with run_mps_prefill_decode.sh."""

import fcntl
import gc
import os
import pickle
import subprocess

import torch
import torch.distributed as dist
from torch.multiprocessing import reductions

from megatron.core.inference.contexts.static_context import StaticInferenceContext
from megatron.core.inference.model_inference_wrappers.gpt.gpt_inference_wrapper import (
    GPTInferenceWrapper,
)
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.utils import unwrap_model
from megatron.inference.utils import (
    add_inference_args,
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
    parser.add_argument(
        "--verify-shared-decode",
        action="store_true",
        help="Replay greedy generation on one worker and compare token IDs.",
    )
    return parser


def ipc(tensor):
    # reduce_tensor returns shape, stride, storage offset and an IPC memory handle.
    # Serializing only this descriptor cannot serialize any tensor payload bytes.
    if not tensor.is_cuda:
        raise ValueError("Only CUDA storage can be exported to the peer")
    rebuild, descriptor = reductions.reduce_tensor(tensor.detach())
    assert rebuild is reductions.rebuild_cuda_tensor
    return descriptor


def model_tensors(model):
    return dict(model.named_parameters(remove_duplicate=False)) | dict(
        model.named_buffers(remove_duplicate=False)
    )


def verify_mps_client(role):
    """Check attachment after CUDA initialization. A reachable daemon alone is insufficient."""

    def control(command):
        output = subprocess.check_output(
            ["nvidia-cuda-mps-control"], input=command + "\n", text=True
        )
        return [int(line) for line in output.splitlines() if line.strip().isdigit()]

    for server in control("get_server_list"):
        if os.getpid() in control(f"get_client_list {server}"):
            gpu = torch.cuda.get_device_properties(torch.cuda.current_device()).uuid
            print(
                f"MPS {role} rank={dist.get_rank()} gpu={gpu} client={os.getpid()} server={server}",
                flush=True,
            )
            return
    raise RuntimeError(f"The {role} worker is not attached to the selected MPS daemon")


def export_replica(model, contexts, first_tokens):
    tensors = {name: ipc(t) for name, t in model_tensors(model).items() if t.is_cuda}
    assert all(p.is_cuda for p in model.parameters())
    cache = [
        {layer: tuple(ipc(t) for t in kv) for layer, kv in context.key_value_memory_dict.items()}
        for context in contexts
    ]
    if not all(cache):
        raise RuntimeError("The warmup did not allocate a native attention KV cache")
    return pickle.dumps(
        (
            str(torch.cuda.get_device_properties(torch.cuda.current_device()).uuid),
            tensors,
            cache,
            ipc(first_tokens),
        )
    )


def import_replica(descriptor, args, contexts):
    uuid, tensors, cache, tokens = pickle.loads(descriptor)
    if str(torch.cuda.get_device_properties(torch.cuda.current_device()).uuid) != uuid:
        raise ValueError("The pair must share the same physical GPU")
    groups = ProcessGroupCollection.use_mpu_process_groups()
    args.use_cpu_initialization = False
    args.init_model_with_meta_device = True
    args.perform_initialization = False
    builder = get_model_builder(args, get_run_config().tokenizer, pg_collection=groups)
    with torch.device("meta"):
        model = builder.build_model(pg_collection=groups)
    params = dict(model.named_parameters(remove_duplicate=False))
    if any(p.is_cuda for p in params.values()) or not params.keys() <= tensors.keys():
        raise RuntimeError(
            "The prefill model must bind every weight without allocating CUDA weights"
        )
    template = model_tensors(model)
    for name, handle in tensors.items():
        tensor = reductions.rebuild_cuda_tensor(*handle)
        module_name, _, field = name.rpartition(".")
        module = model.get_submodule(module_name)
        original = template[name]
        if original.shape != tensor.shape:
            raise ValueError(f"Shared tensor shape differs for {name}")
        if name in params:
            weight = torch.nn.Parameter(tensor, requires_grad=False)
            weight.__dict__.update(vars(original))
            setattr(module, field, weight)
        else:
            setattr(module, field, tensor)
    if any(t.is_meta for t in model.buffers()):
        raise RuntimeError("A model buffer was not initialized by the shared replica")
    for context, slot_cache in zip(contexts, cache, strict=True):
        context.key_value_memory_dict = {
            layer: tuple(reductions.rebuild_cuda_tensor(*h) for h in kv)
            for layer, kv in slot_cache.items()
        }
    return model.eval(), reductions.rebuild_cuda_tensor(*tokens)


def forward(wrapper, offset, tokens):
    ctx = wrapper.inference_context
    ctx.sequence_len_offset = offset
    if offset:
        ctx.enable_decode_mode()
    else:
        ctx.enable_prefill_mode()
    positions = torch.arange(offset, offset + tokens.numel(), device=tokens.device)[None, :]
    logits = wrapper.model(
        tokens.view(1, -1), positions, None, inference_context=ctx, runtime_gather_output=True
    )
    return logits[0, -1, : get_tokenizer().vocab_size].argmax()


def decode(wrapper, length, first, count):
    tokens = [first.clone()]
    for offset in range(length, length + count - 1):
        tokens.append(forward(wrapper, offset, tokens[-1]))
    return torch.stack(tokens).tolist()


def prefill(args, store, prompts, contexts):
    model, first_tokens = import_replica(store.get("replica"), args, contexts)
    wrappers = [GPTInferenceWrapper(model, ctx) for ctx in contexts]
    ready = [torch.cuda.Event(interprocess=True) for _ in contexts]
    for request, tokens in enumerate(prompts):
        slot = request % len(contexts)
        if request >= len(contexts):
            store.get(f"finished/{request - len(contexts)}")
        first_tokens[slot] = forward(wrappers[slot], 0, tokens)
        ready[slot].record()
        if request < len(contexts):
            store.set(f"event/{slot}", ready[slot].ipc_handle())
        store.set(f"ready/{request}", "1")
    store.get(f"finished/{len(prompts)-1}")


def serve(args, store, prompts, contexts):
    model = unwrap_model(get_model_for_inference()).eval()
    wrappers = [GPTInferenceWrapper(model, ctx) for ctx in contexts]
    first_tokens = torch.empty(len(contexts), dtype=torch.long, device="cuda")
    for wrapper in wrappers:
        forward(wrapper, 0, prompts[0])  # Materialize native per-layer KV storage once.
    torch.cuda.synchronize()
    store.set("replica", export_replica(model, contexts, first_tokens))
    output = []
    ready = []
    for request, tokens in enumerate(prompts):
        slot = request % len(contexts)
        store.get(f"ready/{request}")
        if request < len(contexts):
            ready.append(
                torch.cuda.Event.from_ipc_handle(
                    torch.cuda.current_device(), store.get(f"event/{slot}")
                )
            )
        ready[slot].wait()
        generated = decode(
            wrappers[slot], tokens.numel(), first_tokens[slot], args.num_tokens_to_generate
        )
        output.append(generated)
        store.set(f"finished/{request}", "1")
    store.get("peer_released")
    if args.verify_shared_decode:
        for request, tokens in enumerate(prompts):
            first = forward(wrappers[0], 0, tokens)
            reference = decode(wrappers[0], tokens.numel(), first, args.num_tokens_to_generate)
            if reference != output[request]:
                raise RuntimeError(
                    f"Greedy token mismatch on request {request}: {reference} vs {output[request]}"
                )
        print(
            f"Verified {len(prompts)} requests against ordinary Megatron, reusing the same KV allocation",
            flush=True,
        )
    if dist.get_rank() == 0:
        print(f"Generated tokens: {output}", flush=True)


def main():
    args = parse_and_validate_args(
        extra_args_provider=arguments, args_defaults={"no_load_optim": True, "no_load_rng": True}
    )
    if (
        args.world_size != args.tensor_model_parallel_size
        or args.model_provider != "gpt"
        or args.flash_decode
    ):
        raise ValueError(
            "The first shared-storage example requires one tensor-parallel GPT replica per role and standard attention"
        )
    set_run_config(inference_config_from_args(args))
    initialize_megatron()
    args = get_args()
    try:
        prompts = [
            torch.tensor(get_tokenizer().tokenize(prompt), device="cuda") for prompt in args.prompts
        ]
        if (
            not prompts
            or args.num_tokens_to_generate < 1
            or any(
                not p.numel()
                or p.numel() + args.num_tokens_to_generate - 1 > args.inference_max_seq_length
                for p in prompts
            )
        ):
            raise ValueError("Each prompt and continuation must fit the configured sequence length")
        contexts = [StaticInferenceContext(1, args.inference_max_seq_length) for _ in range(2)]
        store = dist.PrefixStore(str(dist.get_rank()), dist.FileStore(args.pair_store, -1))
        if args.verify_shared_decode:
            # The NVIDIA control utility accepts one management connection at a time.
            directory = os.open(os.path.dirname(args.pair_store), os.O_RDONLY)
            try:
                fcntl.flock(directory, fcntl.LOCK_EX)
                verify_mps_client(args.shared_role)
            finally:
                os.close(directory)
        with torch.inference_mode():
            if args.shared_role == "decode":
                serve(args, store, prompts, contexts)
            else:
                prefill(args, store, prompts, contexts)
                contexts.clear()
                gc.collect()
                store.set("peer_released", "1")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
