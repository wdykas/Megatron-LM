# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Sharing of weights and inference state between the co-resident prefill and decode roles."""

import torch

from megatron.core.inference.utils import InferenceMode
from megatron.core.transformer.moe.experts import InferenceGroupedMLP


def inference_state_arenas(context) -> dict:
    """The KV and recurrent-state buffers a co-resident process maps from `context`.

    Names match `DynamicInferenceContext._cache_tensor`, so a context built with
    `shared_cache=` this mapping binds the same memory before CUDA graph capture.
    """
    names = ("memory_buffer", "dsa_memory_buffer", "mamba_conv_states", "mamba_ssm_states")
    arenas = {n: getattr(context, n) for n in names if getattr(context, n, None) is not None}
    allocator = getattr(context, "mamba_slot_allocator", None)
    if allocator is not None:
        arenas["mamba_cache_conv_states"] = allocator.conv_states
        arenas["mamba_cache_ssm_states"] = allocator.ssm_states
    return arenas


def model_tensors(model):
    return dict(model.named_parameters(remove_duplicate=False)) | dict(
        model.named_buffers(remove_duplicate=False)
    )


def prefill_device_order(prefill_ep: int, decode_ep: int) -> list[int]:
    """Map logical prefill ranks to devices in one TP1 decode expert group.

    A decode rank needs a contiguous subset of its partner's global expert IDs.
    Put all prefill replicas of each expert range on the devices consuming that range.
    """
    if prefill_ep < 1 or decode_ep < 1 or decode_ep % prefill_ep:
        raise ValueError("Decode EP must be a positive multiple of prefill EP")
    replicas = decode_ep // prefill_ep
    return [
        expert * replicas + replica for replica in range(replicas) for expert in range(prefill_ep)
    ]


def local_decode_weights(
    model: torch.nn.Module, decode_rank: int, decode_ep: int
) -> tuple[dict[str, torch.Tensor], int]:
    """Expose dense tensors and decode's local expert rows using the existing storage.

    The inference GEMM reads the stacked FC1/FC2 buffers, while TE also holds a
    parameter per local expert. Both representations must point at the same rows.
    The caller serializes each underlying storage once, including for a nonzero
    view offset, and imports the descriptors on the same physical device.

    The TRT-LLM routed backend converts the stacks to its own layout (still one
    leading row per expert) and frees the per-expert parameters, so only the
    converted stacks are exposed; `trtllm_expert_state` carries the rest.
    """
    for module in model.modules():
        if isinstance(module, InferenceGroupedMLP) and not module._concatenated_weights_built:
            # Build the stacked expert buffers the grouped GEMM reads, as the first
            # inference forward would; the decoder maps these buffers.
            InferenceMode.set_active()
            module.build_inference_weights()
    tensors = model_tensors(model)
    groups = 0
    expert_bytes = 0
    for prefix, module in model.named_modules():
        if not isinstance(module, InferenceGroupedMLP):
            continue
        if module._uses_mxfp8_weights or module._nvfp4_recipe is not None:
            raise ValueError("Only BF16 expert weights can be shared with the decoder")
        owner_ep = module.ep_group.size()
        owner_count = module.num_local_experts
        total = owner_ep * owner_count
        if decode_ep % owner_ep or total % decode_ep or not 0 <= decode_rank < decode_ep:
            raise ValueError("The requested decode expert partition is incompatible")
        count = total // decode_ep
        start = decode_rank * count - module.ep_group.rank() * owner_count
        if not 0 <= start <= owner_count - count:
            raise ValueError(f"{prefix}: the paired GPU does not own decode's global experts")
        converted = module._canonical_expert_weights_consumed
        for linear, buffer_name in module.inference_weight_groups():
            name = f"{prefix}.{buffer_name}"
            stack = tensors[name]
            if stack.dtype != torch.bfloat16:
                raise ValueError(f"{name}: expected a BF16 expert buffer")
            view = stack.narrow(0, start, count)
            if not view.is_contiguous():
                raise ValueError(f"{name}: grouped GEMM requires contiguous expert rows")
            tensors[name] = view
            expert_bytes += view.numel() * view.element_size()
            for i in range(owner_count):
                del tensors[f"{prefix}.{linear}.weight{i}"]
            if converted:
                # The decoder empties its per-expert parameters too (trtllm_expert_state).
                continue
            for i, row in enumerate(view.unbind(0)):
                tensors[f"{prefix}.{linear}.weight{i}"] = row
        groups += 1
    if not groups:
        raise ValueError("No inference grouped-expert layers were found")
    return tensors, expert_bytes


def trtllm_expert_state(model: torch.nn.Module) -> dict[str, int]:
    """Padded intermediate size of each expert layer converted to the TRT-LLM layout.

    With the converted stacks, this is all a decoder needs to put its expert layers in
    the owner's state (see `bind_decode_tensors`).
    """
    return {
        prefix: module._trtllm_intermediate_size
        for prefix, module in model.named_modules()
        if isinstance(module, InferenceGroupedMLP) and module._canonical_expert_weights_consumed
    }


def bind_decode_tensors(model, tensors: dict, trtllm_state: dict | None = None):
    """Bind a meta-initialized decoder to `local_decode_weights` of a model in this process.

    The decoder's parameters and buffers become aliases of `tensors`; the owner keeps its
    own tensor objects. Expert layers end up in the owner's state: stacked buffers built,
    and for the TRT-LLM routed backend (`trtllm_state`, see `trtllm_expert_state`) the
    converted stacks installed and the per-expert parameters emptied, so the first
    forward does not rebuild or reconvert them.
    """
    trtllm_state = trtllm_state or {}
    if any(not p.is_meta for p in model.parameters()):
        raise ValueError("Construct the decoder on the meta device before importing its weights")
    target = model_tensors(model)
    trtllm_stacks: dict[str, dict[str, torch.Tensor]] = {}
    for name, tensor in tensors.items():
        if not tensor.is_cuda:
            continue
        # A new alias: the swap below exchanges the contents of the two objects.
        tensor = tensor.detach()
        shape = tensor.shape
        module_name, _, field = name.rpartition(".")
        module = model.get_submodule(module_name)
        original = target.get(name)
        if original is None:
            if not isinstance(module, InferenceGroupedMLP):
                raise ValueError(f"Unexpected lazy weight {name}")
            if module_name in trtllm_state:
                if field not in dict(module._TRTLLM_WEIGHT_GROUPS).values():
                    raise ValueError(f"Unexpected lazy weight {name}")
                trtllm_stacks.setdefault(module_name, {})[field] = tensor
                continue
            if field not in dict(module._EXPERT_WEIGHT_GROUPS).values():
                raise ValueError(f"Unexpected lazy weight {name}")
            module.register_buffer(field, tensor, persistent=False)
            module._uses_mxfp8_weights = False
            module._concatenated_weights_built = True
            continue
        # Some dense modules construct FP32 parameters before the native loader
        # applies the deployment precision. The loaded owner supplies that dtype.
        if original.shape != tensor.shape:
            raise ValueError(f"Shared weight shape differs for {name}: {original.shape} vs {shape}")
        if field in module._parameters:
            tensor = torch.nn.Parameter(tensor, requires_grad=False)
            tensor.__dict__.update(vars(original))
        # GDP context-parallel helpers retain references to the Parameter objects.
        if original.is_meta or original.data_ptr() != tensor.data_ptr():
            torch.utils.swap_tensors(original, tensor)
    for module_name, intermediate_size in trtllm_state.items():
        stacks = trtllm_stacks.get(module_name, {})
        module = model.get_submodule(module_name)
        try:
            fc1, fc2 = (stacks[name] for _, name in module._TRTLLM_WEIGHT_GROUPS)
        except KeyError:
            raise ValueError(f"{module_name}: missing TRT-LLM expert stacks") from None
        module.adopt_trtllm_weights(fc1, fc2, intermediate_size)
    if any(t.is_meta for t in model_tensors(model).values()):
        raise ValueError("The imported views did not materialize the complete decoder")
    return model.eval()
