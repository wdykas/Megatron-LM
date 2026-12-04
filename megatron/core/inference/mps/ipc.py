# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CUDA IPC sharing of weights and inference state between co-resident MPS processes."""

import fcntl
import os
import subprocess
import time

import torch
import torch.distributed as dist
from torch.multiprocessing import reductions

from megatron.core.inference.utils import InferenceMode
from megatron.core.transformer.moe.experts import InferenceGroupedMLP


def ipc(tensor):
    """Describe a CUDA tensor for `rebuild_ipc` in another process on the same GPU.

    The descriptor holds the shape, stride, storage offset and an IPC memory handle;
    serializing it never serializes tensor payload bytes.
    """
    if not tensor.is_cuda:
        raise ValueError("Only CUDA storage can be exported to the peer")
    rebuild, descriptor = reductions.reduce_tensor(tensor.detach())
    assert rebuild is reductions.rebuild_cuda_tensor
    return descriptor


def rebuild_ipc(descriptor):
    """Map a tensor described by `ipc` in this process."""
    return reductions.rebuild_cuda_tensor(*descriptor)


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


def verify_mps_client(role: str, attempts: int = 10) -> None:
    """Check that this process attached to the MPS daemon after CUDA initialization.

    A reachable daemon alone is insufficient: a process that initialized CUDA before
    the daemon started runs outside MPS. Queries from concurrent workers are
    serialized, and a just-attached client may take a moment to be listed.
    """

    def control(command):
        output = subprocess.check_output(
            ["nvidia-cuda-mps-control"], input=command + "\n", text=True
        )
        return [int(line) for line in output.splitlines() if line.strip().isdigit()]

    lock_path = os.path.join(os.environ.get("CUDA_MPS_PIPE_DIRECTORY", "/tmp"), "verify.lock")
    with open(lock_path, "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for attempt in range(attempts):
            for server in control("get_server_list"):
                if os.getpid() in control(f"get_client_list {server}"):
                    gpu = torch.cuda.get_device_properties(torch.cuda.current_device()).uuid
                    print(
                        f"MPS {role} rank={dist.get_rank()} gpu={gpu} client={os.getpid()} "
                        f"server={server}",
                        flush=True,
                    )
                    return
            time.sleep(0.2)
    raise RuntimeError(f"The {role} worker is not attached to the selected MPS daemon")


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
        for linear, buffer_name in module._EXPERT_WEIGHT_GROUPS:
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
            for i, row in enumerate(view.unbind(0)):
                tensors[f"{prefix}.{linear}.weight{i}"] = row
        groups += 1
    if not groups:
        raise ValueError("No inference grouped-expert layers were found")
    return tensors, expert_bytes


def export_decode_weights(model, decode_rank: int, decode_ep: int):
    """Export one CUDA IPC handle per backing storage and the decoder's local views."""
    tensors, expert_bytes = local_decode_weights(model, decode_rank, decode_ep)
    storage_ids = {}
    handles = []
    views = {}
    mapped_storage_bytes = 0
    for name, tensor in tensors.items():
        if not tensor.is_cuda:
            continue
        storage = tensor.untyped_storage()
        key = (storage.data_ptr(), tensor.dtype)
        if key not in storage_ids:
            storage_ids[key] = len(handles)
            flat = tensor.new_empty(0).set_(
                storage, 0, (storage.nbytes() // tensor.element_size(),), (1,)
            )
            handles.append(ipc(flat))
            mapped_storage_bytes += storage.nbytes()
        views[name] = (storage_ids[key], tensor.shape, tensor.stride(), tensor.storage_offset())
    uuid = str(torch.cuda.get_device_properties(torch.cuda.current_device()).uuid)
    return (uuid, handles, views), expert_bytes, mapped_storage_bytes


def bind_decode_weights(model, descriptor):
    """Bind a meta-initialized decoder to a peer's weights on the same physical GPU."""
    uuid, handles, views = descriptor
    if uuid != str(torch.cuda.get_device_properties(torch.cuda.current_device()).uuid):
        raise ValueError("Decode weights must be mapped on the exporting GPU")
    if any(not p.is_meta for p in model.parameters()):
        raise ValueError("Construct the decoder on the meta device before importing its weights")
    storages = [reductions.rebuild_cuda_tensor(*handle) for handle in handles]
    target = model_tensors(model)
    for name, (storage_id, shape, stride, offset) in views.items():
        tensor = storages[storage_id].as_strided(shape, stride, offset)
        module_name, _, field = name.rpartition(".")
        module = model.get_submodule(module_name)
        original = target.get(name)
        if original is None:
            if not isinstance(module, InferenceGroupedMLP) or field not in (
                "_fc1_weight",
                "_fc2_weight",
            ):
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
    if any(t.is_meta for t in model_tensors(model).values()):
        raise ValueError("The imported views did not materialize the complete decoder")
    return model.eval()
