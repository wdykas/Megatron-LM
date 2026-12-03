# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CUDA storage descriptors and MPS client checks for co-resident Megatron workers."""

import os
import subprocess

import torch
import torch.distributed as dist
from torch.multiprocessing import reductions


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
