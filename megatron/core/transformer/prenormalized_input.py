# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Inference-only fusion of a residual read with the RMSNorm that consumes it.

A wide-residual layer reads its branch input from the residual stream and the branch
normalizes it first, either with a norm module or inside a fused norm + linear. In
inference the read kernel can apply that RMSNorm itself, saving one kernel and one round
trip of the branch input through memory.

The pairing is fixed when the layer is built: ``pair_read_with_rmsnorm`` records the norm
owner on the reader and marks the owner. While ``fusion_active()`` holds, the reader returns
the normalized input and the owner skips its norm (``skips_norm``); both sides evaluate the
same predicate in the same forward, so a pair never normalizes twice or not at all. Training,
recompute and batch-invariant inference keep the separate read and norm. Set
MCORE_INFERENCE_FUSED_READ_NORM=0 to keep them separate in inference too.
"""

import os
import weakref
from typing import Optional

import torch
from torch import nn

_PRENORMALIZED_ATTR = "_input_rmsnorm_fused_into_read"
_PAIRED_NORM_ATTR = "_paired_input_rmsnorm"


_ENABLED = os.environ.get("MCORE_INFERENCE_FUSED_READ_NORM", "1") != "0"


def fusion_active() -> bool:
    """Whether paired reads normalize their output (inference outside batch-invariant mode)."""
    # Imported here: tensor_parallel's inference layers import this module.
    from megatron.core.inference.utils import InferenceMode
    from megatron.core.transformer.custom_layers.batch_invariant_kernels import (
        is_batch_invariant_mode_enabled,
    )

    return _ENABLED and InferenceMode.is_active() and not is_batch_invariant_mode_enabled()


def skips_norm(norm_owner: nn.Module) -> bool:
    """Whether ``norm_owner`` receives its input already normalized by its paired read."""
    return getattr(norm_owner, _PRENORMALIZED_ATTR, False) and fusion_active()


def rmsnorm_params(norm_owner: nn.Module, config) -> Optional[tuple[torch.Tensor, float]]:
    """``(weight, eps)`` of an RMSNorm the read can apply, or None.

    Accepts a Transformer Engine ``RMSNorm`` module and the inference fused norm + linear
    (``InferenceLayerNormColumnParallelLinear``); zero-centered gamma is not fused.
    """
    if config.normalization != "RMSNorm" or config.layernorm_zero_centered_gamma:
        return None
    from megatron.core.tensor_parallel.inference_layers import (
        InferenceLayerNormColumnParallelLinear,
    )

    if isinstance(norm_owner, InferenceLayerNormColumnParallelLinear):
        return norm_owner.layer_norm_weight, norm_owner.eps
    if type(norm_owner).__name__ == "RMSNorm" and not getattr(
        norm_owner, "zero_centered_gamma", False
    ):
        weight = getattr(norm_owner, "weight", None)
        eps = getattr(norm_owner, "eps", None)
        if isinstance(weight, torch.Tensor) and eps is not None:
            return weight, eps
    return None


def pair_read_with_rmsnorm(reader: nn.Module, norm_owner: nn.Module, config) -> bool:
    """Let ``reader`` apply ``norm_owner``'s RMSNorm in inference; returns whether paired.

    ``norm_owner`` must be the only consumer of the reader's output.
    """
    if rmsnorm_params(norm_owner, config) is None:
        return False
    # A plain reference, not a submodule: the norm's weights stay where the checkpoint has them.
    object.__setattr__(reader, _PAIRED_NORM_ATTR, weakref.ref(norm_owner))
    setattr(norm_owner, _PRENORMALIZED_ATTR, True)
    return True


def paired_rmsnorm(reader: nn.Module, config) -> Optional[tuple[torch.Tensor, float]]:
    """The RMSNorm ``reader`` applies in this forward, or None."""
    norm_ref = reader.__dict__.get(_PAIRED_NORM_ATTR)
    if norm_ref is None or not fusion_active():
        return None
    return rmsnorm_params(norm_ref(), config)
