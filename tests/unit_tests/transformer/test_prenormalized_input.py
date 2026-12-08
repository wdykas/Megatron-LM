# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Inference fusion of a wide-residual read with the RMSNorm that consumes it."""

import pytest
import torch

from megatron.core.inference.utils import InferenceMode
from megatron.core.transformer import prenormalized_input
from megatron.core.transformer.streamwise_residual_ops import (
    streamwise_sigmoid_read,
    streamwise_sigmoid_read_rmsnorm,
)
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.transformer.wide_residual import StreamwiseSigmoidWideResidualRead
from megatron.core.transformer.wide_residual_config import WideResidualConfig

te = pytest.importorskip("transformer_engine.pytorch")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _config(hidden_size: int, num_streams: int = 3) -> TransformerConfig:
    return TransformerConfig(
        num_layers=1,
        hidden_size=hidden_size,
        num_attention_heads=2,
        normalization="RMSNorm",
        layernorm_epsilon=1e-5,
        params_dtype=torch.bfloat16,
        bf16=True,
        wide_residual=WideResidualConfig(
            num_streams=num_streams, streamwise_sigmoid_init_scale=0.5
        ),
    )


def _inputs(rows, width, num_streams, dtype, seed=0):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    hidden = torch.randn(rows, num_streams * width, device="cuda", generator=generator).to(dtype)
    logits = torch.zeros(128, device="cuda")
    logits[:num_streams] = torch.randn(num_streams, device="cuda", generator=generator)
    weight = (1 + 0.1 * torch.randn(width, device="cuda", generator=generator)).to(torch.bfloat16)
    return hidden, logits, weight


def _te_rmsnorm(width, weight, eps):
    norm = te.RMSNorm(width, eps=eps, params_dtype=torch.bfloat16)
    with torch.no_grad():
        norm.weight.copy_(weight)
    return norm


@pytest.mark.parametrize("rows", [1, 37, 4096])
@pytest.mark.parametrize("width", [256, 3072])
@pytest.mark.parametrize("stream_dtype", [torch.bfloat16, torch.float32])
def test_fused_read_rmsnorm_matches_read_then_te_rmsnorm(rows, width, stream_dtype):
    num_streams, eps = 3, 1e-5
    hidden, logits, weight = _inputs(rows, width, num_streams, stream_dtype)
    norm = _te_rmsnorm(width, weight, eps)
    with InferenceMode.active(), torch.inference_mode():
        read = streamwise_sigmoid_read(hidden, logits, num_streams, output_dtype=torch.bfloat16)
        expected = norm(read)
        fused = streamwise_sigmoid_read_rmsnorm(
            hidden, logits, num_streams, weight, eps, output_dtype=torch.bfloat16
        )
    assert fused.dtype == torch.bfloat16 and fused.shape == expected.shape
    # The same fp32 value up to the reduction order of the mean square, rounded once to bf16:
    # within two ulps (one ulp after rounding plus one for rounding near a binade edge).

    torch.testing.assert_close(fused.float(), expected.float(), atol=1e-5, rtol=2**-6)


def test_fallback_also_normalizes():
    """Ineligible inputs (non-contiguous) still return the normalized read."""
    num_streams, width, eps = 3, 256, 1e-5
    hidden, logits, weight = _inputs(64, width, num_streams, torch.bfloat16)
    strided = torch.cat([hidden, hidden], dim=-1)[:, : num_streams * width]
    norm = _te_rmsnorm(width, weight, eps)
    with InferenceMode.active(), torch.inference_mode():
        expected = norm(
            streamwise_sigmoid_read(hidden, logits, num_streams, output_dtype=torch.bfloat16)
        )
        fused = streamwise_sigmoid_read_rmsnorm(
            strided, logits, num_streams, weight, eps, output_dtype=torch.bfloat16
        )
    torch.testing.assert_close(fused.float(), expected.float(), atol=1e-5, rtol=2**-6)


def test_paired_read_and_norm_normalize_exactly_once(monkeypatch):
    """A paired reader normalizes only while fusion is active, and its norm owner skips its
    norm exactly then: reader + owner give one normalization in every mode."""
    width, num_streams = 256, 3
    config = _config(width, num_streams)
    reader = StreamwiseSigmoidWideResidualRead(config, layer_number=1, branch_name="test").cuda()
    hidden, _, weight = _inputs(16, width, num_streams, torch.bfloat16)
    norm = _te_rmsnorm(width, weight, config.layernorm_epsilon)
    keys = set(reader.state_dict())
    assert prenormalized_input.pair_read_with_rmsnorm(reader, norm, config)
    # The pairing adds nothing to the reader's state dict (the norm keeps its own weights).
    assert set(reader.state_dict()) == keys

    def branch_input():
        read = reader(hidden)
        return read if prenormalized_input.skips_norm(norm) else norm(read)

    with torch.inference_mode():
        separate = branch_input()  # training/eval outside an engine: no fusion
        assert not prenormalized_input.skips_norm(norm)
        with InferenceMode.active():
            assert prenormalized_input.skips_norm(norm)
            fused = branch_input()
        monkeypatch.setattr(prenormalized_input, "_ENABLED", False)
        with InferenceMode.active():
            assert not prenormalized_input.skips_norm(norm)
            opted_out = branch_input()
    torch.testing.assert_close(fused.float(), separate.float(), atol=1e-5, rtol=2**-6)
    assert torch.equal(opted_out, separate)


def test_unsupported_norms_are_not_paired():
    width = 256
    config = _config(width)
    reader = StreamwiseSigmoidWideResidualRead(config, layer_number=1, branch_name="test")
    layer_norm = te.LayerNorm(width)
    assert not prenormalized_input.pair_read_with_rmsnorm(reader, layer_norm, config)
    assert prenormalized_input.paired_rmsnorm(reader, config) is None
    assert not prenormalized_input.skips_norm(layer_norm)
