# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""The fixed-grid MoE row kernels and the eager token chunking of mcore_fused_moe.

- row_kernel_grid: one full wave of resident CTAs, at most one per row.
- The activation, unpermute and zeroing kernels compute exactly the used rows, whether
  the grid is larger or much smaller than them, and leave the rest of a tall buffer alone.
- mcore_fused_moe gives the same output when a large eager call runs in token chunks.
"""

import pytest
import torch

from megatron.core.inference.moe import permute
from megatron.core.inference.moe.activations import padded_squared_relu
from megatron.core.inference.moe.permute import row_kernel_grid, unpermute_tokens

SENTINEL = 7.0


def _vt(n):
    return torch.tensor(n, dtype=torch.int32, device="cuda")


@pytest.fixture(params=["full_wave", "two_ctas"])
def grid(request, monkeypatch):
    """Run each kernel test with the real grid and with a two-CTA grid, so every CTA
    strides over many rows."""
    if request.param == "two_ctas":
        monkeypatch.setattr(permute, "_ROW_KERNEL_CTAS_PER_SM", 1)
        monkeypatch.setattr(permute, "_get_num_sms", lambda device: 2)
    return request.param


class TestRowKernelGrid:

    def test_full_wave_capped_by_rows(self):
        sms = torch.cuda.get_device_properties(0).multi_processor_count
        wave = sms * permute._ROW_KERNEL_CTAS_PER_SM
        assert row_kernel_grid(10**7, torch.device("cuda")) == wave
        assert row_kernel_grid(wave + 1, torch.device("cuda")) == wave
        assert row_kernel_grid(37, torch.device("cuda")) == 37
        assert row_kernel_grid(0, torch.device("cuda")) == 1


class TestRowBound:
    """A tall buffer (as the NVLS dispatcher allocates) with few used rows."""

    @pytest.mark.parametrize("n_used", [0, 1, 37, 1000])
    def test_squared_relu_computes_used_rows_only(self, grid, n_used):
        torch.manual_seed(0)
        height, width = 4096, 96
        x = torch.randn(height, width, device="cuda", dtype=torch.bfloat16)
        perm_map = torch.randint(-1, 50, (height,), dtype=torch.int32, device="cuda")
        out = padded_squared_relu(x, perm_map, _vt(n_used), zero_padding=True)
        expected = torch.relu(x[:n_used].float()).square().to(torch.bfloat16)
        expected[perm_map[:n_used] < 0] = 0
        torch.testing.assert_close(out[:n_used], expected)

    @pytest.mark.parametrize("n_used,valid", [(0, 0), (5, 3), (1500, 700)])
    def test_unpermute_leaves_rows_beyond_valid_untouched(self, grid, n_used, valid):
        torch.manual_seed(1)
        height, num_tokens, hidden = 6000, 2048, 64
        expert_output = torch.randn(height, hidden, device="cuda", dtype=torch.bfloat16)
        probs = torch.rand(height, device="cuda", dtype=torch.float32)
        perm_map = torch.full((height,), -1, dtype=torch.int32, device="cuda")
        if valid:
            perm_map[:n_used] = torch.randint(0, valid, (n_used,), device="cuda").int()
            perm_map[:n_used:7] = -1
        # Rows past n_used point at real tokens: reading them would corrupt the output.
        perm_map[n_used:] = 0
        out = torch.full((num_tokens, hidden), SENTINEL, device="cuda", dtype=torch.float32)
        unpermute_tokens(expert_output, probs, perm_map, num_tokens, _vt(n_used), _vt(valid), out)

        expected = torch.zeros(valid, hidden, device="cuda", dtype=torch.float32)
        live = perm_map[:n_used] >= 0
        rows = torch.arange(n_used, device="cuda")[live]
        expected.index_add_(
            0, perm_map[rows].long(), expert_output[rows].float() * probs[rows, None]
        )
        torch.testing.assert_close(out[:valid], expected, atol=1e-5, rtol=1e-5)
        assert torch.all(out[valid:] == SENTINEL)


class TestEagerChunking:
    """Chunked and unchunked eager calls agree (up to the order of atomic adds)."""

    @pytest.mark.parametrize("valid", [0, 3, 250, 1000])
    @pytest.mark.parametrize("rank", [0, 1])
    @pytest.mark.parametrize("with_out", [False, True])
    def test_chunked_matches_whole(self, monkeypatch, valid, rank, with_out):
        from megatron.core.inference.moe import fused_moe as F

        torch.manual_seed(2)
        num_local, ep, topk, hidden, ffn, tokens = 8, 2, 4, 256, 512, 1000
        hs = torch.randn(tokens, hidden, device="cuda", dtype=torch.bfloat16)
        probs = torch.rand(tokens, topk, device="cuda", dtype=torch.float32)
        routing = torch.stack(
            [torch.randperm(num_local * ep, device="cuda")[:topk] for _ in range(tokens)]
        ).int()
        fc1 = torch.randn(num_local, ffn, hidden, device="cuda", dtype=torch.bfloat16) * 0.05
        fc2 = torch.randn(num_local, hidden, ffn, device="cuda", dtype=torch.bfloat16) * 0.05

        def run(max_rows):
            monkeypatch.setattr(F, "_MAX_EAGER_EXPERT_ROWS", max_rows)
            out = (
                torch.full((tokens, hidden), SENTINEL, device="cuda", dtype=torch.float32)
                if with_out
                else None
            )
            result = F.mcore_fused_moe(
                hs,
                probs,
                fc1,
                fc2,
                F.ActivationType.SQUARED_RELU,
                num_local,
                rank * num_local,
                _vt(valid),
                routing,
                out=out,
                activation_clamp_scale=16.0,
            )
            if with_out:
                assert result.data_ptr() == out.data_ptr()
            return result.clone()

        whole = run(1 << 30)
        # 333 rows / top-4 -> 83-token chunks: chunk edges fall inside the valid prefix.
        chunked = run(333)
        torch.testing.assert_close(chunked[:valid], whole[:valid], atol=1e-5, rtol=1e-5)
        if with_out:
            assert torch.all(chunked[valid:] == SENTINEL)
