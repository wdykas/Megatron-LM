# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""paged_decode_attention against a dense reference and FlashAttention-2's paged decode."""

import pytest
import torch

from megatron.core.inference.paged_decode_attention import (
    paged_decode_attention,
    supports_paged_decode,
)


def _reference(q, k_cache, v_cache, block_table, seqlens, scale):
    batch, _, heads, dim = q.shape
    page, kv_heads = k_cache.shape[1], k_cache.shape[2]
    out = torch.zeros(q.shape, dtype=torch.float32, device=q.device)
    for b in range(batch):
        length = int(seqlens[b])
        if length == 0:
            continue
        pages = block_table[b, : (length + page - 1) // page].long()
        k = k_cache[pages].reshape(-1, kv_heads, dim)[:length].float()
        v = v_cache[pages].reshape(-1, kv_heads, dim)[:length].float()
        k = k.repeat_interleave(heads // kv_heads, 1)
        v = v.repeat_interleave(heads // kv_heads, 1)
        scores = torch.einsum("hd,lhd->hl", q[b, 0].float(), k) * scale
        out[b, 0] = torch.einsum("hl,lhd->hd", scores.softmax(-1), v)
    return out


@pytest.mark.parametrize("heads,kv_heads,dim", [(16, 1, 256), (32, 2, 128), (8, 8, 64)])
@pytest.mark.parametrize(
    "lengths",
    [
        [1, 63, 64, 65, 255, 256, 257, 511, 512, 513],
        [0, 0, 3000, 0],  # graph padding rows
        [5000] * 3,
    ],
)
def test_matches_reference(heads, kv_heads, dim, lengths):
    torch.manual_seed(0)
    num_pages, page = 200, 256
    # A combined KV buffer: the caches are strided views.
    kv = torch.randn(num_pages, 2, page, kv_heads, dim, device="cuda", dtype=torch.bfloat16)
    k_cache, v_cache = kv[:, 0], kv[:, 1]
    batch, width = len(lengths), 32
    q = torch.randn(batch, 1, heads, dim, device="cuda", dtype=torch.bfloat16)
    seqlens = torch.tensor(lengths, dtype=torch.int32, device="cuda")
    block_table = torch.stack(
        [torch.randperm(num_pages, device="cuda")[:width] for _ in range(batch)]
    ).int()
    scale = dim**-0.5
    assert supports_paged_decode(q, k_cache)
    out = paged_decode_attention(q, k_cache, v_cache, block_table, seqlens, scale)
    expected = _reference(q, k_cache, v_cache, block_table, seqlens, scale)
    torch.testing.assert_close(out.float(), expected, atol=4e-3, rtol=2e-2)
    assert torch.all(out[seqlens == 0] == 0)


def test_matches_flash_attention_2():
    flash_attn = pytest.importorskip("flash_attn")
    torch.manual_seed(1)
    num_pages, page, heads, dim = 400, 256, 16, 256
    k_cache = torch.randn(num_pages, page, 1, dim, device="cuda", dtype=torch.bfloat16)
    v_cache = torch.randn_like(k_cache)
    lengths = [9000, 17, 0, 2048, 300]
    q = torch.randn(len(lengths), 1, heads, dim, device="cuda", dtype=torch.bfloat16)
    seqlens = torch.tensor(lengths, dtype=torch.int32, device="cuda")
    block_table = torch.stack(
        [torch.randperm(num_pages, device="cuda")[:256] for _ in lengths]
    ).int()
    scale = dim**-0.5
    out = paged_decode_attention(q, k_cache, v_cache, block_table, seqlens, scale)
    fa2 = flash_attn.flash_attn_with_kvcache(
        q,
        k_cache,
        v_cache,
        cache_seqlens=seqlens,
        block_table=block_table,
        softmax_scale=scale,
        causal=True,
    )
    live = seqlens > 0
    torch.testing.assert_close(out[live].float(), fa2[live].float(), atol=4e-3, rtol=2e-2)


def test_cuda_graph_replay_follows_lengths():
    """One captured graph serves any lengths: the work split is computed on device."""
    torch.manual_seed(2)
    num_pages, page, heads, dim = 300, 256, 16, 128
    k_cache = torch.randn(num_pages, page, 1, dim, device="cuda", dtype=torch.bfloat16)
    v_cache = torch.randn_like(k_cache)
    batch = 8
    q = torch.randn(batch, 1, heads, dim, device="cuda", dtype=torch.bfloat16)
    seqlens = torch.full((batch,), 100, dtype=torch.int32, device="cuda")
    block_table = torch.stack(
        [torch.randperm(num_pages, device="cuda")[:64] for _ in range(batch)]
    ).int()
    out = torch.empty_like(q)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        paged_decode_attention(q, k_cache, v_cache, block_table, seqlens, 0.1, out=out)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            paged_decode_attention(q, k_cache, v_cache, block_table, seqlens, 0.1, out=out)
    for lengths in ([100] * 8, [0, 1, 9000, 256, 257, 0, 40, 16000]):
        seqlens.copy_(torch.tensor(lengths, dtype=torch.int32))
        graph.replay()
        torch.cuda.synchronize()
        expected = _reference(q, k_cache, v_cache, block_table, seqlens, 0.1)
        torch.testing.assert_close(out.float(), expected, atol=4e-3, rtol=2e-2)
