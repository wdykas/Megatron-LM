# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Paged decode attention that splits the work by the cached tokens actually present.

One query token per request attends to its paged KV cache. FlashAttention-2's split-KV
decode sizes its splits from the page table's width, which is the maximum sequence
length: a 64k-token table splits every request into fixed 7k-token ranges whatever its
length, so a few long requests leave most of the GPU idle while one CTA per split walks
its range alone. Here the cached tokens of all requests are cut into CHUNK-token work
items, and a fixed grid of CTAs (CUDA-graph compatible) strides over the items, so the
work spreads over the GPU for any mix of lengths. A second kernel merges each request's
partial results with their log-sum-exp.

Supports grouped-query attention (query heads a multiple of KV heads), one query token
per request, causal decode without window, softcap or sinks. Set
MCORE_INFERENCE_PAGED_DECODE_ATTENTION=0 to decode with FlashAttention-2's split-KV kernel.
"""

import os
from typing import Optional

import torch

try:
    import triton
    import triton.language as tl

    from megatron.core.inference.triton_pdl import gdc_wait, pdl_kwargs

    HAVE_TRITON = True
except ImportError:
    HAVE_TRITON = False

# Cached tokens per work item: a multiple of the page size.
_CHUNK_TOKENS = 512
# Key/value tokens per inner tile.
_BLOCK_N = 64
# Work-item CTAs per SM per KV head.
_CTAS_PER_SM = 2

_ENABLED = os.environ.get("MCORE_INFERENCE_PAGED_DECODE_ATTENTION", "1") != "0"

_workspaces = {}


if HAVE_TRITON:

    @triton.jit
    def _request_of_item(seqlens_ptr, item, B, BLOCK_B: tl.constexpr, CHUNK: tl.constexpr):
        """Request index and first token of work item `item`, and the request's length."""
        b = tl.arange(0, BLOCK_B)
        lengths = tl.load(seqlens_ptr + b, mask=b < B, other=0)
        counts = (lengths + CHUNK - 1) // CHUNK
        inclusive = tl.cumsum(counts, axis=0)
        request = tl.sum((inclusive <= item).to(tl.int32), axis=0)
        first_item = tl.sum(tl.where(b < request, counts, 0), axis=0)
        length = tl.sum(tl.where(b == request, lengths, 0), axis=0)
        return request, (item - first_item) * CHUNK, length

    @triton.jit
    def _paged_decode_partial_kernel(
        q_ptr,  # [B, H, D]
        k_ptr,  # [num_pages, PAGE, KVH, D]
        v_ptr,
        block_table_ptr,  # [B, W] int32
        seqlens_ptr,  # [B] int32
        partial_o_ptr,  # [max_items, KVH, GROUP_PAD, D] fp32
        partial_ml_ptr,  # [max_items, KVH, GROUP_PAD, 2] fp32
        B,
        W,
        max_items,
        scale,
        stride_qb,
        stride_qh,
        stride_kp,
        stride_kt,
        stride_kh,
        stride_vp,
        stride_vt,
        stride_vh,
        KVH: tl.constexpr,
        GROUP: tl.constexpr,
        GROUP_PAD: tl.constexpr,
        D: tl.constexpr,
        PAGE: tl.constexpr,
        CHUNK: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_B: tl.constexpr,
        USE_PDL: tl.constexpr = False,
    ):
        if USE_PDL:
            gdc_wait()
        pid = tl.program_id(0)
        kvh = tl.program_id(1)
        num_ctas = tl.num_programs(0)
        b = tl.arange(0, BLOCK_B)
        lengths = tl.load(seqlens_ptr + b, mask=b < B, other=0)
        total_items = tl.minimum(tl.sum((lengths + CHUNK - 1) // CHUNK, axis=0), max_items)
        g = tl.arange(0, GROUP_PAD)
        d = tl.arange(0, D)
        n = tl.arange(0, BLOCK_N)
        g_mask = g < GROUP
        for item in tl.range(pid, total_items, num_ctas):
            request, start, length = _request_of_item(seqlens_ptr, item, B, BLOCK_B, CHUNK)
            q = tl.load(
                q_ptr
                + request.to(tl.int64) * stride_qb
                + (kvh * GROUP + g[:, None]) * stride_qh
                + d[None, :],
                mask=g_mask[:, None],
                other=0.0,
            )
            m_i = tl.full([GROUP_PAD], float("-inf"), tl.float32)
            l_i = tl.zeros([GROUP_PAD], tl.float32)
            acc = tl.zeros([GROUP_PAD, D], tl.float32)
            end = tl.minimum(start + CHUNK, length)
            for tile in tl.range(start, end, BLOCK_N):
                tokens = tile + n
                page = tl.load(block_table_ptr + request.to(tl.int64) * W + tile // PAGE).to(
                    tl.int64
                )
                slot = tokens % PAGE
                valid = tokens < end
                k_rows = page * stride_kp + slot * stride_kt + kvh * stride_kh
                k = tl.load(k_ptr + k_rows[:, None] + d[None, :], mask=valid[:, None], other=0.0)
                s = tl.dot(q, tl.trans(k)) * scale
                s = tl.where(valid[None, :], s, float("-inf"))
                m_new = tl.maximum(m_i, tl.max(s, axis=1))
                alpha = tl.exp(m_i - m_new)
                p = tl.exp(s - m_new[:, None])
                l_i = l_i * alpha + tl.sum(p, axis=1)
                v_rows = page * stride_vp + slot * stride_vt + kvh * stride_vh
                v = tl.load(v_ptr + v_rows[:, None] + d[None, :], mask=valid[:, None], other=0.0)
                acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
                m_i = m_new
            base = (item.to(tl.int64) * KVH + kvh) * GROUP_PAD + g
            tl.store(partial_o_ptr + base[:, None] * D + d[None, :], acc)
            tl.store(partial_ml_ptr + base * 2, m_i)
            tl.store(partial_ml_ptr + base * 2 + 1, l_i)

    @triton.jit
    def _paged_decode_combine_kernel(
        partial_o_ptr,
        partial_ml_ptr,
        seqlens_ptr,
        out_ptr,  # [B, H, D] contiguous
        B,
        KVH: tl.constexpr,
        GROUP: tl.constexpr,
        GROUP_PAD: tl.constexpr,
        D: tl.constexpr,
        CHUNK: tl.constexpr,
        BLOCK_B: tl.constexpr,
        USE_PDL: tl.constexpr = False,
    ):
        if USE_PDL:
            gdc_wait()
        request = tl.program_id(0)
        kvh = tl.program_id(1)
        b = tl.arange(0, BLOCK_B)
        lengths = tl.load(seqlens_ptr + b, mask=b < B, other=0)
        counts = (lengths + CHUNK - 1) // CHUNK
        first = tl.sum(tl.where(b < request, counts, 0), axis=0)
        count = tl.sum(tl.where(b == request, counts, 0), axis=0)
        g = tl.arange(0, GROUP_PAD)
        d = tl.arange(0, D)
        m = tl.full([GROUP_PAD], float("-inf"), tl.float32)
        l = tl.zeros([GROUP_PAD], tl.float32)
        acc = tl.zeros([GROUP_PAD, D], tl.float32)
        for item in tl.range(first, first + count):
            base = (item.to(tl.int64) * KVH + kvh) * GROUP_PAD + g
            m_j = tl.load(partial_ml_ptr + base * 2)
            l_j = tl.load(partial_ml_ptr + base * 2 + 1)
            o_j = tl.load(partial_o_ptr + base[:, None] * D + d[None, :])
            m_new = tl.maximum(m, m_j)
            a = tl.exp(m - m_new)
            a_j = tl.exp(m_j - m_new)
            l = l * a + l_j * a_j
            acc = acc * a[:, None] + o_j * a_j[:, None]
            m = m_new
        out = tl.where(l[:, None] > 0, acc / l[:, None], 0.0)
        g_mask = g < GROUP
        tl.store(
            out_ptr
            + (request.to(tl.int64) * KVH * GROUP + kvh * GROUP + g[:, None]) * D
            + d[None, :],
            out.to(out_ptr.dtype.element_ty),
            mask=g_mask[:, None],
        )


def _workspace(max_items: int, kvh: int, group_pad: int, d: int, device) -> tuple:
    key = (device, max_items, kvh, group_pad, d)
    if key not in _workspaces:
        _workspaces[key] = (
            torch.empty(max_items, kvh, group_pad, d, dtype=torch.float32, device=device),
            torch.empty(max_items, kvh, group_pad, 2, dtype=torch.float32, device=device),
        )
    return _workspaces[key]


def supports_paged_decode(q: torch.Tensor, k_cache: torch.Tensor) -> bool:
    """Whether `paged_decode_attention` handles these shapes: one query token per request,
    query heads a multiple of KV heads, a power-of-two head dim and a page size that is a
    multiple of the inner tile and divides the chunk (and the kernel is not disabled)."""
    if not _ENABLED or not HAVE_TRITON or q.dim() != 4 or q.shape[1] != 1:
        return False
    if q.stride(3) != 1 or k_cache.stride(3) != 1:
        return False
    heads, d = q.shape[2], q.shape[3]
    page, kvh = k_cache.shape[1], k_cache.shape[2]
    return (
        heads % kvh == 0
        and d in (64, 128, 256)
        and page % _BLOCK_N == 0
        and _CHUNK_TOKENS % page == 0
    )


def paged_decode_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_table: torch.Tensor,
    seqlens: torch.Tensor,
    softmax_scale: float,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Causal decode attention of one query token per request over a paged KV cache.

    Args:
        q: [B, 1, H, D] queries.
        k_cache, v_cache: [num_pages, page_size, KVH, D] paged keys and values.
        block_table: [B, W] int32 page indices of each request.
        seqlens: [B] int32 cached tokens of each request, the query's own included;
            0 for padding rows, whose output is zero.
        softmax_scale: scale of the attention logits.
        out: optional [B, 1, H, D] output buffer.

    Returns:
        [B, 1, H, D] attention output in q's dtype.
    """
    batch, _, heads, d = q.shape
    num_pages, page, kvh, _ = k_cache.shape
    group = heads // kvh
    group_pad = max(16, triton.next_power_of_2(group))
    width = block_table.shape[1]
    # Work items can never exceed the pages in the pool, nor every request at full width.
    max_items = min(
        batch * triton.cdiv(width * page, _CHUNK_TOKENS),
        triton.cdiv(num_pages * page, _CHUNK_TOKENS) + batch,
    )
    partial_o, partial_ml = _workspace(max_items, kvh, group_pad, d, q.device)
    assert v_cache.stride(3) == 1, "paged_decode_attention needs contiguous head dims"
    if out is None:
        out = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    sms = torch.cuda.get_device_properties(q.device).multi_processor_count
    block_b = max(16, triton.next_power_of_2(batch))
    _paged_decode_partial_kernel[(sms * _CTAS_PER_SM, kvh)](
        q,
        k_cache,
        v_cache,
        block_table,
        seqlens,
        partial_o,
        partial_ml,
        batch,
        width,
        max_items,
        softmax_scale,
        q.stride(0),
        q.stride(2),
        *k_cache.stride()[:3],
        *v_cache.stride()[:3],
        KVH=kvh,
        GROUP=group,
        GROUP_PAD=group_pad,
        D=d,
        PAGE=page,
        CHUNK=_CHUNK_TOKENS,
        BLOCK_N=_BLOCK_N,
        BLOCK_B=block_b,
        num_warps=4,
        **pdl_kwargs(),
    )
    _paged_decode_combine_kernel[(batch, kvh)](
        partial_o,
        partial_ml,
        seqlens,
        out,
        batch,
        KVH=kvh,
        GROUP=group,
        GROUP_PAD=group_pad,
        D=d,
        CHUNK=_CHUNK_TOKENS,
        BLOCK_B=block_b,
        num_warps=4,
        **pdl_kwargs(),
    )
    return out
