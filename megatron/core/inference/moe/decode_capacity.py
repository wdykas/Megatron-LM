# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Spend the vacant rows in a grouped expert GEMM's last tile during decode."""

import torch
import triton
import triton.language as tl


@triton.jit
def _active_histogram(ids, active, bins: tl.constexpr):
    # Some GPU histogram lowerings map -1 to the last bin. Count only in-range
    # indices and remove the deliberate padding contribution to bin zero.
    counts = tl.histogram(tl.where(active, ids, 0), bins)
    padding = tl.sum((~active).to(tl.int32))
    return counts - tl.where(tl.arange(0, bins) == 0, padding, 0)


@triton.jit
def _propose(
    LOGITS,
    BIAS,
    BASE_IDS,
    BASE_PROBS,
    REAL,
    IDS,
    WEIGHTS,
    OFFSET,
    EXPERTS: tl.constexpr,
    BINS: tl.constexpr,
    BASE: tl.constexpr,
    EXTRA: tl.constexpr,
    BASE_PAD: tl.constexpr,
    EXTRA_PAD: tl.constexpr,
    SCALE: tl.constexpr,
    BIAS_KIND: tl.constexpr,
):
    row = tl.program_id(0)
    live = row + OFFSET < tl.load(REAL)
    experts = tl.arange(0, BINS)
    slot = tl.arange(0, BASE_PAD)
    primary = tl.load(BASE_IDS + row * BASE + slot, slot < BASE, other=-1).to(tl.int32)
    primary_weight = tl.load(BASE_PROBS + row * BASE + slot, slot < BASE, other=0.0)
    logits = tl.load(LOGITS + row * EXPERTS + experts, experts < EXPERTS, other=0.0).to(tl.float32)
    scores = tl.sigmoid(logits)
    if BIAS_KIND == 2:
        priority = logits - tl.load(BIAS + experts, experts < EXPERTS, other=0.0)
    elif BIAS_KIND == 1:
        priority = scores + tl.load(BIAS + experts, experts < EXPERTS, other=0.0)
    else:
        priority = scores
    # Keep the ordinary router's actual choices and ordering, including ties.
    # Order remaining candidates by decreasing priority, then increasing expert ID.
    bits = priority.to(tl.uint32, bitcast=True)
    sortable = bits ^ tl.where(bits >> 31 != 0, 0xFFFFFFFF, 0x80000000).to(tl.uint32)
    keys = sortable.to(tl.uint64) * BINS + (BINS - 1 - experts).to(tl.uint64)
    excluded = _active_histogram(primary, (slot < BASE) & (primary >= 0), BINS) > 0
    keys = tl.where((experts < EXPERTS) & ~excluded, keys, 0)
    extra_slot = tl.arange(0, EXTRA_PAD)
    best = tl.gather(tl.sort(keys, descending=True), extra_slot, 0)
    optional = BINS - 1 - (best & (BINS - 1)).to(tl.int32)
    base_mass = tl.sum(tl.where(slot < BASE, tl.gather(scores, tl.maximum(primary, 0), 0), 0.0))
    optional_weight = tl.gather(scores, optional, 0) * (SCALE / (base_mass + 1.0e-20))
    out = row * (BASE + EXTRA)
    tl.store(IDS + out + slot, tl.where(live, primary, -1), slot < BASE)
    tl.store(WEIGHTS + out + slot, primary_weight, slot < BASE)
    tl.store(IDS + out + BASE + extra_slot, tl.where(live, optional, -1), extra_slot < EXTRA)
    tl.store(WEIGHTS + out + BASE + extra_slot, optional_weight, extra_slot < EXTRA)


def propose_decode_routes(
    logits, ids, weights, real_tokens, first_token, extra, scale, bias, logit_bias
):
    """Extend ordinary sigmoid top-k while preserving original route IDs and probabilities."""
    rows, experts = logits.shape
    base = ids.size(1)
    shape = (rows, base + extra)
    routes = ids.new_empty(shape)
    proposed_weights = weights.new_empty(shape)
    if rows:
        _propose[(rows,)](
            logits.contiguous(),
            bias if bias is not None else logits,
            ids.contiguous(),
            weights.contiguous(),
            real_tokens,
            routes,
            proposed_weights,
            first_token,
            experts,
            triton.next_power_of_2(experts),
            base,
            extra,
            triton.next_power_of_2(base),
            triton.next_power_of_2(extra),
            scale,
            2 if logit_bias else int(bias is not None),
        )
    return proposed_weights, routes


@triton.jit
def _count_routes(
    IDS,
    VALID,
    COUNTS,
    PROPOSALS,
    ROWS: tl.constexpr,
    WIDTH: tl.constexpr,
    BASE: tl.constexpr,
    EXPERTS: tl.constexpr,
    BINS: tl.constexpr,
    PAD_WIDTH: tl.constexpr,
    GROUP: tl.constexpr,
):
    group = tl.program_id(0)
    # The prefix pass masks these groups using the same device-side count.
    if group * GROUP >= tl.load(VALID):
        return
    pos = tl.arange(0, GROUP * PAD_WIDTH)
    row = group * GROUP + pos // PAD_WIDTH
    slot = pos % PAD_WIDTH
    live = (row < ROWS) & (row < tl.load(VALID)) & (slot < WIDTH)
    expert = tl.load(IDS + row * WIDTH + slot, live, other=-1).to(tl.int32)
    valid = live & (expert >= 0) & (expert < EXPERTS)
    mandatory = _active_histogram(expert, valid & (slot < BASE), BINS)
    proposed = _active_histogram(expert, valid & (slot >= BASE), BINS)
    index = tl.arange(0, BINS)
    tl.store(COUNTS + group * EXPERTS + index, mandatory, index < EXPERTS)
    tl.store(PROPOSALS + group * EXPERTS + index, proposed, index < EXPERTS)


@triton.jit
def _tile_for_token_hint(hint, row_tiles: tl.constexpr):
    tile = tl.full(hint.shape, row_tiles[-1][1], tl.int32)
    for i in tl.static_range(len(row_tiles) - 2, -1, -1):
        tile = tl.where(hint <= row_tiles[i][0], row_tiles[i][1], tile)
    return tile


@triton.jit
def _remaining_rows(
    COUNTS,
    PROPOSALS,
    VALID,
    GROUP: tl.constexpr,
    ROOM,
    TOTAL,
    RANK_COUNTS,
    OWNERS,
    RANKS: tl.constexpr,
    RANK_PAD: tl.constexpr,
    LOCAL_EXPERTS: tl.constexpr,
    ROW_TILES: tl.constexpr,
    GROUPS: tl.constexpr,
    PAD: tl.constexpr,
    EXPERTS: tl.constexpr,
    TILE: tl.constexpr,
):
    expert = tl.program_id(0)
    group = tl.arange(0, PAD)
    live_groups = tl.minimum(GROUPS, tl.cdiv(tl.load(VALID), GROUP))
    offset = group * EXPERTS + expert
    baseline = tl.sum(tl.load(COUNTS + offset, group < live_groups, other=0))
    if RANKS:
        rank = tl.arange(0, RANK_PAD)
        hint = tl.load(RANK_COUNTS + rank, rank < RANKS, other=0) * RANKS
        owner = tl.load(OWNERS + rank, rank < RANKS, other=-1)
        tile = _tile_for_token_hint(hint, ROW_TILES)
        # All ranks must agree on the gates. Every TP replica of the expert must
        # fit the added rows in its own baseline tiles, including at unequal loads.
        spare = tl.min(
            tl.where(owner == expert // LOCAL_EXPERTS, (tile - baseline % tile) % tile, 2147483647)
        )
    else:
        spare = (TILE - baseline % TILE) % TILE
    proposals = tl.load(PROPOSALS + offset, group < live_groups, other=0)
    if TOTAL is not None:
        tl.store(TOTAL + expert, baseline + tl.minimum(spare, tl.sum(proposals, 0)))
    earlier = tl.cumsum(proposals) - proposals
    tl.store(ROOM + offset, tl.maximum(spare - earlier, 0), group < live_groups)


@triton.jit
def _max_position(left, right):
    return tl.maximum(left, right)


@triton.jit
def _admit(
    IDS,
    WEIGHTS,
    VALID,
    ROOM,
    OUT_IDS,
    OUT_WEIGHTS,
    SORTED_IDS,
    COUNTERS,
    LOCAL_START,
    RANK_COUNTS,
    OWNERS,
    RANKS: tl.constexpr,
    LOCAL_EXPERTS: tl.constexpr,
    ROW_TILES: tl.constexpr,
    TILE: tl.constexpr,
    BINS: tl.constexpr,
    ROWS: tl.constexpr,
    WIDTH: tl.constexpr,
    BASE: tl.constexpr,
    EXPERTS: tl.constexpr,
    EXTRA_PAD: tl.constexpr,
    WIDTH_PAD: tl.constexpr,
    GROUP: tl.constexpr,
):
    group = tl.program_id(0)
    if group * GROUP >= tl.load(VALID):
        lanes = tl.arange(0, GROUP * WIDTH_PAD)
        token = group * GROUP + lanes // WIDTH_PAD
        rank = lanes % WIDTH_PAD
        addr = token * WIDTH + rank
        mask = (token < ROWS) & (rank < WIDTH)
        tl.store(OUT_IDS + addr, -1, mask)
        tl.store(OUT_WEIGHTS + addr, 0.0, mask)
        return
    pos = tl.arange(0, GROUP * EXTRA_PAD)
    row = group * GROUP + pos // EXTRA_PAD
    slot = BASE + pos % EXTRA_PAD
    live = (row < ROWS) & (row < tl.load(VALID)) & (slot < WIDTH)
    ids = tl.load(IDS + row * WIDTH + slot, live, other=-1).to(tl.int32)
    expert = tl.where((ids >= 0) & (ids < EXPERTS), ids, EXPERTS)
    span: tl.constexpr = GROUP * EXTRA_PAD
    # Sorting (expert, original position) makes oversubscribed rows first-come,
    # even across groups, without atomic races or data-dependent output shapes.
    ordered = tl.sort(expert * span + pos)
    expert = ordered // span
    previous = tl.gather(expert, tl.maximum(pos - 1, 0), 0)
    first = tl.associative_scan(
        tl.where((pos == 0) | (expert != previous), pos, 0), 0, _max_position
    )
    if ROOM is None:
        # The entire dispatch fits in this CTA. Count primary assignments locally
        # and apply each candidate expert's capacity before writing the output.
        lanes = tl.arange(0, GROUP * WIDTH_PAD)
        token = lanes // WIDTH_PAD
        lane = lanes % WIDTH_PAD
        mask = (token < ROWS) & (token < tl.load(VALID)) & (lane < BASE)
        route = tl.load(IDS + token * WIDTH + lane, mask, other=0).to(tl.int32)
        counts = _active_histogram(route, mask & (route >= 0) & (route < EXPERTS), BINS)
        primary = tl.gather(counts, tl.minimum(expert, BINS - 1), 0)
        if RANKS:
            available = tl.full((span,), 2147483647, tl.int32)
            for r in tl.static_range(RANKS):
                owner = tl.load(OWNERS + r)
                hint = tl.load(RANK_COUNTS + r) * RANKS
                tile = _tile_for_token_hint(hint, ROW_TILES)
                room = (tile - primary % tile) % tile
                available = tl.where(
                    expert // LOCAL_EXPERTS == owner, tl.minimum(available, room), available
                )
        else:
            available = (TILE - primary % TILE) % TILE
        available = tl.where(expert < EXPERTS, available, 0)
    else:
        available = tl.load(ROOM + group * EXPERTS + expert, expert < EXPERTS, other=0)
    keep = (pos - first) < available
    # Restore token/slot order, then gather the optional mask for each output slot.
    flags = tl.sort((ordered % span) * 2 + keep.to(tl.int32)) % 2
    lanes = tl.arange(0, GROUP * WIDTH_PAD)
    token = group * GROUP + lanes // WIDTH_PAD
    rank = lanes % WIDTH_PAD
    addr = token * WIDTH + rank
    mask = (token < ROWS) & (rank < WIDTH)
    active = mask & (token < tl.load(VALID))
    route = tl.load(IDS + addr, active, other=-1)
    weight = tl.load(WEIGHTS + addr, active, other=0.0)
    optional = tl.gather(
        flags,
        (lanes // WIDTH_PAD) * EXTRA_PAD + tl.minimum(tl.maximum(rank - BASE, 0), EXTRA_PAD - 1),
        0,
    )
    accepted = (route >= 0) & ((rank < BASE) | (optional != 0))
    if SORTED_IDS is not None:
        lid = (route - LOCAL_START).to(tl.int32)
        local = accepted & (lid >= 0) & (lid < LOCAL_EXPERTS)
        position = tl.atomic_add(COUNTERS + lid, 1, mask=local, sem="relaxed")
        tl.store(SORTED_IDS + position, addr, mask=local)
    base_weight = tl.where((route >= 0) & (rank < BASE), weight, 0.0)
    added_weight = tl.where(accepted & (rank >= BASE), weight, 0.0)
    base_mass = tl.sum(tl.reshape(base_weight, (GROUP, WIDTH_PAD)), 1)
    extra_mass = tl.sum(tl.reshape(added_weight, (GROUP, WIDTH_PAD)), 1)
    scale = tl.where(extra_mass > 0, base_mass / tl.maximum(base_mass + extra_mass, 1.0e-20), 1.0)
    normalized = tl.reshape(
        tl.reshape(base_weight + added_weight, (GROUP, WIDTH_PAD)) * scale[:, None],
        (GROUP * WIDTH_PAD,),
    )
    tl.store(OUT_IDS + addr, tl.where(accepted, route, -1), mask)
    tl.store(OUT_WEIGHTS + addr, normalized, mask)


@triton.jit
def _expert_layout(
    TOTAL,
    COUNTERS,
    SORTED_IDS,
    EXPERT_IDS,
    PADDED,
    LOCAL_START,
    LOCAL: tl.constexpr,
    PAD: tl.constexpr,
    TILE: tl.constexpr,
    SENTINEL: tl.constexpr,
):
    # Every CTA scans the local count vector. It owns the offsets, tile IDs and
    # padding of one expert. Admission subsequently fills every real row.
    expert = tl.program_id(0)
    bins = tl.arange(0, PAD)
    counts = tl.load(TOTAL + LOCAL_START + bins, bins < LOCAL, other=0)
    padded = tl.cdiv(counts, TILE) * TILE
    first = tl.sum(tl.where(bins < expert, padded, 0), 0)
    count = tl.load(TOTAL + LOCAL_START + expert)
    blocks = tl.cdiv(count, TILE)
    tl.store(COUNTERS + expert, first)
    if expert == LOCAL - 1:
        tl.store(PADDED, first + blocks * TILE)
    lane = tl.arange(0, TILE)
    tl.store(SORTED_IDS + first + count + lane, SENTINEL, count + lane < blocks * TILE)
    for b in range(0, blocks, 32):
        j = b + tl.arange(0, 32)
        tl.store(EXPERT_IDS + first // TILE + j, expert, j < blocks)


def admit_decode_routes(
    ids,
    weights,
    base_topk,
    num_experts,
    row_tile,
    valid_tokens,
    *,
    nvls_metadata=None,
    num_local_experts=None,
    row_tiles=(),
    alignment_tables=None,
    local_expert_start=0,
):
    """Cap optional routes using the full dispatched batch and the baseline GEMM row tile.

    When alignment_tables is supplied, fill the local grouped GEMM's indirection
    tables as part of the same admission pass. The per-token route order is preserved.
    """
    rows, width = ids.shape
    num_local_experts = num_local_experts or num_experts
    assert 0 < base_topk < width <= num_experts and row_tile > 0
    assert ids.is_contiguous() and weights.is_contiguous() and weights.shape == ids.shape
    group = 32
    groups = triton.cdiv(rows, group)
    out_ids = torch.empty_like(ids)
    out_weights = torch.empty_like(weights)
    if not rows:
        if alignment_tables is not None:
            alignment_tables[2].zero_()
        return out_ids, out_weights
    rank_counts, owners = nvls_metadata if nvls_metadata is not None else (None, None)
    ranks = owners.numel() if owners is not None else 0
    # Use the captured buffer size. A rank-local live-token estimate can miss remote rows.
    single_group = groups == 1 and ranks <= 4 and width <= 16 and num_experts <= 512
    total = counters = sorted_ids = None
    if alignment_tables is not None:
        sorted_ids, expert_ids, padded = alignment_tables
        total = torch.empty(num_experts, dtype=torch.int32, device=ids.device)
        counters = torch.empty(num_local_experts, dtype=torch.int32, device=ids.device)
    room = None
    if alignment_tables is not None or not single_group:
        counts = torch.empty((groups, num_experts), device=ids.device, dtype=torch.int32)
        proposals = torch.empty_like(counts)
        room = torch.empty_like(counts)
        _count_routes[(groups,)](
            ids,
            valid_tokens,
            counts,
            proposals,
            rows,
            width,
            base_topk,
            num_experts,
            triton.next_power_of_2(num_experts),
            triton.next_power_of_2(width),
            group,
        )
        _remaining_rows[(num_experts,)](
            counts,
            proposals,
            valid_tokens,
            group,
            room,
            total,
            rank_counts,
            owners,
            ranks,
            triton.next_power_of_2(max(ranks, 1)),
            num_local_experts,
            row_tiles,
            groups,
            triton.next_power_of_2(groups),
            num_experts,
            row_tile,
        )
    if alignment_tables is not None:
        _expert_layout[(num_local_experts,)](
            total,
            counters,
            sorted_ids,
            expert_ids,
            padded,
            local_expert_start,
            num_local_experts,
            triton.next_power_of_2(num_local_experts),
            row_tile,
            rows * width,
        )
    _admit[(groups,)](
        ids,
        weights,
        valid_tokens,
        room,
        out_ids,
        out_weights,
        sorted_ids,
        counters,
        local_expert_start,
        rank_counts,
        owners,
        ranks,
        num_local_experts,
        row_tiles,
        row_tile,
        triton.next_power_of_2(num_experts),
        rows,
        width,
        base_topk,
        num_experts,
        triton.next_power_of_2(width - base_topk),
        triton.next_power_of_2(width),
        group,
    )
    return out_ids, out_weights
