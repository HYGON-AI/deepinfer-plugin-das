# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Round-robin CP metadata, computed once into the caller-owned buffers.

No cross-batch cache: every invocation reads current sequence lengths and
rewrites every output, including padding. Graph addresses remain caller-owned.
"""
import triton
import triton.language as tl


@triton.jit
def _segment(Cu, Index, NS: tl.constexpr, STEPS: tl.constexpr):
    lo = tl.full(Index.shape, 0, tl.int32)
    hi = tl.full(Index.shape, NS, tl.int32)
    for _ in range(STEPS):
        mid = (lo + hi) // 2
        end = tl.load(Cu + tl.minimum(mid + 1, NS))
        advance = (mid < NS) & (end <= Index)
        lo = tl.where(advance, mid + 1, lo)
        hi = tl.where(advance, hi, mid)
    return tl.minimum(lo, NS - 1)


@triton.jit
def _prefixes(Q, K, P, NS: tl.constexpr, CP: tl.constexpr,
              RATIOS: tl.constexpr, BN: tl.constexpr):
    s = tl.arange(0, BN)
    q = tl.load(Q + s + 1, s < NS, other=0) - tl.load(Q + s, s < NS, other=0)
    k = tl.load(K + s + 1, s < NS, other=0) - tl.load(K + s, s < NS, other=0)
    for r in tl.static_range(len(RATIOS)):
        sizes = tl.where(s < NS, tl.maximum(k // RATIOS[r], 1), 0)
        tl.store(P + r * (NS + 1) + s + 1, tl.cumsum(sizes), s < NS)
        tl.store(P + r * (NS + 1), 0)
    sizes = tl.where(s < NS, 2 * ((q + 2 * CP - 1) // (2 * CP)), 0)
    tl.store(P + len(RATIOS) * (NS + 1) + s + 1, tl.cumsum(sizes), s < NS)
    tl.store(P + len(RATIOS) * (NS + 1), 0)


@triton.jit
def _reverse(Q, P, Out, N: tl.constexpr, NS: tl.constexpr,
             CP: tl.constexpr, ROW: tl.constexpr, B: tl.constexpr, STEPS: tl.constexpr):
    x = tl.program_id(0) * B + tl.arange(0, B)
    s = _segment(Q, x, NS, STEPS)
    local = x - tl.load(Q + s)
    prefix = P + ROW * (NS + 1)
    value = local % CP * tl.load(prefix + NS) + tl.load(prefix + s) + local // CP
    tl.store(Out + x, value, x < N)


@triton.jit
def _indices(Q, K, P, Out, KS, KE, N: tl.constexpr, NS: tl.constexpr,
             CP: tl.constexpr, RANK: tl.constexpr, RATIOS: tl.constexpr,
             KS0: tl.constexpr, KE0: tl.constexpr, B: tl.constexpr, STEPS: tl.constexpr):
    x = tl.program_id(0) * B + tl.arange(0, B)
    prefix = P + len(RATIOS) * (NS + 1)
    s = _segment(prefix, x, NS, STEPS)
    local = (x - tl.load(prefix + s)) * CP + RANK
    q0, q1 = tl.load(Q + s), tl.load(Q + s + 1)
    k0, k1 = tl.load(K + s), tl.load(K + s + 1)
    valid = local < q1 - q0
    tl.store(Out + x, tl.where(valid, q0 + local, -1), x < N)
    delta = tl.where(valid, k1 - k0 - (q1 - q0) + local + 1, 0)
    for r in tl.static_range(len(RATIOS)):
        start = tl.load(P + r * (NS + 1) + s)
        tl.store(KS + r * KS0 + x, start, x < N)
        tl.store(KE + r * KE0 + x, start + delta // RATIOS[r], x < N)


@triton.jit
def _boundary_prefix(Q, C, P, NS: tl.constexpr, CP: tl.constexpr, BN: tl.constexpr):
    s = tl.arange(0, BN)
    size = tl.load(Q + s + 1, s < NS, other=0) - tl.load(Q + s, s < NS, other=0)
    keep = tl.load(C + s + 1, s < NS, other=0) - tl.load(C + s, s < NS, other=0)
    clip = size - keep
    for r in tl.static_range(CP):
        first = clip + ((r - clip) % CP + CP) % CP
        counts = tl.where(s < NS, tl.maximum((size - first + CP - 1) // CP, 0), 0)
        tl.store(P + r * (NS + 1) + s + 1, tl.cumsum(counts), s < NS)
        tl.store(P + r * (NS + 1), 0)
    counts = tl.where(s < NS, 2 * ((size + 2 * CP - 1) // (2 * CP)), 0)
    tl.store(P + CP * (NS + 1) + s + 1, tl.cumsum(counts), s < NS)
    tl.store(P + CP * (NS + 1), 0)


@triton.jit
def _boundary_reverse(Q, C, P, Out, N: tl.constexpr, NS: tl.constexpr,
                      CP: tl.constexpr, NC: tl.constexpr, B: tl.constexpr, STEPS: tl.constexpr):
    x = tl.program_id(0) * B + tl.arange(0, B)
    s = _segment(C, x, NS, STEPS)
    clip = tl.load(Q + s + 1) - tl.load(Q + s) - (tl.load(C + s + 1) - tl.load(C + s))
    local = clip + x - tl.load(C + s)
    owner = local % CP
    first = clip + ((owner - clip) % CP + CP) % CP
    ordinal = tl.load(P + owner * (NS + 1) + s) + (local - first) // CP
    tl.store(Out + x, owner * NC + ordinal, x < N)


@triton.jit
def _contribution(Q, C, P, Out, N: tl.constexpr, NS: tl.constexpr,
                  CP: tl.constexpr, RANK: tl.constexpr, B: tl.constexpr, STEPS: tl.constexpr):
    x = tl.program_id(0) * B + tl.arange(0, B)
    row = P + RANK * (NS + 1)
    s = _segment(row, x, NS, STEPS)
    size = tl.load(Q + s + 1) - tl.load(Q + s)
    keep = tl.load(C + s + 1) - tl.load(C + s)
    clip = size - keep
    first = clip + ((RANK - clip) % CP + CP) % CP
    local = first + (x - tl.load(row + s)) * CP
    full = tl.load(P + CP * (NS + 1) + s) + local // CP
    tl.store(Out + x, tl.where(x < tl.load(row + NS), full, -1), x < N)


def prepare(cu_q, cu_k, prefixes, reverse, index, ks, ke, rank, *, cp_size, ratios,
            layout_compress_ratio=1):
    if layout_compress_ratio != 1:
        raise ValueError('Round-robin CP metadata only supports layout_compress_ratio=1')
    ns = cu_q.numel() - 1
    if ns <= 0 or not all(x.is_contiguous() for x in (cu_q, cu_k, prefixes, reverse, index, ks, ke)):
        raise ValueError('CP metadata requires nonempty sequences and contiguous owned buffers')
    ratios = tuple(ratios)
    _prefixes[(1,)](cu_q, cu_k, prefixes, ns, cp_size, ratios, triton.next_power_of_2(ns))
    if reverse.numel():
        _reverse[(triton.cdiv(reverse.numel(), 256),)](cu_q, prefixes, reverse, reverse.numel(), ns, cp_size, len(ratios), 256, ns.bit_length())
    if index.numel():
        _indices[(triton.cdiv(index.numel(), 256),)](cu_q, cu_k, prefixes, index, ks, ke, index.numel(), ns, cp_size, rank, ratios, ks.stride(0), ke.stride(0), 256, ns.bit_length())


def boundary(cu_q, cu_k, cu_compact, prefixes, contribution, reverse, rank, *, cp_size,
             layout_compress_ratio=1):
    if layout_compress_ratio != 1:
        raise ValueError('Round-robin CP boundary only supports layout_compress_ratio=1')
    ns = cu_q.numel() - 1
    if ns <= 0 or not all(x.is_contiguous() for x in (cu_q, cu_compact, prefixes, contribution, reverse)):
        raise ValueError('CP boundary requires nonempty sequences and contiguous owned buffers')
    _boundary_prefix[(1,)](cu_q, cu_compact, prefixes, ns, cp_size, triton.next_power_of_2(ns))
    if reverse.numel():
        _boundary_reverse[(triton.cdiv(reverse.numel(), 256),)](cu_q, cu_compact, prefixes, reverse, reverse.numel(), ns, cp_size, contribution.numel(), 256, ns.bit_length())
    if contribution.numel():
        _contribution[(triton.cdiv(contribution.numel(), 256),)](cu_q, cu_compact, prefixes, contribution, contribution.numel(), ns, cp_size, rank, 256, ns.bit_length())
