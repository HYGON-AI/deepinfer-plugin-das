# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Small decode state updates and zero-copy reconstruction of RoPE views.

Pair arithmetic follows HYGON-AI/sglang-das bdb08e8 c2_decode_pool.py
(Apache-2.0): libdevice exp, round-to-nearest division, unfused products.
DeepInfer's ring ownership and last-writer rule are retained.
"""

import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _store_pair_state(S, V, State, Slots, Lengths, N: tl.constexpr,
                      D: tl.constexpr, RING: tl.constexpr, SS: tl.constexpr,
                      VS: tl.constexpr, C0: tl.constexpr, C1: tl.constexpr,
                      C2: tl.constexpr, BN: tl.constexpr, BD: tl.constexpr):
    row = tl.program_id(0)
    slot = tl.load(Slots + row).to(tl.int64)
    pos = tl.load(Lengths + row).to(tl.int64) - 1
    off = (pos % RING + RING) % RING
    rows = tl.arange(0, BN)
    peers = tl.load(Slots + rows, rows < N, other=-1).to(tl.int64)
    positions = tl.load(Lengths + rows, rows < N, other=0).to(tl.int64) - 1
    positions = (positions % RING + RING) % RING
    winner = tl.max(tl.where((rows < N) & (peers == slot) & (positions == off), rows, -1), 0)
    col = tl.arange(0, BD)
    valid = (col < D) & (row == winner)
    score = tl.load(S + row * SS + col, valid, other=0.)
    value = tl.load(V + row * VS + col, valid, other=0.)
    base = State + slot * C0 + off * C1 + col
    tl.store(base, score, valid)
    tl.store(base + C2, value, valid)


@triton.jit
def _pool_pair_state(State, Slots, Lengths, Out, D: tl.constexpr,
                     RING: tl.constexpr, C0: tl.constexpr, C1: tl.constexpr,
                     C2: tl.constexpr, OS: tl.constexpr, BD: tl.constexpr):
    row = tl.program_id(0)
    slot = tl.load(Slots + row).to(tl.int64)
    pos = tl.load(Lengths + row).to(tl.int64) - 1
    odd = (pos % 2 + 2) % 2
    start = pos - odd
    p0 = (start % RING + RING) % RING
    p1 = ((start + 1) % RING + RING) % RING
    col = tl.arange(0, BD)
    base = State + slot * C0 + col
    s0 = tl.load(base + p0 * C1, col < D, other=0.)
    s1 = tl.load(base + p1 * C1, col < D, other=0.)
    v0 = tl.load(base + p0 * C1 + C2, col < D, other=0.)
    v1 = tl.load(base + p1 * C1 + C2, col < D, other=0.)
    maximum = tl.maximum(s0, s1, propagate_nan=tl.PropagateNan.ALL)
    e0, e1 = libdevice.exp(s0 - maximum), libdevice.exp(s1 - maximum)
    denominator = e0 + e1
    t0 = v0 * tl.div_rn(e0, denominator)
    t1 = v1 * tl.div_rn(e1, denominator)
    result = (t0 + 0.0) + (t1 + 0.0)
    tl.store(Out + row * OS + col, tl.where(odd == 1, result, 0.), col < D)
