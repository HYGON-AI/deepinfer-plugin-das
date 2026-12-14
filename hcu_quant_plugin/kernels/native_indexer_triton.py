# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""SGLang paged sparse scoring directly against the persistent Indexer cache."""

import triton
import triton.language as tl


@triton.jit
def _prefill_table(Seg, KS, KE, Table, ROWS: tl.constexpr, COLS: tl.constexpr,
                   NS: tl.constexpr, S: tl.constexpr, PS: tl.constexpr,
                   PITCH: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * B + tl.arange(0, B)
    start = tl.load(KS + row)
    end = tl.load(KE + row)
    position = start + col * 64
    valid = (col < COLS) & (position < end)
    low = tl.full((B,), 0, tl.int32)
    high = tl.full((B,), NS, tl.int32)
    while tl.sum((low < high).to(tl.int32), 0) > 0:
        mid = (low + high) // 2
        dest = tl.load(Seg + mid * 4 + 3, mid < NS, other=2147483647)
        advance = dest <= position
        active = low < high
        low = tl.where(active & advance, mid + 1, low)
        high = tl.where(active & ~advance, mid, high)
    segment = tl.maximum(low - 1, 0)
    block = tl.load(Seg + segment * 4).to(tl.int64)
    begin = tl.load(Seg + segment * 4 + 1)
    dest = tl.load(Seg + segment * 4 + 3)
    token = begin + position - dest
    page = (block * PS + (token // 64).to(tl.int64) * 4352) // PITCH
    tl.store(Table + row * COLS + col, tl.where(valid, page, 0), col < COLS)


@triton.jit
def _candidate_table(Blocks, Pages, Out, K: tl.constexpr, BS: tl.constexpr,
                     TS: tl.constexpr, CAND: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * B + tl.arange(0, B)
    block = tl.load(Blocks + row * BS + col, col < K, other=-1)
    slot = block.to(tl.int64) * CAND
    page = tl.load(Pages + row * TS + slot // 64, (col < K) & (block >= 0), other=0).to(tl.int64)
    physical = (page * 64 + slot % 64) // CAND
    tl.store(Out + row * K + col, tl.where(block >= 0, physical, 0), col < K)
