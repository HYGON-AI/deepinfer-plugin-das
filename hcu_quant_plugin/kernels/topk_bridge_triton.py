# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Preserve LightOp selection, fuse its index-only validation/order bridge."""

import triton
import triton.language as tl


@triton.jit
def _scores(X, L, Y, Flags, WIDTH: tl.constexpr, XS: tl.constexpr,
            K: tl.constexpr, NT: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1)
    col = tile * BLOCK + tl.arange(0, BLOCK)
    length = tl.load(L + row)
    x = tl.load(X + row * XS + col, col < WIDTH, other=0).to(tl.float32)
    bad = tl.sum(((x != x) & (col < WIDTH) & (col < length) & (length > K)).to(tl.int32), 0)
    tl.store(Flags + row * NT + tile, (bad == 0) & (length >= 0) & (length <= WIDTH))
    tl.store(Y + row * WIDTH + col, tl.where(length <= K, 0., x), col < WIDTH)


@triton.jit
def _ordered(I, O, Offset, WIDTH: tl.constexpr, K: tl.constexpr,
             HAS_OFFSET: tl.constexpr, FILL: tl.constexpr, OS: tl.constexpr,
             BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, BLOCK)
    index = tl.load(I + row * K + col, col < K, other=-1)
    key = tl.where(index >= 0, tl.minimum(index, WIDTH - 1), WIDTH)
    key = tl.sort(key, descending=False)
    mapped = key.to(tl.int64)
    if HAS_OFFSET:
        mapped += tl.load(Offset + row).to(tl.int64)
    tl.store(O + row * OS + col, tl.where(key < WIDTH, mapped, FILL), col < K)
