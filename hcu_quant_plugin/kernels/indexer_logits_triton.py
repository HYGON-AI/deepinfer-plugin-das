# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Explicit FP32 Indexer scoring policy; preserve native output before top-k."""

import triton
import triton.language as tl


@triton.jit
def _block_max(X, Length, Out, Counts, WIDTH: tl.constexpr, XS: tl.constexpr,
               BLOCK_SIZE: tl.constexpr, BLOCKS: tl.constexpr,
               STRIDE: tl.constexpr, TILE: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    block = tl.program_id(1) * TILE + tl.arange(0, TILE)
    col = block[:, None] * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)[None, :]
    length = tl.load(Length + row)
    x = tl.load(X + row * XS + col,
                (col < WIDTH) & (col < length), other=-float('inf'))
    scores = tl.max(x, 1)
    # Explicitly retain NaN propagation from torch.amax, including masked
    # padding semantics; downstream DeepSelect must still detect bad values.
    scores = tl.where(tl.sum((x != x).to(tl.int32), 1) > 0, float('nan'), scores)
    scores = tl.minimum(scores, 3.4028234663852886e38, propagate_nan=tl.PropagateNan.ALL)
    count = tl.minimum((length + BLOCK_SIZE - 1) // BLOCK_SIZE, BLOCKS)
    scores = tl.where((count > 0) & (block == count - 1), float('inf'), scores)
    tl.store(Out + row * STRIDE + block,
             tl.where(block < BLOCKS, scores, -float('inf')), block < STRIDE)
    if tl.program_id(1) == 0:
        tl.store(Counts + row, count)
