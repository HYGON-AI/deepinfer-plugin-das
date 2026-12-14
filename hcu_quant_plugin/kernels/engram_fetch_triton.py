# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Byte-exact owned-row lookup; never read another shard or padded rows.

The ownership mask follows SGLang's engram_gather. Transport stays uint8 MAX
because this bridge transports serialized FP8/BF16 bytes, not BF16 arithmetic.
"""

import triton
import triton.language as tl


@triton.jit
def _owned_rows(Table, Queries, Out, ROWS: tl.constexpr, DIM: tl.constexpr,
                QUERIES: tl.constexpr, PER_RANK: tl.constexpr,
                Q_RANK_STRIDE: tl.constexpr, Q_LAYER_OFFSET: tl.constexpr,
                OWNER: tl.constexpr, BLOCK: tl.constexpr):
    off = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    row, col = off // DIM, off % DIM
    query_offset = row // PER_RANK * Q_RANK_STRIDE + Q_LAYER_OFFSET + row % PER_RANK
    idx = tl.load(Queries + query_offset, row < QUERIES, other=-1).to(tl.int64)
    local = idx - OWNER * ROWS
    value = tl.load(Table + local * DIM + col,
                    (row < QUERIES) & (local >= 0) & (local < ROWS), other=0)
    tl.store(Out + off, value, row < QUERIES)
