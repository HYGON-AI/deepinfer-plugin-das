# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""DeepGEMM Pair32 MoE with device-only PSUM128 to expert-tile256 packing.

Weights retain their logical [E,N,K] shape while their storage uses Pair32.
Unquantized activations are quantized per token, as for native Linear.
Only valid rows are copied back; original PSUM padding is zeroed.
"""

import triton
import triton.language as tl


@triton.jit
def _pack_rows(A, AS, GROUP, START, PSTART, Q, QS, INDEX, MAP,
               M: tl.constexpr, K: tl.constexpr,
               BM: tl.constexpr, BK: tl.constexpr):
    row = tl.program_id(0) * BM + tl.arange(0, BM)
    col = tl.program_id(1) * BK + tl.arange(0, BK)
    group = tl.load(GROUP + row, row < M, other=-1)
    valid = (row < M) & (group >= 0)
    safe_group = tl.maximum(group, 0)
    start = tl.load(START + safe_group)
    pstart = tl.load(PSTART + safe_group)
    destination = pstart + row - start
    value = tl.load(A + row[:, None].to(tl.int64) * K + col[None, :],
                    valid[:, None] & (col[None, :] < K), other=0)
    tl.store(Q + destination[:, None].to(tl.int64) * K + col[None, :], value,
             valid[:, None] & (col[None, :] < K))
    if tl.program_id(1) == 0:
        sf = tl.load(AS + row, valid, other=1.)
        tl.store(QS + destination, sf, valid)
        tl.store(INDEX + destination, group, valid)
        tl.store(MAP + row, tl.where(valid, destination, -1), row < M)


@triton.jit
def _unpack_rows(X, MAP, D, M: tl.constexpr, N: tl.constexpr,
                 sdm: tl.constexpr, sdn: tl.constexpr, BLOCK: tl.constexpr):
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row, col = offset // N, offset % N
    source = tl.load(MAP + row, row < M, other=-1)
    value = tl.load(X + source.to(tl.int64) * N + col,
                    (row < M) & (source >= 0), other=0.)
    tl.store(D + row.to(tl.int64) * sdm + col * sdn, value, row < M)
