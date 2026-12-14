# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Separate candidate-block granularity from native 64-token Indexer pages.

LightOp b2f8c9d fixed-prefill ABI: page64, stride4352, candidate block8.
Request-relative lengths preserve the native candidate-count contract.
Only active bank/page ranges are packed. SGLang request-local row pairs bound
metadata construction; no shape-dependent provider switching is used.
"""

import triton
import triton.language as tl


@triton.jit
def _pack_pages(K, SF, Out, Lower, Upper, N: tl.constexpr, NP: tl.constexpr,
                KS: tl.constexpr, STEP: tl.constexpr, BLOCK: tl.constexpr):
    page = tl.program_id(0).to(tl.int64)
    bank = tl.program_id(1).to(tl.int64)
    if (page >= tl.load(Lower + bank)) & (page < tl.load(Upper + bank)):
        x = tl.arange(0, BLOCK)
        payload = x < 4096
        slot = tl.where(payload, x // 64, (x - 4096) // 4)
        col = tl.where(payload, x % 64, (x - 4096) % 4)
        token = page * 64 + slot + bank * STEP
        valid = (x < 4352) & (token < N)
        data = tl.load(K + token * KS + col, valid & payload, other=0)
        scale = tl.load(SF + token * 4 + col, valid & ~payload, other=127)
        tl.store(Out + (bank * NP + page) * 4352 + x,
                 tl.where(payload, data, scale), x < 4352)


@triton.jit
def _request_starts(KS, Starts, N: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    current = tl.load(KS + row, row < N, other=-1)
    previous = tl.load(KS + row - 1, (row > 0) & (row < N), other=-2)
    tl.store(Starts + row, tl.where((row == 0) | (current != previous), row, 0), row < N)


@triton.jit
def _active_ranges(KS, KE, Lower, Upper, N: tl.constexpr,
                   STEP: tl.constexpr, BLOCK_KV: tl.constexpr,
                   UNALIGNED: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    ks = tl.load(KS + row, row < N, other=0)
    ke = tl.load(KE + row, row < N, other=0)
    start = ks if UNALIGNED else (ks // BLOCK_KV) * BLOCK_KV
    bank = (start % 64) // STEP
    valid = (row < N) & (ke > start)
    tl.atomic_min(Lower + bank, start // 64, valid, sem="relaxed")
    tl.atomic_max(Upper + bank, (ke - bank * STEP + 63) // 64, valid, sem="relaxed")
