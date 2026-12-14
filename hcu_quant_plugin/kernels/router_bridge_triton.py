# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Match SGLang HCU router GEMM rounding and fuse routing metadata."""

import triton
import triton.language as tl


@triton.jit
def _map(S, W, SI, WI, Image, Mask, Map, Count, I, O, Unmapped,
         N: tl.constexpr, K: tl.constexpr, RANK: tl.constexpr,
         HAS_MASK: tl.constexpr, HAS_MAP: tl.constexpr, HAS_UNMAPPED: tl.constexpr,
         HAS_IMAGE: tl.constexpr, IM: tl.constexpr,
         S0: tl.constexpr, S1: tl.constexpr, W0: tl.constexpr, W1: tl.constexpr,
         M0: tl.constexpr, M1: tl.constexpr, CS: tl.constexpr, MS: tl.constexpr,
         I0: tl.constexpr, I1: tl.constexpr, O0: tl.constexpr, O1: tl.constexpr,
         U0: tl.constexpr, U1: tl.constexpr, BLOCK: tl.constexpr):
    off = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    row, col = off // K, off % K
    valid = row < N
    selected = tl.load(S + row * S0 + col * S1, valid, other=0).to(tl.int64)
    weight = tl.load(W + row * W0 + col * W1, valid, other=0)
    if HAS_IMAGE:
        image = tl.load(Image + row * IM, valid, other=0)
        image_selected = tl.load(SI + row * S0 + col * S1, valid, other=0).to(tl.int64)
        image_weight = tl.load(WI + row * W0 + col * W1, valid, other=0)
        selected = tl.where(image, image_selected, selected)
        weight = tl.where(image, image_weight, weight)
    active = tl.full((BLOCK,), True, tl.int1)
    if HAS_MASK:
        active = tl.load(Mask + row * MS, valid, other=0)
    if HAS_UNMAPPED:
        tl.store(Unmapped + row * U0 + col * U1, tl.where(active, selected, -1), valid)
    if HAS_MAP:
        logical = tl.maximum(selected, 0)
        count = tl.load(Count + logical * CS, valid, other=1).to(tl.int64)
        replica = (RANK + row * 23333) % count
        selected = tl.load(Map + logical * M0 + replica * M1, valid, other=0).to(tl.int64)
    tl.store(I + row * I0 + col * I1, tl.where(active, selected, -1), valid)
    tl.store(O + row * O0 + col * O1, tl.where(active, weight, 0.), valid)
