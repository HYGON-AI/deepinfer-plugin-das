# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Native DTK channel-FP8 GEMMs consuming unquantized activation tensors."""

import triton
import triton.language as tl


@triton.jit
def _token_quant(X, Q, S, K: tl.constexpr, sxm: tl.constexpr,
                 sxk: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    x = tl.load(X + row.to(tl.int64) * sxm + col * sxk, col < K, other=0)
    value = x.to(tl.float32)
    value = tl.where(col < K, value, 0.)
    amax = tl.maximum(tl.max(tl.abs(value), 0), 1.e-12)
    scale = amax / 448.
    z = tl.minimum(tl.abs(value / scale), 448.)
    # Software E4M3 FN RNE avoids depending on gfx938's FNUZ cast semantics.
    bits = z.to(tl.int32, bitcast=True)
    exp = ((bits >> 23) & 255) - 127
    units = z * tl.exp2(3. - tl.maximum(exp, -6).to(tl.float32))
    lower = tl.floor(units)
    fraction = units - lower
    rounded = lower.to(tl.int32) + ((fraction > .5) | ((fraction == .5) & ((lower.to(tl.int32) & 1) != 0))).to(tl.int32)
    code = tl.where(exp >= -6, (exp + 6) * 8, 0) + rounded
    sign = (value.to(tl.int32, bitcast=True) >> 24) & 128
    tl.store(Q + row.to(tl.int64) * K + col, (code | sign).to(tl.uint8), col < K)
    tl.store(S + row, scale)


@triton.jit
def _finish(X, C, D, M: tl.constexpr, N: tl.constexpr,
            scm: tl.constexpr, scn: tl.constexpr, sdm: tl.constexpr,
            sdn: tl.constexpr, ADD: tl.constexpr,
            BLOCK: tl.constexpr):
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row, col = offset // N, offset % N
    valid = row < M
    value = tl.load(X + offset, valid, other=0)
    if ADD:
        value += tl.load(C + row * scm + col * scn, valid, other=0).to(tl.float32)
    tl.store(D + row * sdm + col * sdn, value, row < M)
