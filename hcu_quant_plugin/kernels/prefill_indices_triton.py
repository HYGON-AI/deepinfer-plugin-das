# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["BASE", "TOTAL"])
def _combine(CA, SWA, Positions, Out, Lengths, CS: tl.constexpr, SS: tl.constexpr,
             PS: tl.constexpr, OS: tl.constexpr, C: tl.constexpr, W: tl.constexpr,
             RATIO: tl.constexpr, BASE, TOTAL, BC: tl.constexpr, BW: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    window = tl.arange(0, BW)
    swa = tl.load(SWA + row * SS + window, window < W, other=-1)
    swa_count = tl.sum(((window < W) & (swa >= 0) & (swa < BASE)).to(tl.int32), 0)
    position = tl.load(Positions + row * PS)
    ca_count = tl.minimum(tl.maximum((position + 1) // RATIO, 0), C)
    ca_count = tl.where(swa_count > 0, ca_count, 0)
    col = tl.arange(0, BC)
    ca = tl.load(CA + row * CS + col, col < ca_count, other=-1).to(tl.int64)
    ca = tl.where((ca >= 0) & (ca < TOTAL - BASE), ca + BASE, -1)
    offset = col - ca_count
    in_swa = (offset >= 0) & (offset < swa_count)
    swa = tl.load(SWA + row * SS + offset, in_swa, other=-1)
    value = tl.where(col < ca_count, ca, swa)
    tl.store(Out + row * OS + col, value, col < OS)
    tl.store(Lengths + row, ca_count + swa_count)


def combine(ca, swa, positions, ratio, base, total):
    if (ca.ndim != 2 or swa.ndim != 2 or ca.shape[0] != swa.shape[0]
            or positions.shape != (ca.shape[0],) or ratio not in (1, 2)
            or ca.dtype != torch.int32 or swa.dtype != torch.int32
            or ca.stride(-1) != 1 or swa.stride(-1) != 1
            or not ca.is_cuda or ca.device != swa.device or ca.device != positions.device):
        raise ValueError('Expected C1/C2 int32 prefill indices and per-query positions')
    n, width = ca.shape[0], triton.cdiv(ca.shape[1] + swa.shape[1], 128) * 128
    out = torch.empty((n, width), dtype=torch.int32, device=ca.device)
    lengths = torch.empty((n,), dtype=torch.int32, device=ca.device)
    if n:
        _combine[(n,)](ca, swa, positions, out, lengths, ca.stride(0), swa.stride(0),
                      positions.stride(0), width, ca.shape[1], swa.shape[1], ratio,
                      base, total, triton.next_power_of_2(width),
                      triton.next_power_of_2(swa.shape[1]), num_warps=4)
    return out, lengths
