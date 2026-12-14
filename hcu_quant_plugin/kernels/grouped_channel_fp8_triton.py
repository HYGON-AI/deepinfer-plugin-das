# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""FP8 row-scaled weights with the existing block-FP8 activation contract.

    Products accumulate in FP32; the non-power-of-two weight scale is applied
    after the dot product, avoiding an intermediate BF16 weight-rounding step.
    This initial backend uses BF16 dot and is not a native FP8 GEMM claim.
"""

import torch
import triton
import triton.language as tl

from hcu_adapter.kernels.grouped_gemm_triton import _e4m3, _ue8m0, group_ranges


@triton.jit
def _channel_kernel(A, AS, B, BS, D, C, GROUP, START, END, M, N, K,
                    sam: tl.constexpr, sak: tl.constexpr, sasm: tl.constexpr, sask: tl.constexpr,
                    sbg: tl.constexpr, sbn: tl.constexpr, sbk: tl.constexpr,
                    sbsg: tl.constexpr, sbsn: tl.constexpr, sdm: tl.constexpr, sdn: tl.constexpr,
                    scm: tl.constexpr, scn: tl.constexpr, DENSE: tl.constexpr, ADD_C: tl.constexpr,
                    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    g = tl.program_id(0)
    if DENSE:
        start, end = 0, M
    else:
        start, end = tl.load(START + g), tl.load(END + g)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    kk = tl.arange(0, BK)
    col_ok = cols < N
    scale_b = tl.load(BS + g * sbsg + cols * sbsn, mask=col_ok, other=0)
    for m0 in range(start, end, BM):
        rows = m0 + tl.arange(0, BM)
        row_ok = rows < end
        acc = tl.zeros((BM, BN), tl.float32)
        for k0 in range(0, K, BK):
            valid_k = k0 + kk < K
            ar = tl.load(A + rows[:, None].to(tl.int64) * sam + (k0 + kk)[None, :] * sak,
                         mask=row_ok[:, None] & valid_k[None, :], other=0).to(tl.int32)
            word = tl.load(AS + rows * sasm + (k0 // BK) * sask, mask=row_ok, other=0)
            scale_a = _ue8m0((word[:, None] >> ((kk // 32) * 8)[None, :]) & 255)
            a = (_e4m3(ar) * scale_a).to(tl.bfloat16)
            br = tl.load(B + g.to(tl.int64) * sbg + cols[:, None].to(tl.int64) * sbn
                         + (k0 + kk)[None, :] * sbk,
                         mask=col_ok[:, None] & valid_k[None, :], other=0).to(tl.int32)
            acc += tl.dot(a, tl.trans(_e4m3(br).to(tl.bfloat16)))
        acc *= scale_b[None, :]
        keep = row_ok
        if not DENSE:
            keep = keep & (tl.load(GROUP + rows, mask=row_ok, other=-1) == g)
        if ADD_C:
            acc += tl.load(C + rows[:, None].to(tl.int64) * scm + cols[None, :] * scn,
                           mask=keep[:, None] & col_ok[None, :], other=0).to(tl.float32)
        tl.store(D + rows[:, None].to(tl.int64) * sdm + cols[None, :] * sdn,
                 acc.to(D.dtype.element_ty), mask=keep[:, None] & col_ok[None, :])


def channel_gemm(a, weight, scale, output, *, layout=None, accumulator=None):
    """Dense or aligned-PSUM grouped GEMM; graph-safe, zero padded output rows."""
    ax, sf = a
    dense = weight.ndim == 2
    w = weight.unsqueeze(0) if dense else weight
    ws = scale.unsqueeze(0) if dense else scale
    m, k = ax.shape
    groups, n, wk = w.shape
    if (ax.dtype != torch.float8_e4m3fn or sf.dtype != torch.int32
            or w.dtype != torch.float8_e4m3fn or ws.dtype != torch.float32
            or wk != k or k % 128 or ws.shape != (groups, n, 1)
            or output.shape != (m, n) or output.dtype not in (torch.bfloat16, torch.float32)
            or ax.device != w.device or ax.device != output.device or ax.device != sf.device
            or ax.device != ws.device or sf.shape != (m, k // 128)):
        raise ValueError('Unsupported channel-FP8 GEMM shape, dtype or scale layout')
    if m == 0:
        return
    if dense:
        row_group = start = end = output  # Not read in the dense specialization.
    else:
        if layout is None or accumulator is not None:
            raise ValueError('Grouped GEMM requires PSUM layout and no accumulator')
        row_group, start, end = group_ranges(layout, m, groups, True, 128)
        output.zero_()
    c = output if accumulator is None else accumulator
    if c.shape != output.shape or c.device != output.device:
        raise ValueError('Accumulator must match the output shape and device')
    _channel_kernel[(groups, triton.cdiv(n, 64))](
        ax.view(torch.uint8), sf, w.view(torch.uint8), ws, output, c, row_group, start, end, m, n, k,
        *ax.stride(), *sf.stride(), *w.stride(), ws.stride(0), ws.stride(1),
        *output.stride(), *c.stride(), DENSE=dense, ADD_C=accumulator is not None,
        BM=32, BN=64, BK=128, num_warps=8)
