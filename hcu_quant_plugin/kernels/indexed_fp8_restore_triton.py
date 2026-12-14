# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import torch
import triton
import triton.language as tl

from hcu_adapter.kernels.grouped_gemm_triton import _e4m3, _ue8m0


@triton.jit
def _restore(X, I, SF, Out, N: tl.constexpr, K: tl.constexpr,
             ROWS: tl.constexpr, XS: tl.constexpr, SM: tl.constexpr,
             SK: tl.constexpr, B: tl.constexpr):
    offset = tl.program_id(0).to(tl.int64) * B + tl.arange(0, B)
    row, col = offset // K, (offset % K).to(tl.int32)
    index = tl.load(I + row, row < N, other=-1).to(tl.int64)
    valid = (row < N) & (index >= 0) & (index < ROWS)
    code = tl.load(X + row * XS + col, valid, other=0).to(tl.int32)
    packed = tl.load(SF + index * SM + (col // 128) * SK, valid, other=0)
    exponent = (packed >> ((col // 32 % 4) * 8)) & 255
    value = tl.where(valid, _e4m3(code) * _ue8m0(exponent), 0.)
    tl.store(Out + offset, value, row < N)


def to_bf16(values, indices, scales):
    if (values.ndim != 2 or values.dtype != torch.float8_e4m3fn
            or values.shape[1] <= 0 or values.shape[1] % 128
            or values.stride(1) != 1 or not values.is_cuda
            or indices.ndim != 2 or indices.dtype not in (torch.int32, torch.int64)
            or not indices.is_contiguous() or indices.device != values.device
            or indices.numel() > values.shape[0]
            or scales.ndim != 2 or scales.dtype != torch.int32
            or scales.shape[1] != values.shape[1] // 128 or scales.device != values.device):
        raise ValueError('Expected fetched E4M3 rows, query IDs and a packed block32 scale table')
    n, k = indices.numel(), values.shape[1]
    out = torch.empty((indices.shape[0], indices.shape[1] * k), dtype=torch.bfloat16, device=values.device)
    if n:
        _restore[(triton.cdiv(n * k, 256),)](
            values.view(torch.uint8), indices, scales, out, n, k, scales.shape[0],
            values.stride(0), *scales.stride(), 256, num_warps=4)
    return out
