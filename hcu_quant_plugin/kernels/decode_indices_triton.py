# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import torch
import triton
import triton.language as tl


@triton.jit
def _indices(X, Length, Y, OutLength, K: tl.constexpr, XS: tl.constexpr,
             S: tl.constexpr, PS: tl.constexpr, PITCH: tl.constexpr,
             PAGE_BYTES: tl.constexpr, PAGE: tl.constexpr, CAP: tl.constexpr,
             HAS_LENGTH: tl.constexpr, REVERSE: tl.constexpr, MIN_LENGTH: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, B)
    original = tl.load(X + row * XS + col, col < K, other=-1).to(tl.int64)
    count = tl.sum(((original >= 0) & (original < CAP)).to(tl.int32), 0)
    if HAS_LENGTH:
        count = tl.minimum(count, tl.maximum(tl.load(Length + row), 0))
    if REVERSE:
        x = tl.load(X + row * XS + count - 1 - col, col < count, other=-1).to(tl.int64)
    else:
        x = original
    page = ((x // S) * PS + ((x % S) // PAGE) * PAGE_BYTES) // PITCH
    tl.store(Y + row * K + col, tl.where(col < count, page * PAGE + x % S % PAGE, -1), col < K)
    tl.store(OutLength + row, tl.maximum(count, MIN_LENGTH))


def attention_view(cache, indices, length, *, latest_first=False, min_length=0):
    from .native_pages_triton import native_view

    view, page_bytes = native_view(cache)
    result = torch.empty_like(indices, memory_format=torch.contiguous_format)
    lengths = torch.empty((indices.shape[0],), dtype=torch.int32, device=indices.device)
    if indices.numel():
        _indices[(indices.shape[0],)](
            indices, length if length is not None else lengths, result, lengths,
            indices.shape[1], indices.stride(0), cache.shape[1], cache.stride(0),
            view.stride(0), page_bytes, view.shape[1], cache.shape[0] * cache.shape[1],
            length is not None, latest_first, min_length,
            triton.next_power_of_2(indices.shape[1]), num_warps=4 if indices.shape[1] <= 1024 else 8)
    elif indices.shape[0]:
        lengths.fill_(min_length)
    return view, result.unsqueeze(1), lengths
