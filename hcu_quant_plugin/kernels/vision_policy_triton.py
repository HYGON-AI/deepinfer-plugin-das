# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import torch
import triton
import triton.language as tl


@triton.jit
def _rotary(Q, K, Cache, N: tl.constexpr, H: tl.constexpr, D: tl.constexpr,
            QS: tl.constexpr, QH: tl.constexpr, KS: tl.constexpr,
            KH: tl.constexpr, CS: tl.constexpr, HAS_K: tl.constexpr,
            BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    half = D // 2
    row = i // (H * half)
    head = i // half % H
    col = i % half
    mask = row < N
    cos = tl.load(Cache + row * CS + col, mask, 0)
    sin = tl.load(Cache + row * CS + col + half, mask, 0)
    qa = Q + row * QS + head * QH + col
    x = tl.load(qa, mask, 0).to(tl.float32)
    y = tl.load(qa + half, mask, 0).to(tl.float32)
    tl.store(qa, x * cos - y * sin, mask)
    tl.store(qa + half, y * cos + x * sin, mask)
    if HAS_K:
        ka = K + row * KS + head * KH + col
        x = tl.load(ka, mask, 0).to(tl.float32)
        y = tl.load(ka + half, mask, 0).to(tl.float32)
        tl.store(ka, x * cos - y * sin, mask)
        tl.store(ka + half, y * cos + x * sin, mask)


def rotary(q, cache, k=None, interleaved=False):
    from hcu_quant_plugin.kernels import vision_policy_emu as fallback
    supported = (not interleaved and q.is_cuda and q.dtype == torch.bfloat16
                 and q.ndim == 3 and q.stride(-1) == 1 and q.shape[-1] % 2 == 0
                 and q.stride(1) >= q.shape[2]
                 and q.stride(0) >= q.shape[1] * q.stride(1)
                 and cache.device == q.device and cache.dtype == torch.float32
                 and cache.shape == (q.shape[0], q.shape[-1]) and cache.stride(-1) == 1
                 and cache.stride(0) >= cache.shape[1]
                 and (k is None or (k.shape == q.shape and k.dtype == q.dtype
                                    and k.device == q.device and k.stride(-1) == 1
                                    and k.stride(1) >= k.shape[2]
                                    and k.stride(0) >= k.shape[1] * k.stride(1))))
    if not supported:
        return fallback.rotary(q, cache, k, interleaved)
    if q.numel() == 0:
        return
    _rotary[(triton.cdiv(q.numel() // 2, 256),)](
        q, q if k is None else k, cache, *q.shape, q.stride(0), q.stride(1),
        0 if k is None else k.stride(0), 0 if k is None else k.stride(1),
        cache.stride(0), k is not None, 256, enable_fp_fusion=False)
