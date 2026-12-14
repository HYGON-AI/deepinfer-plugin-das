# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Native SGLang pages embedded in block-owned storage; metadata-only views.

Virtual page rows can overlap, but only aligned page bases are referenced.
This represents block-major storage without duplicating or repacking payloads.
All byte arithmetic is int64, including the physical block stride.
"""

import math

import torch
import triton
import triton.language as tl


def main_page_tokens(logical_tokens):
    # Both engines allocate 256-token logical blocks. Compressed main KV has
    # 128/256 physical rows; SWA rings include rollback and retained state and
    # can span several 256-token pages. Target rings have at least 129 slots.
    if logical_tokens == 128:
        return 128
    if logical_tokens >= 129:
        return 256
    raise ValueError(f'Unexpected target cache block/ring size: {logical_tokens}')


def native_view(cache):
    width = cache.shape[-1]
    if width not in (584, 68):
        raise ValueError('Unsupported native cache record width')
    page_tokens = main_page_tokens(cache.shape[1]) if width == 584 else 64
    page_bytes = triton.cdiv(page_tokens * 584, 576) * 576 if width == 584 else 4352
    alignment = 576 if width == 584 else 128
    if cache.stride(0) % alignment:
        raise ValueError('Native cache block stride is not aligned')
    pitch = math.gcd(cache.stride(0), page_bytes)
    extent = (cache.shape[0] - 1) * cache.stride(0) + triton.cdiv(cache.shape[1], page_tokens) * page_bytes
    pages = (extent - page_tokens * width) // pitch + 1
    if (pages - 1) * page_tokens + page_tokens - 1 > 2147483647:
        raise ValueError('Native virtual slots exceed the FlashMLA int32 index range')
    view = cache.as_strided((pages, page_tokens, 1, width), (pitch, width, width, 1))
    return view, page_bytes


@triton.jit
def _indices(X, Y, N: tl.constexpr, K: tl.constexpr, XS: tl.constexpr,
             S: tl.constexpr, PS: tl.constexpr, PITCH: tl.constexpr,
             PAGE_BYTES: tl.constexpr, PAGE: tl.constexpr, CAP: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    x = tl.load(X + i // K * XS + i % K, i < N, other=-1).to(tl.int64)
    valid = (x >= 0) & (x < CAP)
    page = ((x // S) * PS + ((x % S) // PAGE) * PAGE_BYTES) // PITCH
    tl.store(Y + i, tl.where(valid, page * PAGE + x % S % PAGE, -1), i < N)


def attention_view(cache, indices):
    view, page_bytes = native_view(cache)
    result = torch.empty_like(indices, memory_format=torch.contiguous_format)
    if result.numel():
        _indices[(triton.cdiv(result.numel(), 256),)](
            indices, result, result.numel(), indices.shape[1], indices.stride(0),
            cache.shape[1], cache.stride(0), view.stride(0), page_bytes, view.shape[1],
            cache.shape[0] * cache.shape[1], 256)
    return view, result.unsqueeze(1)


@triton.jit
def _table(X, Y, R: tl.constexpr, C: tl.constexpr, XS: tl.constexpr,
           PARTS: tl.constexpr, PS: tl.constexpr, PITCH: tl.constexpr,
           B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    col = i % (C * PARTS)
    block = tl.load(X + i // (C * PARTS) * XS + col // PARTS,
                    i < R * C * PARTS, other=0).to(tl.int64)
    page = (block * PS + col % PARTS * 4352) // PITCH
    tl.store(Y + i, page, i < R * C * PARTS)


def indexer_view(cache, table):
    if cache.shape[1] % 64:
        raise ValueError('Indexer logical block must contain complete native pages')
    view, _ = native_view(cache)
    parts = cache.shape[1] // 64
    out = torch.empty((table.shape[0], table.shape[1] * parts), device=table.device, dtype=torch.int32)
    _table[(triton.cdiv(out.numel(), 256),)](
        table, out, *table.shape, table.stride(0), parts, cache.stride(0), view.stride(0), 256)
    return view, out


@triton.jit(do_not_specialize=['N'])
def _store_index(Q, SF, Slots, Cache, N, QS: tl.constexpr,
                 SS: tl.constexpr, S: tl.constexpr, PS: tl.constexpr,
                 CAP: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    loc = tl.load(Slots + row).to(tl.int64)
    valid = (loc >= 0) & (loc < CAP)
    base = loc // S * PS + (loc % S // 64) * 4352
    token = loc % S % 64
    col = tl.arange(0, 64)
    q = tl.load(Q + row * QS + col)
    tl.store(Cache + base + token * 64 + col, q, valid)
    sf = tl.load(SF + row * SS + col, col < 4, other=127)
    tl.store(Cache + base + 4096 + token * 4 + col, sf, valid & (col < 4))


def store_index(q, sf, cache, slots):
    q = q.reshape(-1, 64).view(torch.uint8)
    sf = sf.reshape(-1, 1).view(torch.uint8)
    if q.shape[0]:
        _store_index[(q.shape[0],)](q, sf, slots, cache, q.shape[0], q.stride(0),
                                    sf.stride(0), cache.shape[1], cache.stride(0),
                                    cache.shape[0] * cache.shape[1], num_warps=4)


@triton.jit(do_not_specialize=['TOTAL'])
def _load_index(Cache, Seg, Q, SF, S: tl.constexpr, PS: tl.constexpr, TOTAL):
    seg = tl.program_id(0)
    i = tl.program_id(1)
    block = tl.load(Seg + seg * 4).to(tl.int64)
    begin = tl.load(Seg + seg * 4 + 1)
    end = tl.load(Seg + seg * 4 + 2)
    dst = tl.load(Seg + seg * 4 + 3).to(tl.int64) + i
    valid = (i < end - begin) & (dst < TOTAL) & (block >= 0)
    token = begin + i
    base = block * PS + token // 64 * 4352
    col = tl.arange(0, 64)
    q = tl.load(Cache + base + token % 64 * 64 + col, valid, other=0)
    sf = tl.load(Cache + base + 4096 + token % 64 * 4 + col, valid & (col < 4), other=127)
    tl.store(Q + dst * 64 + col, q, valid)
    tl.store(SF + dst * 4 + col, sf, valid & (col < 4))


def load_index(cache, segments, total):
    q = torch.empty((total, 1, 64), dtype=torch.int8, device=cache.device)
    sf = torch.empty((total, 1, 1), dtype=torch.int32, device=cache.device)
    if total and segments.shape[0]:
        _load_index[(segments.shape[0], cache.shape[1])](
            cache, segments, q.view(torch.uint8), sf.view(torch.uint8),
            cache.shape[1], cache.stride(0), total, num_warps=4)
    return q.reshape(total, 64), sf.reshape(total, 1)


@triton.jit
def _state_copy(Src, Dst, END: tl.constexpr, SS: tl.constexpr, DS: tl.constexpr,
                SP: tl.constexpr, DP: tl.constexpr, COUNT: tl.constexpr):
    layer = tl.program_id(0).to(tl.int64)
    i = tl.program_id(1)
    pos = END - COUNT + i
    s = (pos % SS + SS) % SS
    d = (pos % DS + DS) % DS
    col = tl.arange(0, 1024)
    so = layer * SP + s // 256 * 149760 + tl.where(col < 576, s % 256 * 576 + col, 147456 + s % 256 * 8 + col - 576)
    do = layer * DP + d // 256 * 149760 + tl.where(col < 576, d % 256 * 576 + col, 147456 + d % 256 * 8 + col - 576)
    value = tl.load(Src + so, (col < 584) & (pos >= 0), other=0)
    tl.store(Dst + do, value, col < 584)


def copy_state_ring(source, target, end):
    if source.shape[-1] != 584 or target.shape[-1] != 584:
        raise ValueError('Native SWA state requires complete 584-byte records')
    if source.shape[0] != target.shape[0]:
        raise ValueError('State transfer layer count mismatch')
    count = min(source.shape[1], target.shape[1])
    if source.shape[0] and count:
        _state_copy[(source.shape[0], count)](source, target, end, source.shape[1],
                                             target.shape[1], source.stride(0), target.stride(0), count)
