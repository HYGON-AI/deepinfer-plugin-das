# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Separate candidate-block granularity from native 64-token Indexer pages.

LightOp b2f8c9d fixed-prefill ABI: page64, stride4352, candidate block8.
Request-relative lengths preserve the native candidate-count contract.
Only active bank/page ranges are packed. SGLang request-local row pairs bound
metadata construction; no shape-dependent provider switching is used.
"""
import torch
from .indexer_pages_emu import context_lengths, pair_ids as compute_pair_ids
import triton
from .indexer_pages_triton import _pack_pages, _request_starts, _active_ranges

_LAYOUTS = {}


def sparse_linear(q, kv, weights, metadata, capacity, block):
    from lightop.attention import (get_paged_sparse_mqa_logits_metadata,
                                   sparse_fp8_fp4_paged_mqa_logits)

    ks, ke = metadata['ks'].int().contiguous(), metadata['ke'].int().contiguous()
    unaligned = metadata['unaligned']
    data, scales = kv
    n = data.shape[0]
    if (data.dtype != torch.int8 or data.numel() != n * 64
            or scales.dtype != torch.int32 or scales.numel() != n
            or block not in (8, 16)):
        raise ValueError('Native Indexer pages require packed D128 MXFP4')
    data = data.reshape(n, 64).contiguous().view(torch.uint8)
    scales = scales.reshape(n).contiguous().view(torch.uint8)
    step = 1 if unaligned else block
    banks, pages = 64 // step, triton.cdiv(n, 64)
    cache = torch.empty((banks * pages, 64, 1, 68), dtype=torch.uint8, device=data.device)
    lower = torch.full((banks,), pages, dtype=torch.int32, device=ks.device)
    upper = torch.zeros((banks,), dtype=torch.int32, device=ks.device)
    _active_ranges[(triton.cdiv(ks.shape[0], 256),)](
        ks, ke, lower, upper, ks.shape[0], step, block, unaligned, 256)
    _pack_pages[(pages, banks)](data, scales, cache, lower, upper, n, pages, data.stride(0), step,
                                8192, num_warps=4)
    # Candidates stay in block8/block16 units. Page tables independently map
    # 64-token physical pages within the bank whose first token is `start`.
    base = ks // block
    start = ks if unaligned else base * block
    bank = start.remainder(64) // step
    lens = context_lengths(ke, start)
    blocks = (metadata['blocks'][:, :capacity] - base[:, None]).int().contiguous()
    table = (bank[:, None] * pages + (start // 64)[:, None]
             + torch.arange(pages, dtype=torch.int32, device=ks.device)[None])
    rows = torch.arange(ks.shape[0], dtype=torch.int32, device=ks.device)
    starts = torch.empty_like(ks)
    _request_starts[(triton.cdiv(ks.shape[0], 256),)](ks, starts, ks.shape[0], 256)
    pair_ids = compute_pair_ids(starts, rows)
    native = get_paged_sparse_mqa_logits_metadata(
        lens, table, pair_ids, 64, blocks, q[0].dtype, block)
    result = sparse_fp8_fp4_paged_mqa_logits(
        q, cache, weights.float().contiguous(), native, capacity, block,
        context_lens=lens, sparse_kv_block_indices=blocks, is_prefill=True)
    positions = (blocks[:, :, None] * block
                 + torch.arange(block, device=ks.device)).flatten(1) + start[:, None]
    valid = (positions >= ks[:, None]) & (positions < ke[:, None])
    key = str((tuple(q[0].shape), q[0].stride(), q[1].stride(), capacity, block,
               cache.shape[1], cache.stride(0), result.stride(0), unaligned))
    _LAYOUTS[key] = _LAYOUTS.get(key, 0) + 1
    return torch.where(valid, result, 0).float()


def usage():
    return dict(_LAYOUTS)
