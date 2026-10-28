"""Separate candidate-block granularity from native 64-token Indexer pages.

LightOp b2f8c9d fixed-prefill ABI: page64, stride4352, candidate block8.
Request-relative lengths preserve the native candidate-count contract.
Only active bank/page ranges are packed. SGLang request-local row pairs bound
metadata construction; no shape-dependent provider switching is used.
"""
import torch
import triton
import triton.language as tl

_LAYOUTS = {}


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
    lens = (ke - start).clamp_min(0).contiguous()
    blocks = (metadata['blocks'][:, :capacity] - base[:, None]).int().contiguous()
    table = (bank[:, None] * pages + (start // 64)[:, None]
             + torch.arange(pages, dtype=torch.int32, device=ks.device)[None])
    rows = torch.arange(ks.shape[0], dtype=torch.int32, device=ks.device)
    starts = torch.empty_like(ks)
    _request_starts[(triton.cdiv(ks.shape[0], 256),)](ks, starts, ks.shape[0], 256)
    starts = torch.cummax(starts, 0).values
    pair_ids = (starts + ((rows - starts) // 2) * 2).contiguous()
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
