# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""SGLang paged sparse scoring directly against the persistent Indexer cache."""

import torch
from .indexer_pages_emu import context_lengths, native_pair_ids
import triton
from .native_indexer_triton import _prefill_table, _candidate_table

from .native_pages_triton import native_view


def paged_sparse_decode(q, cache, weights, blocks, pages, lens, capacity, block):
    from lightop import attention, op
    from .native_pages_triton import indexer_view

    native, pages = indexer_view(cache, pages)
    table = torch.empty_like(blocks, memory_format=torch.contiguous_format)
    _candidate_table[(blocks.shape[0], triton.cdiv(capacity, 256))](
        blocks, pages, table, capacity, blocks.stride(0), pages.stride(0), block, 256)
    sms = torch.cuda.get_device_properties(cache.device).multi_processor_count
    schedule = attention.get_paged_mqa_logits_fp4_metadata(lens, 64, sms)
    return op.paged_mqa_logits_fp4(q[0], q[1], native, weights.float().contiguous(),
                                  lens, table, schedule, capacity * block, block, None)


def sparse_prefill(q, cache, weights, chunk, blocks, block, ks, ke, max_kv_len, segments):
    from lightop.attention import get_paged_sparse_mqa_logits_metadata, sparse_fp8_fp4_paged_mqa_logits
    from .indexer_pages import _request_starts

    native, _ = native_view(cache)
    lengths = context_lengths(ke, ks)
    pages = triton.cdiv(max_kv_len, 64)
    table = torch.empty((ks.shape[0], pages), dtype=torch.int32, device=cache.device)
    _prefill_table[(ks.shape[0], triton.cdiv(pages, 128))](
        segments, ks, ke, table, ks.shape[0], pages, segments.shape[0],
        cache.shape[1], cache.stride(0), native.stride(0), 128)
    selected = blocks[chunk].contiguous()
    starts = torch.empty_like(ks)
    _request_starts[(triton.cdiv(ks.shape[0], 256),)](ks, starts, ks.shape[0], 256)
    pairs = native_pair_ids(starts, ks)
    schedule = get_paged_sparse_mqa_logits_metadata(lengths, table, pairs, 64, selected, q[0].dtype, block)
    return sparse_fp8_fp4_paged_mqa_logits(
        (q[0][chunk], q[1][chunk]), native, weights[chunk].float().contiguous(),
        schedule, selected.shape[1], block, context_lens=lengths,
        sparse_kv_block_indices=selected, is_prefill=True)
