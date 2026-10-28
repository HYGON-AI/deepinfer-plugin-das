"""SGLang paged sparse scoring directly against the persistent Indexer cache."""

import torch
import triton
import triton.language as tl

from .native_pages import native_view


@triton.jit
def _prefill_table(Seg, KS, KE, Table, ROWS: tl.constexpr, COLS: tl.constexpr,
                   NS: tl.constexpr, S: tl.constexpr, PS: tl.constexpr,
                   PITCH: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * B + tl.arange(0, B)
    start = tl.load(KS + row)
    end = tl.load(KE + row)
    position = start + col * 64
    valid = (col < COLS) & (position < end)
    low = tl.full((B,), 0, tl.int32)
    high = tl.full((B,), NS, tl.int32)
    while tl.sum((low < high).to(tl.int32), 0) > 0:
        mid = (low + high) // 2
        dest = tl.load(Seg + mid * 4 + 3, mid < NS, other=2147483647)
        advance = dest <= position
        active = low < high
        low = tl.where(active & advance, mid + 1, low)
        high = tl.where(active & ~advance, mid, high)
    segment = tl.maximum(low - 1, 0)
    block = tl.load(Seg + segment * 4).to(tl.int64)
    begin = tl.load(Seg + segment * 4 + 1)
    dest = tl.load(Seg + segment * 4 + 3)
    token = begin + position - dest
    page = (block * PS + (token // 64).to(tl.int64) * 4352) // PITCH
    tl.store(Table + row * COLS + col, tl.where(valid, page, 0), col < COLS)


@triton.jit
def _candidate_table(Blocks, Pages, Out, K: tl.constexpr, BS: tl.constexpr,
                     TS: tl.constexpr, CAND: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * B + tl.arange(0, B)
    block = tl.load(Blocks + row * BS + col, col < K, other=-1)
    slot = block.to(tl.int64) * CAND
    page = tl.load(Pages + row * TS + slot // 64, (col < K) & (block >= 0), other=0).to(tl.int64)
    physical = (page * 64 + slot % 64) // CAND
    tl.store(Out + row * K + col, tl.where(block >= 0, physical, 0), col < K)


def paged_sparse_decode(q, cache, weights, metadata, capacity, block):
    from lightop import attention, op
    from deepinfer.model_executor.layers.tilelang_ops.candidate_blocks import get_candidate_compact_lens
    from .native_pages import indexer_view

    native, pages = indexer_view(cache, metadata['block_table'])
    blocks = metadata['blocks'][:, :capacity]
    lens = get_candidate_compact_lens(blocks, metadata['lens'].reshape(-1), block)
    table = torch.empty_like(blocks, memory_format=torch.contiguous_format)
    _candidate_table[(blocks.shape[0], triton.cdiv(capacity, 256))](
        blocks, pages, table, capacity, blocks.stride(0), pages.stride(0), block, 256)
    sms = torch.cuda.get_device_properties(cache.device).multi_processor_count
    schedule = attention.get_paged_mqa_logits_fp4_metadata(lens, 64, sms)
    return op.paged_mqa_logits_fp4(q[0], q[1], native, weights.float().contiguous(),
                                  lens, table, schedule, capacity * block, block, None)


def sparse_prefill(layer, q, cache, weights, metadata, chunk, blocks, block):
    from lightop.attention import get_paged_sparse_mqa_logits_metadata, sparse_fp8_fp4_paged_mqa_logits
    from .indexer_pages import _request_starts

    native, _ = native_view(cache)
    ks = metadata.ks[layer.ratio_key][chunk].contiguous()
    ke = metadata.ke[layer.ratio_key][chunk].contiguous()
    lengths = (ke - ks).clamp_min(0).contiguous()
    pages = triton.cdiv(layer.max_kv_len, 64)
    table = torch.empty((ks.shape[0], pages), dtype=torch.int32, device=cache.device)
    segments = metadata.load_segments_ca[layer.ratio_key]
    _prefill_table[(ks.shape[0], triton.cdiv(pages, 128))](
        segments, ks, ke, table, ks.shape[0], pages, segments.shape[0],
        cache.shape[1], cache.stride(0), native.stride(0), 128)
    selected = blocks[chunk].contiguous()
    starts = torch.empty_like(ks)
    _request_starts[(triton.cdiv(ks.shape[0], 256),)](ks, starts, ks.shape[0], 256)
    starts = torch.cummax(starts, 0).values
    rows = torch.arange(ks.shape[0], dtype=torch.int32, device=ks.device)
    pairs = (starts + ((rows - starts) // 2) * 2).contiguous()
    schedule = get_paged_sparse_mqa_logits_metadata(lengths, table, pairs, 64, selected, q[0].dtype, block)
    return sparse_fp8_fp4_paged_mqa_logits(
        (q[0][chunk], q[1][chunk]), native, weights[chunk].float().contiguous(),
        schedule, selected.shape[1], block, context_lens=lengths,
        sparse_kv_block_indices=selected, is_prefill=True)


def install():
    from deepinfer.model_executor.models.v4_modules.index_attn import MQA

    original_load = MQA._load_prefill_kv
    original_compute = MQA._compute_prefill_p_sum

    def load(layer, cache, metadata, cross):
        if layer.use_candidate_topk:
            return cache, None
        return original_load(layer, cache, metadata, cross)

    def compute(layer, q, kv, weights, metadata, chunk, blocks, block, cross):
        if blocks is not None:
            return sparse_prefill(layer, q, kv[0], weights, metadata, chunk, blocks, block)
        return original_compute(layer, q, kv, weights, metadata, chunk, blocks, block, cross)

    MQA._load_prefill_kv = load
    MQA._compute_prefill_p_sum = compute
