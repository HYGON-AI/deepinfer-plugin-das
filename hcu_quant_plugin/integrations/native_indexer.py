# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

from .bindings import bind
from ..kernels import native_indexer as ops

_INSTALLED = False


def paged_sparse_decode(q, cache, weights, metadata, capacity, block):
    from deepinfer.model_executor.layers.tilelang_ops.candidate_blocks import get_candidate_compact_lens
    blocks = metadata['blocks'][:, :capacity]
    lens = get_candidate_compact_lens(blocks, metadata['lens'].reshape(-1), block)
    return ops.paged_sparse_decode(q, cache, weights, blocks, metadata['block_table'], lens, capacity, block)


def sparse_prefill(layer, q, cache, weights, metadata, chunk, blocks, block):
    ks = metadata.ks[layer.ratio_key][chunk].contiguous()
    ke = metadata.ke[layer.ratio_key][chunk].contiguous()
    return ops.sparse_prefill(q, cache, weights, chunk, blocks, block, ks, ke,
                             layer.max_kv_len, metadata.load_segments_ca[layer.ratio_key])


def install():
    global _INSTALLED
    if _INSTALLED:
        return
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

    bind(MQA, '_load_prefill_kv', load)
    bind(MQA, '_compute_prefill_p_sum', compute)

    _INSTALLED = True
