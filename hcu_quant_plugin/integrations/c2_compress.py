# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

from ..kernels.c2_compress_cpp import decode, prefill, rotary_table


def store(layer, projected, cache, state, metadata, *, return_pre_rope_kv):
    from deepinfer import envs

    freqs = rotary_table(layer.rotary_emb.cos_sin_cache)
    args = (projected, state, layer.norm.weight, freqs, cache,
            metadata.slot_mapping_store_ca['2'], metadata.state_block_idx)
    eps = layer.norm.variance_epsilon
    if metadata.is_prompt:
        output = prefill(*args, metadata.cu_seqlens_q, metadata.cu_seqlens_k,
                         metadata.cu_compressed_seqlens_q['2'],
                         metadata.compressed_batch_mapping['2'],
                         metadata.mirror_cp_reverse_index, eps)
    else:
        output = decode(*args, metadata.context_lens, eps,
                        max_query_length=envs.DEEPINFER_USE_NEXTN_DECODE + 1)
    return output if return_pre_rope_kv else None
