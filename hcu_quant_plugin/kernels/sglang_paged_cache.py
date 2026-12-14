# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Consume native cache pages directly; only translate integer indices."""
import torch


def decode(q, cache, indices, scale, sink, length, extra_cache=None,
           extra_indices=None, extra_length=None, *, metadata, swa_latest_first=False):
    from flash_mla.flash_mla_interface import flash_mla_with_kvcache

    if not q.shape[0]:
        return torch.empty_like(q),torch.empty(q.shape[:2],dtype=torch.float32,device=q.device)
    from .native_pages_triton import attention_view

    if swa_latest_first:
        from .decode_indices_triton import attention_view as target_view

        packed, selected, length = target_view(cache, indices, length, latest_first=True)
    else:
        packed, selected = attention_view(cache, indices)
    if extra_cache is None:
        extra, extra_selected = None, None
    elif swa_latest_first:
        extra, extra_selected, extra_length = target_view(
            extra_cache, extra_indices, extra_length, min_length=1)
    else:
        extra, extra_selected = attention_view(extra_cache, extra_indices)
    # Upstream owns one schedule per attention configuration and forward.
    # Preserve that lifetime: Graph capture records the first metadata build,
    # and compatible later layers consume it. Never cache across forwards here.
    out, lse = flash_mla_with_kvcache(
        q=q.unsqueeze(1),k_cache=packed,block_table=None,cache_seqlens=None,
        head_dim_v=512,tile_scheduler_metadata=metadata,softmax_scale=scale,
        causal=False,is_fp8_kvcache=True,indices=selected,attn_sink=sink,
        extra_k_cache=extra,extra_indices_in_kvcache=extra_selected,
        topk_length=length,extra_topk_length=extra_length)
    return out.squeeze(1),lse.squeeze(-1)
