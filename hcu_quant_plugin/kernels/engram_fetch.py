# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Byte-exact owned-row lookup; never read another shard or padded rows.

The ownership mask follows SGLang's engram_gather. Transport stays uint8 MAX
because this bridge transports serialized FP8/BF16 bytes, not BF16 arithmetic.
"""
import torch
import torch.distributed as dist
import triton
from .engram_fetch_triton import _owned_rows


def fetch(storages, sfs, config, group, num_ranks, rank_idx, indices, *,
          graph_capture_enabled, phase_capacity=None, num_qps=0):
    if storages is None or num_qps not in (0, 1):
        raise ValueError('Initialized GPU Engram with default transport required')
    if torch.cuda.is_current_stream_capturing() and not graph_capture_enabled:
        raise RuntimeError('Engram capture requires GraphEngramBuffer')
    entries, hidden, capacity, per_token, dtype, packs = config
    if phase_capacity is not None:
        if not 0 < phase_capacity <= capacity:
            raise ValueError('Engram phase capacity must fit the configured buffer')
        capacity = phase_capacity
    layers, tokens, width = indices.shape
    if (layers != len(entries) or tokens > capacity or width != per_token
            or indices.dtype not in (torch.int32, torch.int64)
            or indices.device != storages[0].device or not indices.is_contiguous()):
        raise ValueError('Engram indices/configuration mismatch')
    padded = indices.new_full((layers, capacity, per_token), -1)
    padded[:, :tokens].copy_(indices)
    queries = indices.new_empty((num_ranks, layers, capacity, per_token))
    dist.all_gather_into_tensor(queries.flatten(0, 1), padded, group=group)
    count = num_ranks * capacity * per_token
    dim = hidden * dtype.itemsize
    hooks = []
    for layer, (rows, storage) in enumerate(zip(entries, storages, strict=True)):
        payload = torch.empty((count, dim), dtype=torch.uint8, device=indices.device)
        _owned_rows[(triton.cdiv(count * dim, 1024),)](
            storage.view(torch.uint8), queries, payload, rows, dim, count,
            capacity * per_token, layers * capacity * per_token,
            layer * capacity * per_token, rank_idx, 1024)
        # Each output rank consumes only its own query slice. MAX over bytes
        # preserves the baseline result; no other shard writes a nonzero byte.
        local_payload = torch.empty((capacity * per_token, dim),
                                    dtype=torch.uint8, device=indices.device)
        work = dist.reduce_scatter_tensor(local_payload, payload, op=dist.ReduceOp.MAX,
                                         group=group, async_op=True)
        table_scales = sfs[layer] if packs else None
        query_ids = indices[layer]

        def wait(payload=payload, result=local_payload, work=work,
                 scales=table_scales, ids=query_ids):
            # Retain the input until the asynchronous collective completes.
            work.wait()
            if scales is not None:
                from .indexed_fp8_restore_triton import to_bf16

                return to_bf16(result.view(dtype), ids, scales)
            return result.view(capacity, per_token * dim)[:tokens].view(dtype)

        hooks.append(wait)
    return hooks
