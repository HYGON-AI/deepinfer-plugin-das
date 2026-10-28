"""Byte-exact owned-row lookup; never read another shard or padded rows.

The ownership mask follows SGLang's engram_gather. Transport stays uint8 MAX
because this bridge transports serialized FP8/BF16 bytes, not BF16 arithmetic.
"""
import torch
import torch.distributed as dist
import triton
import triton.language as tl


@triton.jit
def _owned_rows(Table, Queries, Out, ROWS: tl.constexpr, DIM: tl.constexpr,
                QUERIES: tl.constexpr, PER_RANK: tl.constexpr,
                Q_RANK_STRIDE: tl.constexpr, Q_LAYER_OFFSET: tl.constexpr,
                OWNER: tl.constexpr, BLOCK: tl.constexpr):
    off = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    row, col = off // DIM, off % DIM
    query_offset = row // PER_RANK * Q_RANK_STRIDE + Q_LAYER_OFFSET + row % PER_RANK
    idx = tl.load(Queries + query_offset, row < QUERIES, other=-1).to(tl.int64)
    local = idx - OWNER * ROWS
    value = tl.load(Table + local * DIM + col,
                    (row < QUERIES) & (local >= 0) & (local < ROWS), other=0)
    tl.store(Out + off, value, row < QUERIES)


@triton.jit
def _scales(Table, Queries, Out, N: tl.constexpr, ROWS: tl.constexpr,
            PER_TOKEN: tl.constexpr, PACKS: tl.constexpr,
            OS0: tl.constexpr, OS1: tl.constexpr, BLOCK: tl.constexpr):
    off = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    entry, pack = off // PACKS, off % PACKS
    idx = tl.load(Queries + entry, entry < N, other=-1).to(tl.int64)
    val = tl.load(Table + idx * PACKS + pack,
                  (entry < N) & (idx >= 0) & (idx < ROWS), other=0)
    token, col = entry // PER_TOKEN, entry % PER_TOKEN * PACKS + pack
    tl.store(Out + token * OS0 + col * OS1, val, entry < N)


def fetch(buffer, indices, num_qps=0, use_tma_aligned_col_major_sf=True):
    if buffer.storages is None or num_qps not in (0, 1):
        raise ValueError('Initialized GPU Engram with default transport required')
    if torch.cuda.is_current_stream_capturing() and not buffer.graph_capture_enabled:
        raise RuntimeError('Engram capture requires GraphEngramBuffer')
    entries, hidden, capacity, per_token, dtype, packs = buffer.config
    phase_capacity = getattr(buffer, 'hcu_fetch_capacity', None)
    if phase_capacity is not None:
        if not 0 < phase_capacity <= capacity:
            raise ValueError('Engram phase capacity must fit the configured buffer')
        capacity = phase_capacity
    layers, tokens, width = indices.shape
    if (layers != len(entries) or tokens > capacity or width != per_token
            or indices.dtype not in (torch.int32, torch.int64)
            or indices.device != buffer.storages[0].device or not indices.is_contiguous()):
        raise ValueError('Engram indices/configuration mismatch')
    padded = indices.new_full((layers, capacity, per_token), -1)
    padded[:, :tokens].copy_(indices)
    queries = indices.new_empty((buffer.num_ranks, layers, capacity, per_token))
    dist.all_gather_into_tensor(queries.flatten(0, 1), padded, group=buffer.group)
    count = buffer.num_ranks * capacity * per_token
    dim = hidden * dtype.itemsize
    hooks = []
    for layer, (rows, storage) in enumerate(zip(entries, buffer.storages, strict=True)):
        payload = torch.empty((count, dim), dtype=torch.uint8, device=indices.device)
        _owned_rows[(triton.cdiv(count * dim, 1024),)](
            storage.view(torch.uint8), queries, payload, rows, dim, count,
            capacity * per_token, layers * capacity * per_token,
            layer * capacity * per_token, buffer.rank_idx, 1024)
        # Each output rank consumes only its own query slice. MAX over bytes
        # preserves the baseline result; no other shard writes a nonzero byte.
        local_payload = torch.empty((capacity * per_token, dim),
                                    dtype=torch.uint8, device=indices.device)
        work = dist.reduce_scatter_tensor(local_payload, payload, op=dist.ReduceOp.MAX,
                                         group=buffer.group, async_op=True)
        sf = None
        if packs:
            columns = per_token * packs
            if use_tma_aligned_col_major_sf:
                stride = triton.cdiv(tokens, 128) * 128
                sf = torch.empty((columns, stride), dtype=torch.int32,
                                 device=indices.device).T[:tokens]
            else:
                sf = torch.empty((tokens, columns), dtype=torch.int32, device=indices.device)
            if tokens:
                _scales[(triton.cdiv(tokens * columns, 256),)](
                    buffer.sfs[layer], indices[layer], sf, tokens * per_token,
                    rows * buffer.num_ranks, per_token, packs, *sf.stride(), 256)

        def wait(payload=payload, result=local_payload, work=work, sf=sf):
            # Retain the input until the asynchronous collective completes.
            work.wait()
            value = result.view(capacity, per_token * dim)[:tokens].view(dtype)
            return value if sf is None else (value, sf)

        hooks.append(wait)
    return hooks
