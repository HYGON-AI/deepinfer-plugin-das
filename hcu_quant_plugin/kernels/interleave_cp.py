"""Round-robin CP metadata with the existing padded-buffer interface."""

import torch


def _prefix(x):
    return torch.cat((x.new_zeros(1), x.cumsum(0, dtype=torch.int32)))


def prepare(cu_q, cu_k, prefixes, reverse, index, ks, ke, rank, *, cp_size, ratios):
    sq, sk = cu_q[1:] - cu_q[:-1], cu_k[1:] - cu_k[:-1]
    per_rank = 2 * ((sq + 2 * cp_size - 1) // (2 * cp_size))
    rows = [_prefix((sk // ratio).clamp_min(1)) for ratio in ratios]
    rows.append(_prefix(per_rank))
    prefixes.copy_(torch.stack(rows))
    g = torch.arange(reverse.numel(), device=cu_q.device, dtype=torch.int32)
    seg = torch.searchsorted(cu_q[1:], g, right=True)
    local = g - cu_q.index_select(0, seg)
    reverse.copy_(local.remainder(cp_size) * rows[-1][-1]
                  + rows[-1].index_select(0, seg) + local // cp_size)
    out = torch.arange(index.numel(), device=cu_q.device, dtype=torch.int32)
    seg = torch.searchsorted(rows[-1][1:], out, right=True)
    local = (out - rows[-1].index_select(0, seg)) * cp_size + rank
    valid = local < sq.index_select(0, seg)
    index.copy_(torch.where(valid, cu_q.index_select(0, seg) + local, -1))
    delta = torch.where(valid, sk.index_select(0, seg) - sq.index_select(0, seg) + local + 1, 0)
    for i, ratio in enumerate(ratios):
        start = rows[i].index_select(0, seg)
        ks[i].copy_(start)
        ke[i].copy_(start + delta // ratio)


def boundary(cu_q, cu_compact, prefixes, contribution, reverse, rank, *, cp_size):
    sq = cu_q[1:] - cu_q[:-1]
    keep = cu_compact[1:] - cu_compact[:-1]
    clip = sq - keep
    per_rank = 2 * ((sq + 2 * cp_size - 1) // (2 * cp_size))
    first = [clip + (r - clip).remainder(cp_size) for r in range(cp_size)]
    rows = [_prefix(((sq - x + cp_size - 1) // cp_size).clamp_min(0)) for x in first]
    full = _prefix(per_rank)
    prefixes.copy_(torch.stack([*rows, full]))
    g = torch.arange(reverse.numel(), device=cu_q.device, dtype=torch.int32)
    seg = torch.searchsorted(cu_compact[1:], g, right=True)
    local = clip.index_select(0, seg) + g - cu_compact.index_select(0, seg)
    owner = local.remainder(cp_size)
    first_all = torch.stack(first)
    ordinal = prefixes[owner.long(), seg] + (local - first_all[owner.long(), seg]) // cp_size
    reverse.copy_(owner * contribution.numel() + ordinal)
    i = torch.arange(contribution.numel(), device=cu_q.device, dtype=torch.int32)
    valid = i < rows[rank][-1]
    seg = torch.searchsorted(rows[rank][1:], i, right=True).clamp_max(sq.numel() - 1)
    local = first[rank].index_select(0, seg) + (i - rows[rank].index_select(0, seg)) * cp_size
    contribution.copy_(torch.where(valid, full.index_select(0, seg) + local // cp_size, -1))
