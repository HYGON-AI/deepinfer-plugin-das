# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import torch
import triton
import triton.language as tl


@triton.jit
def _partials(X, T, Stats, Indices, V: tl.constexpr, S: tl.constexpr,
              X0: tl.constexpr, X1: tl.constexpr, TS: tl.constexpr,
              B: tl.constexpr):
    row, part = tl.program_id(0), tl.program_id(1)
    col = part * B + tl.arange(0, B)
    valid = col < V
    raw = tl.load(X + row * X0 + col * X1, valid, other=-float('inf')).to(tl.float32)
    nan_index = tl.min(tl.where(valid & (raw != raw), col, 2147483647), 0)
    raw_max = tl.max(tl.where(raw == raw, raw, -float('inf')), 0)
    raw_index = tl.min(tl.where(valid & (raw == raw_max), col, 2147483647), 0)
    inverse = tl.div_rn(1., tl.load(T + row * TS))
    work = tl.where(valid, raw * inverse, -float('inf'))
    maximum = tl.max(work, 0)
    total = tl.sum(tl.where(valid, tl.exp(work - maximum), 0.), 0)
    total = tl.where(maximum == -float('inf'), 0., total)
    offset = row * S + part
    tl.store(Stats + offset * 3, raw_max)
    tl.store(Stats + offset * 3 + 1, maximum)
    tl.store(Stats + offset * 3 + 2, total)
    tl.store(Indices + offset * 2, raw_index)
    tl.store(Indices + offset * 2 + 1, nan_index)


@triton.jit
def _finalize(Stats, Indices, Normalizer, Tokens, Verify, DraftLP, DraftIDs,
              ReadRows, Accepted, SelectedLP, Probability,
              V: tl.constexpr, S: tl.constexpr, B: tl.constexpr,
              HAS_DRAFT: tl.constexpr, HAS_ROWS: tl.constexpr,
              VS: tl.constexpr, D0: tl.constexpr, D1: tl.constexpr,
              IDS: tl.constexpr, RS: tl.constexpr):
    row = tl.program_id(0)
    part = tl.arange(0, B)
    offsets = row * S + part
    raw_max = tl.load(Stats + offsets * 3, part < S, other=-float('inf'))
    raw_index = tl.load(Indices + offsets * 2, part < S, other=2147483647)
    nan_index = tl.min(tl.load(Indices + offsets * 2 + 1, part < S, other=2147483647), 0)
    token = tl.min(tl.where(raw_max == tl.max(raw_max, 0), raw_index, 2147483647), 0)
    token = tl.where(nan_index < 2147483647, nan_index, token)
    tl.store(Tokens + row, token)
    local_max = tl.load(Stats + offsets * 3 + 1, part < S, other=-float('inf'))
    local_sum = tl.load(Stats + offsets * 3 + 2, part < S, other=0.)
    maximum = tl.max(local_max, 0)
    total = tl.sum(tl.where(part < S, local_sum * tl.exp(local_max - maximum), 0.), 0)
    tl.store(Normalizer + row * 2, maximum)
    tl.store(Normalizer + row * 2 + 1, tl.log(total))
    if HAS_DRAFT:
        source = tl.load(ReadRows + row * RS).to(tl.int64) if HAS_ROWS else row.to(tl.int64)
        previous = tl.load(DraftIDs + source * IDS).to(tl.int64)
        valid = (previous >= 0) & (previous < V)
        selected = tl.load(DraftLP + source * D0 + previous * D1, valid, other=-float('inf'))
        accepted = (~tl.load(Verify + row * VS)) | (valid & (previous == token))
        tl.store(Accepted + row, accepted)
        tl.store(SelectedLP + row, selected)
        tl.store(Probability + row, accepted.to(tl.float32))


@triton.jit
def _write_logprobs(X, T, Normalizer, Out, V: tl.constexpr,
                   X0: tl.constexpr, X1: tl.constexpr, TS: tl.constexpr,
                   O0: tl.constexpr, O1: tl.constexpr, B: tl.constexpr):
    row, part = tl.program_id(0), tl.program_id(1)
    col = part * B + tl.arange(0, B)
    raw = tl.load(X + row * X0 + col * X1, col < V, other=0.).to(tl.float32)
    inverse = tl.div_rn(1., tl.load(T + row * TS))
    maximum = tl.load(Normalizer + row * 2)
    log_sum = tl.load(Normalizer + row * 2 + 1)
    value = (raw * inverse - maximum) - log_sum
    tl.store(Out + row * O0 + col * O1, value, col < V)


def sample(logits, temperatures, logprobs_out, is_verify, draft_logprobs,
           draft_ids, read_rows):
    rows, width = logits.shape
    out = logprobs_out if logprobs_out is not None else torch.empty_like(logits, dtype=torch.float32)
    tokens = torch.empty((rows,), dtype=torch.int32, device=logits.device)
    has_draft = draft_logprobs is not None
    accepted = torch.empty((rows,), dtype=torch.bool, device=logits.device) if has_draft else None
    selected = torch.empty((rows,), dtype=torch.float32, device=logits.device) if has_draft else None
    probability = torch.empty_like(selected) if has_draft else None
    if rows:
        splits = triton.cdiv(width, 4096)
        stats = torch.empty((rows, splits, 3), dtype=torch.float32, device=logits.device)
        indices = torch.empty((rows, splits, 2), dtype=torch.int32, device=logits.device)
        normalizer = torch.empty((rows, 2), dtype=torch.float32, device=logits.device)
        _partials[(rows, splits)](logits, temperatures, stats, indices, width, splits,
                                 *logits.stride(), temperatures.stride(0), 4096,
                                 num_warps=4, enable_fp_fusion=False)
        _finalize[(rows,)](
            stats, indices, normalizer, tokens, is_verify, draft_logprobs,
            draft_ids, read_rows, accepted, selected, probability,
            width, splits, triton.next_power_of_2(splits), has_draft,
            has_draft and read_rows is not None, is_verify.stride(0) if has_draft else 0,
            draft_logprobs.stride(0) if has_draft else 0,
            draft_logprobs.stride(1) if has_draft else 0,
            draft_ids.stride(0) if has_draft else 0,
            read_rows.stride(0) if has_draft and read_rows is not None else 0,
            num_warps=4, enable_fp_fusion=False)
        _write_logprobs[(rows, splits)](
            logits, temperatures, normalizer, out, width, *logits.stride(),
            temperatures.stride(0), *out.stride(), 4096, num_warps=4,
            enable_fp_fusion=False)
    return out, tokens, accepted, selected, probability
