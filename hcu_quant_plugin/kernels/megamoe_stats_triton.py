# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Graph-safe physical routing counts, accumulated before step-level reduction."""
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['count'])
def _count(ids, counts, count, EXPERTS: tl.constexpr, BLOCK: tl.constexpr):
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    expert = tl.load(ids + offset, offset < count, other=-1).to(tl.int32)
    valid = (offset < count) & (expert >= 0) & (expert < EXPERTS)
    tl.atomic_add(counts + tl.where(valid, expert, 0), 1, mask=valid, sem='relaxed')


def accumulate(indices, counts):
    if not indices.is_contiguous() or counts.ndim != 1 or not counts.is_contiguous():
        raise ValueError('MegaMoE counting requires contiguous route IDs and expert counts')
    n = indices.numel()
    if n:
        _count[(triton.cdiv(n, 256),)](indices, counts, n, counts.numel(), 256)
