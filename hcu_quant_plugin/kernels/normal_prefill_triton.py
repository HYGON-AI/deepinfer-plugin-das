# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""SGLang HCU normal MoE contract: per-token FP8, Pair32, weighted gather.

The explicit prefill path reuses the already allocated normal DeepEP buffer.
It does not use the masked low-latency buffer or capture a normal dispatch.
"""

import triton
import triton.language as tl


@triton.jit(do_not_specialize=['N'])
def _count_experts(Ids, Count, N, K: tl.constexpr,
                   S0: tl.constexpr, S1: tl.constexpr, E: tl.constexpr,
                   BINS: tl.constexpr, B: tl.constexpr):
    offset = tl.program_id(0) * B + tl.arange(0, B)
    ids = tl.load(Ids + offset // K * S0 + offset % K * S1,
                  offset < N, other=-1).to(tl.int32)
    ids = tl.where((ids >= 0) & (ids < E), ids, BINS - 1)
    histogram = tl.histogram(ids, BINS)
    expert = tl.arange(0, BINS)
    tl.atomic_add(Count + expert, histogram, (expert < E) & (histogram != 0), sem='relaxed')
