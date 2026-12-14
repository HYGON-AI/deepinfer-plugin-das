# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Pinned SGLang 7b91060a numerical primitives (Apache-2.0).

Copied from layernorm/rmsnorm_fp32.py and attention/dsv4/torch_quant.py.
Compressed KV fake-FP4 is a runtime latent policy, not checkpoint quantization.
"""

import triton
import triton.language as tl


@triton.jit
def _rmsnorm_fp32_kernel(X, W, Y, D: tl.constexpr, EPS: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, B)
    x = tl.load(X + row * D + col, col < D, 0).to(tl.float32)
    weight = tl.load(W + col, col < D, 0).to(tl.float32)
    inv_rms = tl.rsqrt(tl.sum(x * x, axis=0) / D + EPS)
    normalized = x * inv_rms
    tl.store(Y + row * D + col, normalized * weight, col < D)
