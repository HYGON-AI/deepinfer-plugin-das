# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Copy small mHC coefficient outputs in one launch; no arithmetic changes."""
import triton
import triton.language as tl


@triton.jit
def _copy(Pre, Post, Comb, OutPre, OutPost, OutComb, N: tl.constexpr,
          HAS_PRE: tl.constexpr, P0: tl.constexpr, P1: tl.constexpr,
          S0: tl.constexpr, S1: tl.constexpr,
          C0: tl.constexpr, C1: tl.constexpr, C2: tl.constexpr,
          OP0: tl.constexpr, OP1: tl.constexpr,
          OS0: tl.constexpr, OS1: tl.constexpr,
          OC0: tl.constexpr, OC1: tl.constexpr, OC2: tl.constexpr,
          B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    row, col = i // 16, i % 16
    active = row < N
    small = active & (col < 4)
    post = tl.load(Post + row * S0 + col * S1, small, other=0.)
    comb = tl.load(Comb + row * C0 + col // 4 * C1 + col % 4 * C2, active, other=0.)
    tl.store(OutPost + row * OS0 + col * OS1, post, small)
    tl.store(OutComb + row * OC0 + col // 4 * OC1 + col % 4 * OC2, comb, active)
    if HAS_PRE:
        pre = tl.load(Pre + row * P0 + col * P1, small, other=0.)
        tl.store(OutPre + row * OP0 + col * OP1, pre, small)


def copy_coefficients(pre, post, comb, out_pre, out_post, out_comb):
    n = pre.shape[0]
    assert pre.shape == post.shape == (n, 4) and comb.shape == (n, 4, 4)
    assert out_post.shape == (n, 4, 1) and out_comb.shape == comb.shape
    assert out_pre is None or out_pre.shape == (n, 4, 1)
    if n:
        _copy[(triton.cdiv(n * 16, 256),)](
            pre, post, comb, out_pre if out_pre is not None else out_post, out_post, out_comb,
            n, out_pre is not None, *pre.stride(), *post.stride(), *comb.stride(),
            *(out_pre.stride()[:2] if out_pre is not None else (0, 0)),
            *out_post.stride()[:2], *out_comb.stride(), 256)
