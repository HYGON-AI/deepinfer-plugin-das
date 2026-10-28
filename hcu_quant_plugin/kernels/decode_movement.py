"""Small decode state updates and zero-copy reconstruction of RoPE views.

Pair arithmetic follows HYGON-AI/sglang-das bdb08e8 c2_decode_pool.py
(Apache-2.0): libdevice exp, round-to-nearest division, unfused products.
DeepInfer's ring ownership and last-writer rule are retained.
"""
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

_ORIGINAL_COMPRESS = None
_ORIGINAL_ROPE = None


@triton.jit
def _store_pair_state(S, V, State, Slots, Lengths, N: tl.constexpr,
                      D: tl.constexpr, RING: tl.constexpr, SS: tl.constexpr,
                      VS: tl.constexpr, C0: tl.constexpr, C1: tl.constexpr,
                      C2: tl.constexpr, BN: tl.constexpr, BD: tl.constexpr):
    row = tl.program_id(0)
    slot = tl.load(Slots + row).to(tl.int64)
    pos = tl.load(Lengths + row).to(tl.int64) - 1
    off = (pos % RING + RING) % RING
    rows = tl.arange(0, BN)
    peers = tl.load(Slots + rows, rows < N, other=-1).to(tl.int64)
    positions = tl.load(Lengths + rows, rows < N, other=0).to(tl.int64) - 1
    positions = (positions % RING + RING) % RING
    winner = tl.max(tl.where((rows < N) & (peers == slot) & (positions == off), rows, -1), 0)
    col = tl.arange(0, BD)
    valid = (col < D) & (row == winner)
    score = tl.load(S + row * SS + col, valid, other=0.)
    value = tl.load(V + row * VS + col, valid, other=0.)
    base = State + slot * C0 + off * C1 + col
    tl.store(base, score, valid)
    tl.store(base + C2, value, valid)


@triton.jit
def _pool_pair_state(State, Slots, Lengths, Out, D: tl.constexpr,
                     RING: tl.constexpr, C0: tl.constexpr, C1: tl.constexpr,
                     C2: tl.constexpr, OS: tl.constexpr, BD: tl.constexpr):
    row = tl.program_id(0)
    slot = tl.load(Slots + row).to(tl.int64)
    pos = tl.load(Lengths + row).to(tl.int64) - 1
    odd = (pos % 2 + 2) % 2
    start = pos - odd
    p0 = (start % RING + RING) % RING
    p1 = ((start + 1) % RING + RING) % RING
    col = tl.arange(0, BD)
    base = State + slot * C0 + col
    s0 = tl.load(base + p0 * C1, col < D, other=0.)
    s1 = tl.load(base + p1 * C1, col < D, other=0.)
    v0 = tl.load(base + p0 * C1 + C2, col < D, other=0.)
    v1 = tl.load(base + p1 * C1 + C2, col < D, other=0.)
    maximum = tl.maximum(s0, s1, propagate_nan=tl.PropagateNan.ALL)
    e0, e1 = libdevice.exp(s0 - maximum), libdevice.exp(s1 - maximum)
    denominator = e0 + e1
    t0 = v0 * tl.div_rn(e0, denominator)
    t1 = v1 * tl.div_rn(e1, denominator)
    result = (t0 + 0.0) + (t1 + 0.0)
    tl.store(Out + row * OS + col, tl.where(odd == 1, result, 0.), col < D)


def compress_decode(score, latent, state, slots, lengths, out, *, ratio):
    n, dim = score.shape
    if (ratio != 2 or n > 128 or score.dtype != torch.float32
            or latent.dtype != torch.float32 or state.dtype != torch.float32
            or out.dtype != torch.bfloat16 or state.shape[2:] != (2, dim)
            or any(x.stride(-1) != 1 for x in (score, latent, state, out))):
        return _ORIGINAL_COMPRESS(score, latent, state, slots, lengths, out, ratio=ratio)
    if n:
        _store_pair_state[(n,)](
            score, latent, state, slots, lengths, n, dim, state.shape[1],
            score.stride(0), latent.stride(0), *state.stride()[:3],
            triton.next_power_of_2(n), triton.next_power_of_2(dim), num_warps=4)
        _pool_pair_state[(n,)](
            state, slots, lengths, out, dim, state.shape[1], *state.stride()[:3],
            out.stride(0), triton.next_power_of_2(dim), num_warps=4,
            enable_fp_fusion=False)


def rope(x, positions, cos, sin, rotary_dim, offset, is_neox, conjugate, backend):
    half = rotary_dim // 2
    if (backend != 'lightop' or conjugate or cos.ndim != 2
            or cos.shape != sin.shape or cos.shape[1] != half
            or cos.stride() != (rotary_dim, 1) or sin.stride() != cos.stride()
            or cos.dtype != torch.float32 or sin.dtype != cos.dtype
            or cos.untyped_storage().data_ptr() != sin.untyped_storage().data_ptr()
            or sin.storage_offset() != cos.storage_offset() + half):
        return _ORIGINAL_ROPE(x, positions, cos, sin, rotary_dim, offset, is_neox, conjugate, backend)
    from kernels.lightop_ops import apply_rotary

    # Both inputs are halves of the same immutable table. Reuse that table;
    # concatenating its full context length at every decode layer is redundant.
    cache = cos.as_strided((cos.shape[0], rotary_dim), (rotary_dim, 1))
    out = x.clone(memory_format=torch.contiguous_format)
    apply_rotary(out[..., offset:offset + rotary_dim], cache,
                 positions=positions, interleaved=not is_neox, conjugate=False)
    return out


def install():
    global _ORIGINAL_COMPRESS, _ORIGINAL_ROPE
    from kernels import compress, fused_transform

    if _ORIGINAL_COMPRESS is None:
        _ORIGINAL_COMPRESS = compress.compress_decode
        _ORIGINAL_ROPE = fused_transform._rope
        compress.compress_decode = compress_decode
        fused_transform._rope = rope
    return {'pair_pool': 'SGLang FP32 arithmetic, two kernels with deterministic ring writes',
            'rotary_table': 'zero-copy view of shared cos/sin storage; original fallback otherwise'}
