# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Small decode state updates and zero-copy reconstruction of RoPE views.

Pair arithmetic follows HYGON-AI/sglang-das bdb08e8 c2_decode_pool.py
(Apache-2.0): libdevice exp, round-to-nearest division, unfused products.
DeepInfer's ring ownership and last-writer rule are retained.
"""
import torch
import triton
from .decode_movement_triton import _store_pair_state, _pool_pair_state

_ORIGINAL_COMPRESS = None
_ORIGINAL_ROPE = None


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
    from hcu_adapter.kernels.rope_lightop import apply_rotary

    # Both inputs are halves of the same immutable table. Reuse that table;
    # concatenating its full context length at every decode layer is redundant.
    cache = cos.as_strided((cos.shape[0], rotary_dim), (rotary_dim, 1))
    out = x.clone(memory_format=torch.contiguous_format)
    apply_rotary(out[..., offset:offset + rotary_dim], cache,
                 positions=positions, interleaved=not is_neox, conjugate=False)
    return out
