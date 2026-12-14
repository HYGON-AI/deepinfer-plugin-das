# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import torch
from .sglang_native_cpp import prepare
from .tensor_contract import version


def rotary_table(cache):
    from .sglang_attention import _ROPE

    entry = _ROPE.get((cache.device, cache.data_ptr()))
    if entry is None or entry[1] != version(cache):
        raise RuntimeError('Prepare rotary table before native C2 compression')
    return entry[2]


def _indices(value, size, device, name):
    if (value.dtype != torch.int32 or value.shape != (size,)
            or value.device != device or not value.is_contiguous()):
        raise ValueError(f'C2 {name} requires contiguous device INT32 [{size}]')


def _prepare(projected, state, weight, freqs, cache, slots, state_ids):
    if (projected.dtype != torch.float32 or projected.ndim != 2
            or projected.shape[1] != 1024 or projected.stride(1) != 1
            or projected.stride(0) < 1024):
        raise ValueError('C2 projection requires FP32 [T,1024] with contiguous columns')
    if (state.dtype != torch.float32 or state.ndim != 4
            or state.shape[2:] != (2, 512) or state.shape[1] < 2
            or state.stride()[1:] != (1024, 512, 1)
            or state.stride(0) < state.shape[1] * 1024):
        raise ValueError('C2 state requires FP32 [S,R,2,512] with nonoverlapping rings')
    if (weight.dtype != torch.bfloat16 or weight.shape != (512,)
            or not weight.is_contiguous()):
        raise ValueError('C2 norm weight requires contiguous BF16 [512]')
    if (freqs.dtype != torch.float32 or freqs.ndim != 2 or freqs.shape[1] != 64
            or not freqs.is_contiguous()):
        raise ValueError('C2 rotary table requires contiguous FP32 [L,64]')
    if (cache.dtype != torch.uint8 or cache.ndim != 4
            or cache.shape[1:] != (128, 1, 584)
            or cache.stride()[-3:] != (584, 584, 1)
            or cache.stride(0) < 128 * 584):
        raise ValueError('C2 cache requires nonoverlapping native V4 pages [P,128,1,584]')
    device = projected.device
    if not projected.is_cuda or any(t.device != device for t in (state, weight, freqs, cache)):
        raise ValueError('C2 tensors must share one GPU')
    _indices(slots, slots.numel(), device, 'slots')
    _indices(state_ids, state_ids.numel(), device, 'state_ids')
    return torch.empty((slots.numel(), 512), dtype=torch.bfloat16, device=device)


def prefill(projected, state, weight, freqs, cache, slots, state_ids,
            cu_q, cu_k, cu_c, mapping, reverse, eps):
    out = _prepare(projected, state, weight, freqs, cache, slots, state_ids)
    sequences = state_ids.numel()
    for name, value in (('cu_q', cu_q), ('cu_k', cu_k), ('cu_c', cu_c)):
        _indices(value, sequences + 1, projected.device, name)
    _indices(mapping, slots.numel(), projected.device, 'mapping')
    if reverse is not None:
        _indices(reverse, reverse.numel(), projected.device, 'reverse')
        if reverse.numel() > projected.shape[0]:
            raise ValueError('C2 reverse index cannot exceed the gathered projection extent')
    prepare().c2_prefill(projected, state, weight, freqs, cache, slots, state_ids,
                         out, cu_q, cu_k, cu_c, mapping,
                         reverse if reverse is not None else mapping,
                         reverse is not None, eps)
    return out


def decode(projected, state, weight, freqs, cache, slots, state_ids,
           lengths, eps, *, max_query_length):
    out = _prepare(projected, state, weight, freqs, cache, slots, state_ids)
    rows = projected.shape[0]
    if slots.numel() != rows or state_ids.numel() != rows:
        raise ValueError('C2 decode metadata must match projected rows')
    if max_query_length < 1 or state.shape[1] < max_query_length + 1:
        raise ValueError('C2 state ring must hold the verification window and previous token')
    _indices(lengths, rows, projected.device, 'lengths')
    prepare().c2_decode(projected, state, weight, freqs, cache, slots, state_ids,
                        out, lengths, eps)
    return out
