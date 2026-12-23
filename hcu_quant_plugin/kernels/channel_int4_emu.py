# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Torch Channel-INT4 / INT8 numerical helpers.

Packing matches compressed-tensors: signed INT4 is stored as offset-8 unsigned
nibbles, low nibble first, eight values per INT32 word. Activations use
per-token INT8 with absmax / 127.5.
"""

import torch


def unpack_int4(packed, columns):
    if packed.dtype != torch.int32 or packed.ndim < 1:
        raise ValueError('packed INT4 weights must be INT32')
    if columns <= 0 or packed.shape[-1] * 8 < columns:
        raise ValueError(f'packed width {tuple(packed.shape)} cannot cover {columns} columns')
    shifts = torch.arange(8, device=packed.device, dtype=torch.int64) * 4
    unsigned = ((packed.to(torch.int64).unsqueeze(-1) >> shifts) & 15).flatten(-2)
    return (unsigned[..., :columns] - 8).to(torch.int8)


def dequant_channel_int4(packed, scale, columns):
    codes = unpack_int4(packed, columns).to(torch.float32)
    if scale.shape[:-1] != packed.shape[:-1] or scale.shape[-1] != 1:
        raise ValueError(f'INT4 channel scale shape {tuple(scale.shape)} does not match {tuple(packed.shape)}')
    return codes * scale.to(torch.float32)


def dequant_channel_int8(weight, scale):
    if weight.dtype != torch.int8 or scale.shape != (*weight.shape[:-1], 1):
        raise ValueError('INT8 channel weights need INT8 values and [N, 1] scales')
    return weight.to(torch.float32) * scale.to(torch.float32)


def token_int8(value):
    if value.ndim < 1 or value.numel() == 0:
        raise ValueError('activation must be a non-empty tensor')
    source = value.to(torch.float32)
    scale = source.abs().amax(-1, keepdim=True) / 127.5
    scale = torch.where(scale == 0, torch.finfo(torch.float32).eps, scale)
    codes = (source / scale).clamp(-128, 127).round().to(torch.int8)
    return codes, scale


def linear_int8(value, weight, scale):
    codes, act_scale = token_int8(value)
    restored = codes.to(torch.float32) * act_scale
    return restored @ dequant_channel_int8(weight, scale).T


def linear_int4(value, packed, scale):
    codes, act_scale = token_int8(value)
    restored = codes.to(torch.float32) * act_scale
    weight = dequant_channel_int4(packed, scale, value.shape[-1])
    return restored @ weight.T


def expert_w4a8(value, gate_packed, gate_scale, up_packed, up_scale, down_packed, down_scale,
                *, swiglu_limit=10.0):
    gate = linear_int4(value, gate_packed, gate_scale)
    up = linear_int4(value, up_packed, up_scale)
    if swiglu_limit is not None:
        gate = gate.clamp(max=swiglu_limit)
        up = up.clamp(-swiglu_limit, swiglu_limit)
    hidden = torch.nn.functional.silu(gate) * up
    return linear_int4(hidden, down_packed, down_scale)


def grouped_wv(context, wv_weight):
    grouped = context.reshape(context.shape[0], wv_weight.shape[0], wv_weight.shape[-1])
    return torch.einsum('thr,hdr->thd', grouped, wv_weight)


def v41_sparse_decode(
    q,
    k_cache,
    indices,
    head_dim_v,
    softmax_scale,
    attn_sink=None,
    topk_length=None,
    extra_k_cache=None,
    extra_indices=None,
    extra_topk_length=None,
):
    from hcu_adapter.kernels.mla_attention_emu import _dequant_main_cache_rows

    if q.ndim != 4 or indices.ndim != 3:
        raise ValueError('V4.1 sparse decode expects q[B,S,H,D] and indices[B,S,K]')
    batch, seqlen, heads, dim = q.shape
    if batch == 0 or seqlen == 0:
        return (
            q.new_zeros((batch, seqlen, heads, head_dim_v)),
            torch.full((batch, heads, seqlen), -torch.inf, device=q.device),
        )

    def gather(cache, idx, length):
        loc = idx.reshape(batch * seqlen, -1).long()
        valid = (loc >= 0) & (loc < cache.shape[0] * cache.shape[1])
        if length is not None:
            lengths = length.reshape(-1).long()
            if lengths.numel() == 1:
                lengths = lengths.expand(batch * seqlen)
            valid = valid & (torch.arange(loc.shape[-1], device=loc.device)[None, :] < lengths[:, None])
        rows = torch.where(valid, loc, 0)
        kv = _dequant_main_cache_rows(cache, rows)
        kv = torch.nan_to_num(kv, nan=0.0)
        return kv, valid

    kv, valid = gather(k_cache, indices, topk_length)
    if extra_k_cache is not None:
        extra_kv, extra_valid = gather(extra_k_cache, extra_indices, extra_topk_length)
        kv = torch.cat((kv, extra_kv), 1)
        valid = torch.cat((valid, extra_valid), 1)
    queries = q.float().reshape(batch * seqlen, heads, dim)
    scale = dim ** -0.5 if softmax_scale is None else softmax_scale
    scores = torch.bmm(queries, kv.transpose(1, 2)) * scale
    scores = scores.masked_fill(~valid[:, None, :], float('-inf'))
    lse = torch.logsumexp(scores, dim=-1)
    lonely = lse == float('-inf')
    weights = torch.exp(scores - lse.unsqueeze(-1))
    weights = weights.masked_fill(lonely.unsqueeze(-1), 0.0)
    out = torch.bmm(weights, kv[..., :head_dim_v])
    if attn_sink is not None:
        sink = attn_sink.reshape(-1).float()
        out = out * (1.0 / (1.0 + torch.exp(sink[None, :] - lse))).unsqueeze(-1)
    out = out.masked_fill(lonely.unsqueeze(-1), 0.0).to(q.dtype)
    lse = lse.masked_fill(lonely, float('inf'))
    return out.view(batch, seqlen, heads, head_dim_v), lse.view(batch, heads, seqlen)


def restore_engram_bf16(values, packed_sf):
    if values.dtype != torch.float8_e4m3fn or packed_sf.dtype != torch.int32:
        raise TypeError('Engram restore expects E4M3 values and packed INT32 scales')
    width = values.shape[-1]
    if width % 32 or packed_sf.shape[-1] * 128 != width:
        raise ValueError('Engram restore scale layout does not match the fetched rows')
    exponents = packed_sf.contiguous().view(torch.uint8).reshape(*packed_sf.shape[:-1], -1)
    scales = torch.pow(2.0, exponents.to(torch.int32) - 127).to(torch.float32)
    restored = values.to(torch.float32).unflatten(-1, (-1, 32)) * scales.unsqueeze(-1)
    return restored.flatten(-2).to(torch.bfloat16)
