# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""SGLang V4 quantization with directly readable native SWA256/C1-256/C2-128 storage.

Internal record: 448 E4M3 bytes, 64 BF16 values, seven UE8M0 bytes + pad.
Data and scales are written into separate native page regions.
Indexer caches are intentionally outside this module.
"""
import torch
import triton
from .sglang_kv_cache_triton import _store, _load_segments, _unpack_native

from .native_pages_triton import main_page_tokens


def validate(cache):
    if (cache.dtype != torch.uint8 or cache.ndim != 4 or cache.shape[2:] != (1, 584)
            or cache.stride(-1) != 1 or cache.stride(1) != 584 or not cache.is_cuda):
        raise ValueError('Expected plugin V4 logical uint8 cache [P,S,1,584]')


def quantize(x):
    from lightop import quant

    if x.dtype != torch.bfloat16 or x.shape[-1] != 512 or not x.is_cuda:
        raise ValueError('SGLang V4 quantization requires BF16 [...,512]')
    if not x.numel():
        return (torch.empty((0,448),dtype=torch.uint8,device=x.device),
                torch.empty((0,64),dtype=torch.bfloat16,device=x.device),
                torch.empty((0,7),dtype=torch.uint8,device=x.device))
    return quant.quantize_nope_fp8_rope_bf16_pack(x.reshape(-1,512).contiguous(), 1e-8)


def roundtrip(x):
    data, rope, scale = quantize(x)
    scale = scale.reshape(-1,7).to(torch.int32).bitwise_left_shift(23).view(torch.float32)
    nope = data.view(torch.float8_e4m3fn).float().reshape(-1,7,64) * scale.unsqueeze(-1)
    return torch.cat((nope.flatten(1).to(torch.bfloat16), rope.reshape(-1,64)),1).reshape(x.shape)


def store(x, cache, slots, *, row_mapping=None):
    validate(cache)
    if (slots.ndim != 1 or slots.dtype not in (torch.int32, torch.int64)
            or slots.device != cache.device or x.device != cache.device):
        raise ValueError('KV slots must match the input rows and cache device')
    if row_mapping is not None:
        if (row_mapping.shape != slots.shape
                or row_mapping.dtype not in (torch.int32, torch.int64)
                or row_mapping.device != cache.device
                or x.numel() // 512 < slots.shape[0]):
            raise ValueError('KV row_mapping must match slots and index into input rows')
        x = x.reshape(-1, 512).index_select(0, row_mapping.long())
    n = x.numel() // 512
    if slots.shape != (n,):
        raise ValueError('KV slots must match the input rows and cache device')
    data, rope, scales = quantize(x)
    data = data.view(torch.uint8).reshape(n,448)
    rope = rope.reshape(n,64).view(torch.uint8)
    scales = scales.reshape(n,7)
    if n:
        _store[(n,)](data,rope,scales,slots,cache,n,cache.shape[0],cache.shape[1],
                     cache.stride(0),data.stride(0),rope.stride(0),scales.stride(0),
                     slots.stride(0),main_page_tokens(cache.shape[1]),
                     triton.cdiv(main_page_tokens(cache.shape[1])*584,576)*576,num_warps=4)


def load(cache, segments, total_k, out=None):
    validate(cache)
    if (segments.dtype != torch.int32 or segments.ndim != 2 or segments.shape[1] != 4
            or not segments.is_contiguous() or segments.device != cache.device or total_k < 0):
        raise ValueError('Expected contiguous int32 segments[N,4] on cache device')
    if out is None:
        out = torch.empty((total_k,512),dtype=torch.bfloat16,device=cache.device)
    if (out.numel() != total_k*512 or out.dtype != torch.bfloat16
            or not out.is_contiguous() or out.device != cache.device):
        raise ValueError('Expected contiguous BF16 output with total_k*512 elements')
    if segments.shape[0] and total_k:
        _load_segments[(segments.shape[0],cache.shape[1])](
            cache,segments,out,cache.shape[0],cache.shape[1],cache.stride(0),total_k,main_page_tokens(cache.shape[1]),
            triton.cdiv(main_page_tokens(cache.shape[1])*584,576)*576,num_warps=4)
    return out.reshape(total_k,512)


def store_native(packed, cache, slots):
    """Copy native page-size-one payloads into owned token records, without requantization."""
    validate(cache)
    n = packed.shape[0]
    if (packed.dtype != torch.uint8 or packed.shape != (n, 1152)
            or slots.shape != (n,) or slots.dtype not in (torch.int32, torch.int64)
            or packed.device != cache.device or slots.device != cache.device):
        raise ValueError('Native SWA payload/slots do not match owned storage')
    if n:
        _store[(n,)](packed, packed[:, 448:576], packed[:, 576:583], slots,
                     cache, n, cache.shape[0], cache.shape[1], cache.stride(0),
                     packed.stride(0), packed.stride(0), packed.stride(0),
                     slots.stride(0), main_page_tokens(cache.shape[1]),
                     triton.cdiv(main_page_tokens(cache.shape[1])*584,576)*576, num_warps=4)


def native_roundtrip(packed):
    """Expose the already-quantized SWA rows to CP and BF16 prefill attention."""
    out = torch.empty((packed.shape[0], 512), dtype=torch.bfloat16, device=packed.device)
    if packed.shape[0]:
        _unpack_native[(packed.shape[0],)](packed, out, packed.stride(0), num_warps=4)
    return out
