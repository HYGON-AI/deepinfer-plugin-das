# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""DeepGEMM Pair32 MoE with device-only PSUM128 to expert-tile256 packing.

Weights retain their logical [E,N,K] shape while their storage uses Pair32.
Unquantized activations are quantized per token, as for native Linear.
Only valid rows are copied back; original PSUM padding is zeroed.
"""

import torch
import triton
from .native_grouped_fp8_triton import _pack_rows, _unpack_rows

from hcu_adapter.kernels.grouped_gemm_triton import group_ranges
from .native_channel_fp8 import token_quantize
from .native_grouped_fp8_emu import padded_starts as compute_padded_starts

_COUNTS = {'calls': 0, 'shapes': {}}
_COMMIT = 'c9ec7b8'


def usage():
    return {**_COUNTS, 'shapes': dict(_COUNTS['shapes'])}


def pack_weight(weight, scale):
    """Loading-only packing, with explicit vendor-version and scale checks."""
    import deepgemm
    from deepgemm.version import git_hash

    if git_hash != _COMMIT:
        raise RuntimeError('Native MoE requires the explicitly qualified DeepGEMM c9ec7b8 build')
    if not torch.cuda.get_device_properties(weight.device).gcnArchName.startswith('gfx938'):
        raise RuntimeError('Native Pair32 MoE currently requires gfx938')
    if (weight.ndim != 3 or weight.dtype != torch.float8_e4m3fn
            or not weight.is_contiguous() or scale.dtype != torch.float32
            or scale.shape != (*weight.shape[:2], 1)
            or weight.shape[1] % 256 or weight.shape[2] % 128):
        raise ValueError('Unsupported Pair32 expert weight/scale contract')
    packed = deepgemm.pack_fp8_contiguous_weight(weight)
    expected = (weight.shape[0], weight.shape[2] // 64, weight.shape[1] // 32, 2, 4, 16, 16)
    if tuple(packed.shape) != expected or not packed.is_contiguous():
        raise RuntimeError('DeepGEMM returned an unexpected Pair32 weight layout')
    scale.hcu_pair32_shape = expected
    scale.hcu_moe_backend = 'deepgemm'
    return packed.view_as(weight)


def prepare_rows(a, layout, groups):
    """Fixed-capacity GPU packing; no data-dependent host reads or allocation."""
    q, scale = token_quantize(a, caller="native_grouped_fp8.prepare_rows")
    m, k = q.shape
    row_group, starts, ends = group_ranges(layout, m, groups, True, 128)
    padded_starts = compute_padded_starts(starts, ends)
    # Increasing alignment from 128 to 256 adds at most 128 rows per expert.
    capacity = triton.cdiv(m + groups * 128, 256) * 256
    packed_q = torch.zeros((capacity, k), dtype=q.dtype, device=q.device)
    packed_sf = torch.ones((capacity,), dtype=torch.float32, device=q.device)
    indices = torch.full((capacity,), -1, dtype=torch.int32, device=q.device)
    mapping = torch.empty((m,), dtype=torch.int32, device=q.device)
    _pack_rows[(triton.cdiv(m, 32), triton.cdiv(k, 256))](
        q.view(torch.uint8), scale, row_group, starts, padded_starts,
        packed_q.view(torch.uint8), packed_sf, indices, mapping, m, k, BM=32, BK=256)
    return (packed_q, packed_sf), indices, mapping


def native_grouped_gemm(a, weight, scale, output, *, layout):
    import deepgemm

    if not isinstance(a, torch.Tensor):
        raise TypeError('Native grouped GEMM requires raw BF16 or FP32 activations')
    if a.ndim != 2 or a.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError('Native grouped GEMM requires a BF16 or FP32 matrix')
    if (weight.ndim != 3 or weight.dtype != torch.float8_e4m3fn
            or scale.dtype != torch.float32 or scale.shape != (*weight.shape[:2], 1)
            or getattr(scale, 'hcu_moe_backend', None) != 'deepgemm'
            or not weight.is_contiguous() or layout.shape != (weight.shape[0],)
            or output.dtype not in (torch.bfloat16, torch.float32)
            or output.shape != (a.shape[0], weight.shape[1])
            or a.shape[1] != weight.shape[2]
            or output.device != weight.device or scale.device != weight.device
            or layout.device != weight.device or a.device != weight.device):
        raise ValueError('Unsupported native Pair32 grouped GEMM contract')
    m, n = output.shape
    if not m:
        return
    packed_a, indices, mapping = prepare_rows(a, layout, weight.shape[0])
    scratch = torch.empty((packed_a[0].shape[0], n), dtype=torch.bfloat16, device=output.device)
    deepgemm.m_grouped_fp8_gemm_nt_contiguous(
        packed_a, (weight.view(scale.hcu_pair32_shape), scale.squeeze(-1)), scratch, indices)
    _unpack_rows[(triton.cdiv(m * n, 256),)](
        scratch, mapping, output, m, n, *output.stride(), BLOCK=256)
    _COUNTS['calls'] += 1
    key = f'{weight.shape[0]}x{m}x{n}x{weight.shape[2]}:capacity{scratch.shape[0]}'
    _COUNTS['shapes'][key] = _COUNTS['shapes'].get(key, 0) + 1
