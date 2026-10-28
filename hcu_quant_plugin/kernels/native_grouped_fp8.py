"""DeepGEMM Pair32 MoE with device-only PSUM128 to expert-tile256 packing.

Weights retain their logical [E,N,K] shape while their storage uses Pair32.
Block32 activations are explicitly requantized per token, as for native Linear.
Only valid rows are copied back; original PSUM padding is zeroed.
"""

import torch
import triton
import triton.language as tl

from hcu_adapter.kernels.grouped_gemm import group_ranges
from .native_channel_fp8 import token_quantize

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


@triton.jit
def _pack_rows(A, AS, GROUP, START, PSTART, Q, QS, INDEX, MAP,
               M: tl.constexpr, K: tl.constexpr,
               BM: tl.constexpr, BK: tl.constexpr):
    row = tl.program_id(0) * BM + tl.arange(0, BM)
    col = tl.program_id(1) * BK + tl.arange(0, BK)
    group = tl.load(GROUP + row, row < M, other=-1)
    valid = (row < M) & (group >= 0)
    safe_group = tl.maximum(group, 0)
    start = tl.load(START + safe_group)
    pstart = tl.load(PSTART + safe_group)
    destination = pstart + row - start
    value = tl.load(A + row[:, None].to(tl.int64) * K + col[None, :],
                    valid[:, None] & (col[None, :] < K), other=0)
    tl.store(Q + destination[:, None].to(tl.int64) * K + col[None, :], value,
             valid[:, None] & (col[None, :] < K))
    if tl.program_id(1) == 0:
        sf = tl.load(AS + row, valid, other=1.)
        tl.store(QS + destination, sf, valid)
        tl.store(INDEX + destination, group, valid)
        tl.store(MAP + row, tl.where(valid, destination, -1), row < M)


@triton.jit
def _unpack_rows(X, MAP, D, M: tl.constexpr, N: tl.constexpr,
                 sdm: tl.constexpr, sdn: tl.constexpr, BLOCK: tl.constexpr):
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row, col = offset // N, offset % N
    source = tl.load(MAP + row, row < M, other=-1)
    value = tl.load(X + source.to(tl.int64) * N + col,
                    (row < M) & (source >= 0), other=0.)
    tl.store(D + row.to(tl.int64) * sdm + col * sdn, value, row < M)


def prepare_rows(a, layout, groups):
    """Fixed-capacity GPU packing; no data-dependent host reads or allocation."""
    q, scale = token_quantize(a)
    m, k = q.shape
    row_group, starts, ends = group_ranges(layout, m, groups, True, 128)
    counts = (ends - starts).clamp_min(0)
    padded_counts = (counts + 255) // 256 * 256
    padded_ends = padded_counts.cumsum(0)
    padded_starts = torch.cat((padded_ends.new_zeros(1), padded_ends[:-1]))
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

    if (weight.ndim != 3 or weight.dtype != torch.float8_e4m3fn
            or scale.dtype != torch.float32 or scale.shape != (*weight.shape[:2], 1)
            or getattr(scale, 'hcu_moe_backend', None) != 'deepgemm'
            or not weight.is_contiguous() or layout.shape != (weight.shape[0],)
            or output.dtype not in (torch.bfloat16, torch.float32)
            or output.shape != (a[0].shape[0], weight.shape[1])
            or output.device != weight.device or scale.device != weight.device
            or layout.device != weight.device or a[0].device != weight.device):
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
