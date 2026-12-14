# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Native DTK channel-FP8 GEMMs consuming unquantized activation tensors."""

import torch
import triton
from .native_channel_fp8_triton import _token_quant, _finish

_COUNTS = {'calls': 0, 'raw_quant_calls': 0,
           'accumulator_calls': 0, 'bf16_output_calls': 0, 'shapes': {}}


def usage():
    return {**_COUNTS, 'shapes': dict(_COUNTS['shapes'])}


def token_quantize(x, *, caller='native_channel_fp8.token_quantize'):
    if not isinstance(x, torch.Tensor):
        raise TypeError(caller + ': packed activation input is disabled; the producer must return BF16 or FP32')
    data = x
    if (data.ndim != 2 or not data.is_cuda or data.shape[1] <= 0
            or data.dtype not in (torch.bfloat16, torch.float32)):
        raise ValueError(caller + ': expected a BF16 or FP32 HCU matrix with nonempty width')
    m, k = data.shape
    q = torch.empty((m, k), dtype=torch.float8_e4m3fn, device=data.device)
    scale = torch.empty((m,), dtype=torch.float32, device=data.device)
    if m and data.dtype == torch.bfloat16:
        # Use the exact SGLang HCU provider instead of reproducing its
        # finite-precision conversion in a separate software path.
        from lightop.quant import per_token_quant_fp8

        per_token_quant_fp8(data.contiguous(), out_q=q, out_scale=scale.view(m, 1))
        return q, scale
    if m:
        _token_quant[(m,)](data, q.view(torch.uint8), scale, k, *data.stride(),
                            BLOCK=triton.next_power_of_2(k), num_warps=8)
    return q, scale


def native_gemm(x, weight, scale, output, *, accumulator=None):
    import deepgemm

    m, n = output.shape
    if (weight.ndim != 2 or weight.dtype != torch.float8_e4m3fn
            or scale.dtype != torch.float32 or tuple(scale.shape) != (n, 1)
            or weight.shape[0] != n or output.dtype not in (torch.bfloat16, torch.float32)
            or output.device != weight.device or scale.device != weight.device
            or not weight.is_contiguous() or weight.shape[1] % 128 or n % 16):
        raise ValueError('Unsupported native Dense channel-FP8 GEMM contract')
    if not m:
        return
    a = token_quantize(x)
    if a[0].shape != (m, weight.shape[1]) or a[0].device != weight.device:
        raise ValueError('Native activation and output shapes/devices disagree')
    c = output if accumulator is None else accumulator
    if c.shape != output.shape or c.device != output.device:
        raise ValueError('Native accumulator must match output shape and device')
    # Match SGLang's BF16 native output when no C accumulation is requested.
    # FP32 output selects a different, slow hipBLASLt kernel for large M.
    # Keep FP32 scratch for C so addition still precedes the single BF16 cast.
    dtype = output.dtype if accumulator is None else torch.float32
    direct = accumulator is None and output.is_contiguous()
    scratch = output if direct else torch.empty((m, n), dtype=dtype, device=output.device)
    deepgemm.fp8_gemm(a, (weight, scale.reshape(n)), scratch)
    if not direct:
        _finish[(triton.cdiv(m * n, 256),)](scratch, c, output, m, n,
                                           *c.stride(), *output.stride(),
                                           ADD=accumulator is not None, BLOCK=256)
    _COUNTS['calls'] += 1
    _COUNTS['raw_quant_calls'] += 1
    _COUNTS['accumulator_calls'] += int(accumulator is not None)
    _COUNTS['bf16_output_calls'] += int(dtype == torch.bfloat16)
    key = f'{m}x{n}x{weight.shape[1]}'
    _COUNTS['shapes'][key] = _COUNTS['shapes'].get(key, 0) + 1
