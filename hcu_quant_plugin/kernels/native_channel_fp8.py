"""Native DTK FP8 GEMMs with explicit block32-to-token activation adaptation.

The independent plugin retains channel-scaled checkpoint weights. Native GEMM
uses token-scaled activations, so already quantized block32 inputs undergo one
additional requantization. This is an explicit numerical policy of this backend.
"""

import torch
import triton
import triton.language as tl

from hcu_adapter.kernels.grouped_gemm import _e4m3, _ue8m0

_COUNTS = {'calls': 0, 'block32_requant_calls': 0, 'raw_quant_calls': 0,
           'accumulator_calls': 0, 'bf16_output_calls': 0, 'shapes': {}}


def usage():
    return {**_COUNTS, 'shapes': dict(_COUNTS['shapes'])}


@triton.jit
def _token_quant(X, XS, Q, S, K: tl.constexpr, sxm: tl.constexpr,
                 sxk: tl.constexpr, ssm: tl.constexpr, ssk: tl.constexpr,
                 PACKED: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    x = tl.load(X + row.to(tl.int64) * sxm + col * sxk, col < K, other=0)
    if PACKED:
        word = tl.load(XS + row * ssm + (col // 128) * ssk, col < K, other=0)
        exponent = (word >> ((col // 32 % 4) * 8)) & 255
        value = _e4m3(x.to(tl.int32)) * _ue8m0(exponent)
    else:
        value = x.to(tl.float32)
    value = tl.where(col < K, value, 0.)
    amax = tl.maximum(tl.max(tl.abs(value), 0), 1.e-12)
    scale = amax / 448.
    z = tl.minimum(tl.abs(value / scale), 448.)
    # Software E4M3 FN RNE avoids depending on gfx938's FNUZ cast semantics.
    bits = z.to(tl.int32, bitcast=True)
    exp = ((bits >> 23) & 255) - 127
    units = z * tl.exp2(3. - tl.maximum(exp, -6).to(tl.float32))
    lower = tl.floor(units)
    fraction = units - lower
    rounded = lower.to(tl.int32) + ((fraction > .5) | ((fraction == .5) & ((lower.to(tl.int32) & 1) != 0))).to(tl.int32)
    code = tl.where(exp >= -6, (exp + 6) * 8, 0) + rounded
    sign = (value.to(tl.int32, bitcast=True) >> 24) & 128
    tl.store(Q + row.to(tl.int64) * K + col, (code | sign).to(tl.uint8), col < K)
    tl.store(S + row, scale)


@triton.jit
def _finish(X, C, D, M: tl.constexpr, N: tl.constexpr,
            scm: tl.constexpr, scn: tl.constexpr, sdm: tl.constexpr,
            sdn: tl.constexpr, ADD: tl.constexpr,
            BLOCK: tl.constexpr):
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row, col = offset // N, offset % N
    valid = row < M
    value = tl.load(X + offset, valid, other=0)
    if ADD:
        value += tl.load(C + row * scm + col * scn, valid, other=0).to(tl.float32)
    tl.store(D + row * sdm + col * sdn, value, row < M)


def token_quantize(x):
    """Quantize rows to token FP8/FP32 SF.

    Raw BF16 uses SGLang's LightOp provider. FP32 and packed block32 retain
    their existing software path; block32 requantization is still a distinct
    numerical policy and is not claimed to match quantization from raw BF16.
    """
    packed = isinstance(x, tuple)
    data, sf = x if packed else (x, None)
    if data.ndim != 2 or not data.is_cuda or data.shape[1] <= 0:
        raise ValueError('Native FP8 activation must be a nonempty-width HCU matrix')
    m, k = data.shape
    if packed:
        if data.dtype != torch.float8_e4m3fn or sf.dtype != torch.int32 or sf.shape != (m, k // 128) or k % 128 or sf.device != data.device:
            raise ValueError('Expected block32 FP8 and packed UE8M0 activation scales')
    elif data.dtype not in (torch.bfloat16, torch.float32):
        raise TypeError('Unquantized native activation must be BF16 or FP32')
    q = torch.empty((m, k), dtype=torch.float8_e4m3fn, device=data.device)
    scale = torch.empty((m,), dtype=torch.float32, device=data.device)
    if m and not packed and data.dtype == torch.bfloat16:
        # Use the exact SGLang HCU provider instead of reproducing its
        # finite-precision conversion in a separate software path.
        from lightop.quant import per_token_quant_fp8

        per_token_quant_fp8(data.contiguous(), out_q=q, out_scale=scale.view(m, 1))
        return q, scale
    if m:
        _token_quant[(m,)](data.view(torch.uint8) if packed else data,
                            sf if packed else scale, q.view(torch.uint8), scale, k,
                            *data.stride(), *(sf.stride() if packed else (0, 0)),
                            PACKED=packed, BLOCK=triton.next_power_of_2(k), num_warps=8)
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
    _COUNTS['block32_requant_calls' if isinstance(x, tuple) else 'raw_quant_calls'] += 1
    _COUNTS['accumulator_calls'] += int(accumulator is not None)
    _COUNTS['bf16_output_calls'] += int(dtype == torch.bfloat16)
    key = f'{m}x{n}x{weight.shape[1]}'
    _COUNTS['shapes'][key] = _COUNTS['shapes'].get(key, 0) + 1
