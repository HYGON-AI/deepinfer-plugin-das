# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""BF16 Wv projection with the pinned fused-attention activation layout."""

import torch


def wv_einsum(expr, a, b, output, c=None, recipe=(1, 1, 32), epilogue=None):
    from hcu_adapter.kernels.gemm_emu import dequantize_fp8
    from hcu_adapter.kernels.quant_emu import per_token_cast

    if expr != 'bhr,hdr->bhd' or c is not None or epilogue is not None or recipe != (1, 1, 32):
        raise ValueError('Unsupported BF16 Wv einsum contract')
    x, sf = a
    weight, marker = b
    if (x.ndim != 3 or weight.ndim != 3 or weight.dtype != torch.bfloat16
            or not getattr(marker, 'hcu_bf16_wv', False)
            or x.shape[1] != weight.shape[0] or x.shape[2] != weight.shape[2]):
        raise ValueError('BF16 Wv shape, dtype or dispatch marker mismatch')
    decoded = dequantize_fp8(x.transpose(0, 1), sf.transpose(0, 1), 1, 32, torch.bfloat16)
    result = torch.bmm(decoded, weight.transpose(1, 2)).transpose(0, 1)
    if not isinstance(output, tuple):
        output.copy_(result)
        return
    q, scales = per_token_cast(result.reshape(x.shape[0], -1), 'e4m3', 32,
                               use_tma_aligned_col_major_sf=True, round_sf=True,
                               use_packed_ue8m0=True)
    output[0].copy_(q.view_as(output[0]))
    output[1].copy_(scales)
