# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

from .bindings import bind
from ..kernels import sglang_indexer_quant_triton as ops

def install():
    from hcu_adapter.kernels import fused_transform

    if ops._ORIGINAL is None:
        ops._ORIGINAL = fused_transform.quantize_groups
        bind(fused_transform, 'quantize_groups', ops.quantize_groups)
    return {'provider': 'bdb08e8 _quantize_fp4_indexer_kernel RNE=True',
            'scope': 'BF16 contiguous head128, block32 UE8M0; other formats retain provider'}
