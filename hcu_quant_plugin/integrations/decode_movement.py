# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

from .bindings import bind
from ..kernels import decode_movement as ops

def install():
    from hcu_adapter.kernels import compress_emu as compress, fused_transform

    if ops._ORIGINAL_COMPRESS is None:
        ops._ORIGINAL_COMPRESS = compress.compress_decode
        ops._ORIGINAL_ROPE = fused_transform._rope
        bind(compress, 'compress_decode', ops.compress_decode)
        bind(fused_transform, '_rope', ops.rope)
    return {'pair_pool': 'SGLang FP32 arithmetic, two kernels with deterministic ring writes',
            'rotary_table': 'zero-copy view of shared cos/sin storage; original fallback otherwise'}
