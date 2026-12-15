# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

from .bindings import bind
from ..kernels import router_bridge as ops

def prepare(model):
    from deepinfer.model_executor.models.v4_modules.mlp import DeepseekMoE

    names = []
    for name, layer in model.named_modules():
        if isinstance(layer, DeepseekMoE) and getattr(layer, 'use_mega_gate', True):
            weight = layer.gate.weight
            ops._WEIGHTS[(weight.device, weight.data_ptr())] = (
                weight, ops.version(weight))
            names.append(name)
    return {'gate_weights_registered': names,
            'math': 'SGLang HCU cublas: BF16 GEMM output rounded to BF16, then exposed as FP32 logits; FP32 weights retain FP32 GEMM'}

def install():
    import deep_gemm

    if ops._ORIGINAL is None:
        ops._ORIGINAL = deep_gemm.bf16_mega_gate
        bind(deep_gemm, 'bf16_mega_gate', ops.gate)
