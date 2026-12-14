# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

from .bindings import bind

_INSTALLED = False


def prepare(model):
    import torch
    from deepinfer.model_executor.layers.linear import ReplicatedLinear
    from deepinfer.model_executor.models.v4_modules.attn import V4Attention
    from ..kernels.compressor_projection_emu import project

    global _INSTALLED
    selected = []
    for name, layer in model.named_modules():
        if not isinstance(layer, V4Attention) or layer.kv_compress_ratio != 2:
            continue
        for field in ('current_hidden_proj', 'shared_hidden_kv_proj'):
            linear = getattr(layer, field, None)
            if linear is not None:
                selected.append((name + '.' + field, linear))
    if not selected:
        raise RuntimeError('No C2 projections found')
    for name, linear in selected:
        if (not isinstance(linear, ReplicatedLinear) or not linear.use_fp32_output
                or linear.weight.dtype != torch.bfloat16 or linear.bias is not None
                or linear.weight.shape[0] not in (32, 1024, 1056)):
            raise ValueError('Unsupported C2 projection contract: ' + name)
    if not _INSTALLED:
        original = ReplicatedLinear.apply_weight_bf16

        def apply(self, x, bias=None, out_acc=None):
            if not getattr(self, '_hcu_compressor_bf16_rounding', False):
                return original(self, x, bias, out_acc)
            if bias is not None or out_acc is not None:
                raise ValueError('C2 projection does not accept bias or accumulation')
            output = project(x.reshape(-1, x.shape[-1]), self.weight)
            aligned = self._allocate_output((*x.shape[:-1], self.output_size), output.dtype, output.device)
            aligned.copy_(output.view(*x.shape[:-1], self.output_size))
            return aligned

        bind(ReplicatedLinear, 'apply_weight_bf16', apply)
        _INSTALLED = True
    for _, linear in selected:
        linear._hcu_compressor_bf16_rounding = True
    return {'policy': 'HCU SGLang BF16 GEMM output, exposed as FP32; C2 1024-column projection independent of 32-column index weights',
            'layers': [name for name, _ in selected]}
