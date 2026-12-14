# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Layer ownership and dispatch; numerical work belongs to plugin hcu_adapter.kernels."""

import time


def _bind_weight(parameter, *, grouped):
    import torch

    expected = (*parameter.shape[:-1], 1)
    scale = getattr(parameter, 'sf', None)
    if (parameter.ndim != (3 if grouped else 2)
            or parameter.dtype != torch.float8_e4m3fn
            or not getattr(scale, 'hcu_channel_fp8', False)
            or scale.dtype != torch.float32 or tuple(scale.shape) != expected):
        raise ValueError('Expected directly loaded channel-FP8 weight and FP32 scales')
    return {'mode': 'direct_checkpoint', 'shape': list(parameter.shape),
            'dtype': str(parameter.dtype), 'scale_shape': list(scale.shape),
            'scale_dtype': str(scale.dtype),
            'bytes': parameter.numel() * parameter.element_size() + scale.numel() * scale.element_size(),
            'requantized': False, 'host_conversion_seconds': 0.0}


class ChannelFP8LinearMethod:
    def __init__(self, backend='triton'):
        if backend not in ('triton', 'deepgemm'):
            raise ValueError('Unsupported channel-FP8 Linear backend')
        self.backend = backend
        self.python_dispatch_calls = 0

    def process_weights_after_loading(self, layer):
        record = _bind_weight(layer.weight, grouped=False)
        layer._hcu_channel_method = self
        return record

    def apply(self, layer, x, bias=None, out_acc=None):
        import torch
        from deepinfer.model_executor.layers.linear import get_fp8_cast_params
        from tile_kernels.quant import per_token_cast
        from hcu_quant_plugin.kernels.grouped_channel_fp8_triton import channel_gemm

        if self.backend == 'deepgemm' and not isinstance(x, torch.Tensor):
            name = getattr(layer.weight, '_hcu_channel_input_name', type(layer).__name__)
            raise TypeError(name + ': packed activation is disabled at ChannelFP8LinearMethod.apply')
        if bias is not None:
            raise NotImplementedError('Quantized Linear bias is not supported by the pinned upstream contract')
        if isinstance(x, torch.Tensor) and self.backend == 'triton':
            x = per_token_cast(x, **get_fp8_cast_params())
        data = x[0] if isinstance(x, tuple) else x
        shape = (*data.shape[:-1], layer.output_size)
        output = layer._allocate_output(shape, torch.bfloat16, data.device) if out_acc is None else out_acc
        if not layer._has_aligned_output_stride(output):
            raise ValueError('Channel-FP8 output must retain the upstream output alignment')
        self.python_dispatch_calls += 1
        if self.backend == 'deepgemm':
            from hcu_quant_plugin.kernels.native_channel_fp8 import native_gemm

            native_gemm(x, layer.weight, layer.weight.sf, layer._flatten_output(output),
                        accumulator=None if out_acc is None else layer._flatten_output(out_acc))
        else:
            channel_gemm(x, layer.weight, layer.weight.sf, layer._flatten_output(output),
                         accumulator=None if out_acc is None else layer._flatten_output(out_acc))
        return output


class ChannelFP8MoEMethod:
    def __init__(self, backend='triton'):
        if backend not in ('triton', 'deepgemm', 'megamoe'):
            raise ValueError('Unsupported channel-FP8 MoE backend')
        self.backend = backend

    def process_weights_after_loading(self, layer):
        if layer.use_mega_moe or not layer.use_fp8_act:
            raise NotImplementedError('Initial channel-FP8 MoE supports the EPBuffer FP8 activation path')
        records = {}
        for name in ('gate_up_proj_weight', 'down_proj_weight'):
            weight = getattr(layer, name)
            records[name] = _bind_weight(weight, grouped=True)
            if self.backend == 'deepgemm':
                from hcu_quant_plugin.kernels.native_grouped_fp8 import pack_weight

                started = time.perf_counter()
                weight.data = pack_weight(weight, weight.sf)
                records[name].update(backend='deepgemm', packed_shape=list(weight.sf.hcu_pair32_shape),
                                     packing_host_enqueue_seconds=time.perf_counter() - started)
        if self.backend == 'megamoe':
            from hcu_quant_plugin.kernels.megamoe_dtk import pack_weights

            records['megamoe'] = pack_weights(layer.gate_up_proj_weight, layer.down_proj_weight)
        layer.use_fp4_weight = False
        layer.mma_type = 'fp8xfp8'
        layer._hcu_channel_method = self
        return records

    @staticmethod
    def apply_grouped(a, b, output, layout):
        weight, scale = b
        if getattr(scale, 'hcu_moe_backend', None) == 'deepgemm':
            from hcu_quant_plugin.kernels.native_grouped_fp8 import native_grouped_gemm

            native_grouped_gemm(a, weight, scale, output, layout=layout)
        else:
            from hcu_quant_plugin.kernels.grouped_channel_fp8_triton import channel_gemm

            channel_gemm(a, weight, scale, output, layout=layout)


class BF16WvMethod:
    def process_weights_after_loading(self, layer):
        import torch

        weight = layer.wv_weight
        if weight.dtype != torch.bfloat16 or not getattr(getattr(weight, 'sf', None), 'hcu_bf16_wv', False):
            raise ValueError('Expected directly loaded BF16 Wv weight')
        return {'mode': 'direct_checkpoint', 'shape': list(weight.shape),
                'dtype': str(weight.dtype), 'bytes': weight.numel() * weight.element_size(),
                'requantized': False, 'host_conversion_seconds': 0.0}
