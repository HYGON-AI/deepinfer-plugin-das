# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""INT8 Linear and packed INT4 expert execution for DeepInfer."""

import torch
from torch import nn

from hcu_quant_plugin.kernels.channel_int4_emu import expert_w4a8, linear_int8


def mark_int8(scale):
    scale.hcu_channel_int8 = True
    return scale


def mark_int4(scale):
    scale.hcu_channel_int4 = True
    return scale


def is_int8_weight(weight):
    return weight.dtype == torch.int8 and getattr(getattr(weight, 'sf', None), 'hcu_channel_int8', False)


def is_int4_weight(weight):
    return weight.dtype == torch.int32 and getattr(getattr(weight, 'sf', None), 'hcu_channel_int4', False)


def bind_int8_linear(layer, input_size, output_size, *, weight, bias=None):
    from deepinfer.model_executor.utils import reconstruct_param

    if not is_int8_weight(weight):
        raise ValueError('INT8 Linear requires a directly loaded channel scale')
    if tuple(weight.shape) != (output_size, input_size):
        raise ValueError(f'INT8 Linear shape {tuple(weight.shape)} != {(output_size, input_size)}')
    if tuple(weight.sf.shape) != (output_size, 1):
        raise ValueError(f'INT8 Linear scale shape {tuple(weight.sf.shape)} != {(output_size, 1)}')
    torch.nn.Module.__init__(layer)
    layer.input_size = input_size
    layer.output_size = output_size
    layer.use_fp32_output = False
    layer.weight = reconstruct_param(weight)
    if bias is None:
        layer.register_parameter('bias', None)
    else:
        layer.bias = bias


def apply_int8_linear(layer, x, bias=None, out_acc=None):
    if bias is not None:
        raise NotImplementedError('Channel-INT8 Linear bias is not used by this checkpoint')
    if not isinstance(x, torch.Tensor):
        raise TypeError('Channel-INT8 Linear expects BF16/FP32 activations, not a packed FP8 pair')
    if not is_int8_weight(layer.weight):
        raise ValueError('Channel-INT8 Linear is missing its scale')
    leading = x.shape[:-1]
    projected = linear_int8(x.reshape(-1, layer.input_size), layer.weight, layer.weight.sf)
    output_dtype = x.dtype if x.dtype in (torch.bfloat16, torch.float16, torch.float32) else torch.bfloat16
    projected = projected.to(output_dtype).reshape(*leading, layer.output_size)
    if out_acc is None:
        if hasattr(layer, '_allocate_output'):
            out = layer._allocate_output((*leading, layer.output_size), output_dtype, x.device)
            out.copy_(projected)
            return out
        return projected
    if tuple(out_acc.shape) != (*leading, layer.output_size):
        raise ValueError('INT8 Linear accumulator shape mismatch')
    out_acc.copy_(projected)
    return out_acc


def merge_int8_weights(weights, dim=0):
    if dim != 0 or not weights or not all(is_int8_weight(weight) for weight in weights):
        raise ValueError('Only complete INT8 row concatenation is supported')
    gathered = nn.Parameter(torch.cat(list(weights), dim=0), requires_grad=False)
    gathered.sf = mark_int8(torch.cat([weight.sf for weight in weights], dim=0))
    for weight in weights:
        weight.sf.untyped_storage().resize_(0)
        weight.untyped_storage().resize_(0)
    return gathered


def process_int4_experts(src_w, n_experts, use_fp4=False):
    from deepinfer.model_executor.utils import reconstruct_param

    if use_fp4 or not is_int4_weight(src_w):
        raise ValueError('MoE requires directly loaded packed Channel-INT4 experts')
    if src_w.ndim != 3 or src_w.shape[0] != n_experts:
        raise ValueError(f'Packed INT4 experts must be [E,N,K/8], got {tuple(src_w.shape)}')
    if tuple(src_w.sf.shape) != (*src_w.shape[:2], 1):
        raise ValueError(f'Packed INT4 scales must be [E,N,1], got {tuple(src_w.sf.shape)}')
    return reconstruct_param(src_w)


def apply_int4_expert(value, gate_up, down, *, swiglu_limit=10.0):
    if not is_int4_weight(gate_up) or not is_int4_weight(down):
        raise ValueError('Expert apply requires packed INT4 weights')
    gate_up_scale, down_scale = gate_up.sf, down.sf
    if gate_up.ndim == 3:
        if gate_up.shape[0] != 1 or down.shape[0] != 1:
            raise ValueError('Reference expert apply currently takes a single expert')
        gate_up, down = gate_up[0], down[0]
        gate_up_scale, down_scale = gate_up_scale[0], down_scale[0]
    hidden = gate_up.shape[0] // 2
    return expert_w4a8(
        value,
        gate_up[:hidden],
        gate_up_scale[:hidden],
        gate_up[hidden:],
        gate_up_scale[hidden:],
        down,
        down_scale,
        swiglu_limit=swiglu_limit,
    )
