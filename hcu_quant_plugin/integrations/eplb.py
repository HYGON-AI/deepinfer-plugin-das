# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

def refresh(layer, global_index):
    """Register final expert storage before shuffle initialization and Graph capture."""
    from deepinfer.model_executor import eplb
    import torch

    manager = eplb.current()
    if manager is None or global_index >= manager.num_moe_layers:
        raise RuntimeError('Expected the pinned EPLB layer reference table')
    balancer, index = manager._layer_refs[global_index]
    if balancer._shuffle_initialized:
        raise RuntimeError('Cannot replace expert storage after EPLB shuffle initialization')
    weights = [layer.gate_up_proj_weight, layer.down_proj_weight]
    old = balancer._expert_weights[index]
    record = {'old_weight_shapes': [list(weight.shape) for weight in old[:2]],
              'old_weight_strides': [list(weight.stride()) for weight in old[:2]],
              'same_parameter_objects': [old[i] is weights[i] for i in range(2)],
              'allocated_before_refresh': torch.cuda.memory_allocated()}
    for weight in weights:
        if (weight.ndim != 3 or weight.dtype != torch.float8_e4m3fn
                or not weight.is_contiguous() or weight.sf.dtype != torch.float32
                or weight.sf.shape != (*weight.shape[:2], 1)
                or not getattr(weight.sf, 'hcu_channel_fp8', False)):
            raise ValueError('EPLB requires complete expert rows and matching channel scales')
    weights += [weight.sf.mT for weight in weights]
    balancer._expert_weights[index] = [weight.mT if weight.stride(-1) != 1 else weight for weight in weights]
    del old
    record['rearrangement_interval'] = balancer._rearrangement_interval
    record['weight_shapes'] = [list(weight.shape) for weight in balancer._expert_weights[index]]
    record['weight_pointers'] = [weight.data_ptr() for weight in balancer._expert_weights[index]]
    record['allocated_after_refresh'] = torch.cuda.memory_allocated()
    return record
