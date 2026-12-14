# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import math


def prepare(model):
    from deepinfer.model_executor.models.v4_modules.mlp import DeepseekMoE

    layers = [(name, layer) for name, layer in model.named_modules()
              if isinstance(layer, DeepseekMoE)]
    if not layers:
        raise RuntimeError('Output routing scale requires MoE layers')
    for name, layer in layers:
        scale = layer.routed_scaling_factor
        if (layer.use_mega_moe or hasattr(layer, '_hcu_routed_output_scale')
                or not isinstance(scale, (int, float)) or not math.isfinite(scale) or scale <= 0):
            raise ValueError('Unsupported output routing scale contract: ' + name)
    for _, layer in layers:
        layer._hcu_routed_output_scale = float(layer.routed_scaling_factor)
        layer.routed_scaling_factor = 1.0
    return {'placement': 'after DeepEP combine, fused with shared addition',
            'layers': {name: layer._hcu_routed_output_scale for name, layer in layers}}
