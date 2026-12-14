# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""DeepSeek V4.1 routing/shared-expert policy for the standalone HCU provider."""


def forward(layer, hidden, metadata):
    from hcu_quant_plugin.kernels.megamoe_dtk import routed
    from hcu_quant_plugin.kernels.megamoe_stats_triton import accumulate
    from hcu_quant_plugin.kernels.moe_output_emu import merge

    state = layer._hcu_megamoe
    buffer = state['buffers']['prefill' if metadata.is_prompt else 'decode']
    indices, weights = layer.gate_forward(hidden, metadata)
    accumulate(indices, state['counts'])
    output = routed(hidden, indices, weights, state['l1'], state['l2'],
                    buffer, state['capacity'], layer.swiglu_clamp_value,
                    graph=not metadata.is_prompt)
    shared = layer.shared_forward(hidden)
    return merge(shared, output, layer._hcu_routed_output_scale)
