# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import functools

from .bindings import bind
from ..kernels.eplb_transfer_emu import stage_maps

_ORIGINAL = None


def install():
    global _ORIGINAL
    if _ORIGINAL is not None:
        return
    from deepinfer.model_executor import eplb

    original = eplb.expert_model_parallel_shuffle_inplace

    @functools.wraps(original)
    def staged(origin_global_experts_indices, experts_weight,
               current_global_experts_indices, ep):
        origin, target = stage_maps(origin_global_experts_indices,
                                    current_global_experts_indices)
        return original(origin, experts_weight, target, ep)

    bind(eplb, 'expert_model_parallel_shuffle_inplace', staged)
    _ORIGINAL = original
