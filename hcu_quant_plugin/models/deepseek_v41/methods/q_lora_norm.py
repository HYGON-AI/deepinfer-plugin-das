# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Bind only the model's Q-LoRA norms to the pinned SGLang HCU boundary."""


def bind(norm):
    from hcu_quant_plugin.kernels.sglang_mhc_boundary import normalize

    if getattr(norm, '_hcu_sglang_q_norm', False):
        raise RuntimeError('Q-LoRA norm was already bound')
    if norm.use_fp8 or norm.out_scale != 1.0:
        raise ValueError('Q-LoRA requires raw BF16, unit-scale norm')
    original = norm.forward

    def forward(x, *args, **kwargs):
        if args or kwargs:
            return original(x, *args, **kwargs)
        return normalize(x.contiguous(), norm.weight, norm.variance_epsilon, 1.0)

    norm.forward = forward
    norm._hcu_sglang_q_norm = True
    return {'provider': 'bdb08e8 RMSNorm.forward_hip op.rms_norm_opt, BF16 input/output'}
