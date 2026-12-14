# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Bind the target sampler to the pinned SGLang LM-head rounding boundary."""
import sys
from hcu_quant_plugin.integrations.bindings import bind

_INSTALLED = False


def install():
    global _INSTALLED
    if not _INSTALLED:
        from deepinfer.model_executor.layers import sampler_utils
        from hcu_quant_plugin.kernels.sglang_lm_head_emu import logits

        original = sampler_utils.get_logits
        for name, module in list(sys.modules.items()):
            if name.startswith('deepinfer.') and getattr(module, 'get_logits', None) is original:
                bind(module, 'get_logits', logits)
        bind(sampler_utils, 'get_logits', logits)
        _INSTALLED = True
    return {'provider': 'torch.mm BF16 output then FP32 logits',
            'reference': 'bdb08e8 LogitsProcessor default HCU unquantized LM head',
            'scope': 'target-only, enable_lm_head_fp32=False'}
