# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Opt-in raw-BF16 producers for attention Dense channel-FP8 inputs.

Use existing DeepInfer switches before cache/Graph setup. Routed and shared
experts have separate contracts and are not changed by this policy.
"""
_CALLS = {}


def observe(layer, x):
    """Validate metadata only; counts include capture, not graph replays."""
    import torch

    name = getattr(layer, '_hcu_require_raw_bf16', None)
    if name is None:
        return
    if not isinstance(x, torch.Tensor) or x.dtype != torch.bfloat16:
        raise RuntimeError('Expected raw BF16 at guarded Linear: ' + name)
    shapes = _CALLS.setdefault(name, {})
    key = 'x'.join(map(str, x.shape))
    shapes[key] = shapes.get(key, 0) + 1


def usage():
    return {'scope': 'Python calls including capture; graph replay does not increment',
            'raw_bf16_calls': {name: dict(shapes) for name, shapes in _CALLS.items()}}


def prepare(model):
    from deepinfer.model_executor.models.v4_modules import attn
    from deepinfer.model_executor.layers.layernorm import RMSNorm
    from deepinfer.model_executor.models.mtp.dflash import DFlash

    changes, guards = [], []
    for name, layer in model.named_modules():
        if isinstance(layer, DFlash):
            if not isinstance(layer.projection_norm, RMSNorm):
                raise TypeError('Unsupported DSpark feature norm: ' + name)
            changes.append((name + '.projection_norm.use_fp8', layer.projection_norm, 'use_fp8', False))
            guards.append((name + '.main_kv_proj', layer.main_kv_proj))
        norm = getattr(layer, 'attn_layernorm', None)
        if norm is not None:
            if not isinstance(norm, RMSNorm):
                raise TypeError('Unsupported attention input norm: ' + name)
            changes.append((name + '.attn_layernorm.use_fp8', norm, 'use_fp8', False))
        if isinstance(layer, attn.V4AttentionBase):
            if not isinstance(layer.q_a_norm, RMSNorm):
                raise TypeError('Unsupported Q-A norm: ' + name)
            changes.append((name + '.q_a_norm.use_fp8', layer.q_a_norm, 'use_fp8', False))
            changes.append((name + '.use_fp8_einsum_output', layer, 'use_fp8_einsum_output', False))
            for field in ('q_a_kv_swa_proj', 'q_a_kv_proj', 'q_b_proj', 'out_proj'):
                linear = getattr(layer, field, None)
                if linear is not None:
                    guards.append((name + '.' + field, linear))
    if not changes or not guards:
        raise RuntimeError('No attention producers found for raw-BF16 policy')
    report = {'policy': 'attention_bf16',
              'changes': [], 'guarded_linears': [name for name, _ in guards],
              'scope': 'attention input norm, Q-A norm, Wv output; MoE/shared unchanged',
              'qualification': 'candidate; whole-model call-site and accuracy checks required'}
    # Resolve and validate every producer before changing any of them.
    for name, owner, field, value in changes:
        report['changes'].append({'field': name, 'before': getattr(owner, field), 'after': value})
    for _, owner, field, value in changes:
        setattr(owner, field, value)
    for name, linear in guards:
        linear._hcu_require_raw_bf16 = name
    return report
