# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Install Channel-INT4 config, loader and layer hooks into DeepInfer."""

from pathlib import Path

from hcu_quant_plugin.integrations.bindings import bind

_INSTALLED = False


def _install_kv_layout_compat():
    from deepinfer.model_executor.layers.tilelang_ops.cache_common import KVCacheFormat

    if not hasattr(KVCacheFormat, 'bf16_elements'):
        KVCacheFormat.bf16_elements = property(lambda self: 0)


def _install_flash_mla_compat():
    import inspect

    import flash_mla
    from deepinfer.model_executor.layers import attention_backend
    from hcu_quant_plugin.kernels.channel_int4_emu import v41_sparse_decode

    original = attention_backend.flash_mla_with_kvcache
    parameters = inspect.signature(original).parameters
    accepted = set(parameters)
    has_var_kwargs = any(param.kind == inspect.Parameter.VAR_KEYWORD for param in parameters.values())

    def wrapped(*args, **kwargs):
        filtered = kwargs if has_var_kwargs else {key: value for key, value in kwargs.items() if key in accepted}
        cache = filtered.get('k_cache')
        if cache is not None and cache.shape[-1] in (288, 528):
            return v41_sparse_decode(
                filtered['q'],
                cache,
                filtered['indices'],
                filtered['head_dim_v'],
                filtered.get('softmax_scale'),
                attn_sink=filtered.get('attn_sink'),
                topk_length=filtered.get('topk_length'),
                extra_k_cache=filtered.get('extra_k_cache'),
                extra_indices=filtered.get('extra_indices_in_kvcache'),
                extra_topk_length=filtered.get('extra_topk_length'),
            )
        return original(*args, **filtered)

    bind(attention_backend, 'flash_mla_with_kvcache', wrapped)
    flash_mla.flash_mla_with_kvcache = wrapped


def install():
    global _INSTALLED
    if _INSTALLED:
        return
    import os
    import torch
    from deepinfer import hugging_face
    from deepinfer.hugging_face import config as hf_config
    from deepinfer.model_executor import model_loader
    from deepinfer.model_executor.layers.linear import ReplicatedLinear
    from deepinfer.model_executor.models import deepseek
    from deepinfer.model_executor.models.mtp import dflash
    from deepinfer.model_executor.models.v4_modules import attn, mlp, utils

    from hcu_quant_plugin.channel_int4_config import load_hf_model_config
    from hcu_quant_plugin.direct_int4_checkpoint import coverage_for, load_checkpoint, prepare_meta
    from hcu_quant_plugin.int4_checkpoint import require_channel_int4
    from hcu_quant_plugin.layers.channel_int4 import (
        apply_int8_linear,
        bind_int8_linear,
        is_int4_weight,
        is_int8_weight,
        merge_int8_weights,
        process_int4_experts,
    )
    from hcu_quant_plugin.models.deepseek_v41.methods.channel_int4 import (
        install_attention,
        install_engram,
        install_moe,
    )

    if os.environ.get('HCU_QUANT_CONTEXT'):
        raise RuntimeError('Channel-INT4 and Channel-FP8 plugins cannot be installed in the same process')

    original_build = model_loader.build_model_on_meta
    original_linear_init = ReplicatedLinear.__init__
    original_apply = ReplicatedLinear.apply_weight
    original_merge = utils.merge_linear_weights
    original_clone = dflash._clone_linear_weight
    original_moe = mlp.process_moe_weight

    def config(path):
        require_channel_int4(Path(path).parent)
        return load_hf_model_config(path)

    def coverage(gpt_cfg, *, hf_dir):
        if not gpt_cfg.get('hcu_channel_int4_checkpoint'):
            raise ValueError('Direct Channel-INT4 configuration is required')
        return coverage_for(gpt_cfg, hf_dir=hf_dir)

    def build(model_cfg):
        if not model_cfg.get('hcu_channel_int4_checkpoint'):
            raise ValueError('Direct Channel-INT4 configuration is required')
        return prepare_meta(original_build(model_cfg), model_cfg)

    def load(model, *, hf_dir, hf_coverage):
        require_channel_int4(hf_dir)
        return load_checkpoint(model, hf_dir=hf_dir, hf_coverage=hf_coverage)

    def linear_init(self, input_size, output_size, use_fp32_output=False, *, weight, bias=None):
        if is_int8_weight(weight):
            if use_fp32_output:
                raise ValueError('Channel-INT8 Linear does not emit FP32 outputs')
            return bind_int8_linear(self, input_size, output_size, weight=weight, bias=bias)
        if weight.element_size() == 1 and weight.dtype == torch.int8:
            raise ValueError('INT8 Linear requires directly loaded channel scales')
        return original_linear_init(self, input_size, output_size, use_fp32_output, weight=weight, bias=bias)

    def apply_weight(self, x, bias, out_acc):
        if is_int8_weight(self.weight):
            return apply_int8_linear(self, x, bias, out_acc)
        return original_apply(self, x, bias, out_acc)

    def merge(weights, dim=0):
        flags = [is_int8_weight(weight) for weight in weights]
        if any(flags):
            return merge_int8_weights(weights, dim=dim)
        return original_merge(weights, dim=dim)

    def clone(weight):
        result = original_clone(weight)
        if is_int8_weight(weight):
            result.sf = weight.sf.detach().clone()
            result.sf.hcu_channel_int8 = True
        return result

    def moe(src_w, n_experts, use_fp4=False):
        if is_int4_weight(src_w) or getattr(src_w, 'hcu_channel_int4', False):
            return process_int4_experts(src_w, n_experts, use_fp4=use_fp4)
        return original_moe(src_w, n_experts, use_fp4=use_fp4)

    bind(hf_config, 'load_hf_model_config', config)
    bind(hugging_face, 'load_hf_model_config', config)
    bind(hugging_face, 'prepare_hf_coverage', coverage)
    bind(model_loader, 'build_model_on_meta', build)
    bind(deepseek, 'build_model_on_meta', build)
    bind(model_loader, 'load_hf_checkpoint', load)
    bind(deepseek, 'load_hf_checkpoint', load)
    bind(ReplicatedLinear, '__init__', linear_init)
    bind(ReplicatedLinear, 'apply_weight', apply_weight)
    bind(utils, 'merge_linear_weights', merge)
    bind(attn, 'merge_linear_weights', merge)
    bind(dflash, 'merge_linear_weights', merge)
    bind(dflash, '_clone_linear_weight', clone)
    bind(mlp, 'process_moe_weight', moe)
    bind(deepseek, 'process_moe_weight', moe)
    install_attention()
    install_moe()
    install_engram()
    _install_kv_layout_compat()
    _install_flash_mla_compat()
    if not hasattr(model_loader, 'get_model') or not hasattr(model_loader, 'load_hf_checkpoint'):
        raise RuntimeError('Unsupported DeepInfer loading interface')
    _INSTALLED = True
