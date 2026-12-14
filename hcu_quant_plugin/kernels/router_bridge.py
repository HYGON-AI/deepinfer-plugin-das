# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Match SGLang HCU router GEMM rounding and fuse routing metadata."""
import torch
import triton
from .router_bridge_triton import _map

from .tensor_contract import version

_WEIGHTS = {}
_ORIGINAL = None
_STATIC_MAPS = {}
_STATIC_REQUIRED = False


def gate(x, weight, *args, **kwargs):
    # Specialized text-model path; retain the existing provider for contracts
    # with fixed-routing/shared-expert outputs or unprepared weights. Image
    # selection, valid-token masking and physical mapping share one kernel.
    entry = _WEIGHTS.get((weight.device, weight.data_ptr()))
    if (entry is None or args or kwargs.get('scoring_func', 'sqrtsoftplus') != 'sqrtsoftplus'
            or kwargs.get('use_shared_as_routed') or kwargs.get('scores') is not None
            or kwargs.get('fix_routing_mask') is not None or weight.shape[0] not in (128, 384)):
        return _ORIGINAL(x, weight, *args, **kwargs)
    if entry[0] is not weight or entry[1] != version(weight):
        raise RuntimeError('Prepared gate weight changed after model loading')
    force = kwargs.get('force_random')
    if isinstance(force, torch.Tensor):
        if force.dtype != torch.bool or force.shape != (x.shape[0],):
            raise ValueError('Routing metadata requires a boolean vector per token')
    elif force is not None and force is not False:
        raise NotImplementedError('Forced random routing is not supported')
    import lightop

    from .router_bridge_emu import logits as compute_logits

    logits = compute_logits(x, weight)
    bias = kwargs.get('bias')
    bias = torch.zeros(weight.shape[0], device=x.device) if bias is None else bias.float().contiguous()
    k = kwargs['num_topk']
    out = kwargs.get('out')
    if out is None:
        out = (torch.empty((x.shape[0], k), device=x.device, dtype=torch.int64),
               torch.empty((x.shape[0], k), device=x.device, dtype=torch.float32))
    if not x.shape[0]:
        return out
    def route(correction):
        if weight.shape[0] == 128:
            from hcu_adapter.kernels.draft_router_triton import sqrtsoftplus_topk

            return sqrtsoftplus_topk(logits, correction, k, kwargs['routed_scaling_factor'])
        return lightop.moe_fused_gate_sqrtsoftplus_v41_hcu(
            logits, correction, k, 0, True, kwargs['routed_scaling_factor'], True)

    weights, selected = route(bias)
    image = kwargs.get('image_token_mask')
    image_weights, image_selected = weights, selected
    if image is not None:
        image_weights, image_selected = route(kwargs['image_bias'].float().contiguous())
        if image_weights.stride() != weights.stride() or image_selected.stride() != selected.stride():
            raise ValueError('Image and text routing layouts must agree')
    mask, mapping, counts = (kwargs.get(n) for n in ('mask', 'to_physical_map', 'logical_count'))
    if mapping is not None and _STATIC_REQUIRED:
        entry = _STATIC_MAPS.get((mapping.device, mapping.data_ptr()))
        if entry is None:
            raise RuntimeError('Static expert dispatch table was not prepared for this layer')
        mapping, counts = entry
    unmapped = kwargs.get('unmapped_topk_idx')
    _map[(triton.cdiv(x.shape[0] * k, 256),)](
        selected, weights, image_selected, image_weights, image if image is not None else selected,
        mask if mask is not None else selected,
        mapping if mapping is not None else selected, counts if mapping is not None else selected,
        *out, unmapped if unmapped is not None else selected,
        x.shape[0], k, kwargs['ep_rank'], mask is not None, mapping is not None, unmapped is not None,
        image is not None, image.stride(0) if image is not None else 0,
        *selected.stride(), *weights.stride(), *(mapping.stride() if mapping is not None else (0, 0)),
        counts.stride(0) if mapping is not None else 0, mask.stride(0) if mask is not None else 0,
        *out[0].stride(), *out[1].stride(), *(unmapped.stride() if unmapped is not None else (0, 0)), 256)
    return out
