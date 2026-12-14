# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import functools
import socket

from .bindings import bind
from ..kernels.expert_dispatch_emu import static_nearest
from ..kernels import router_bridge

_ORIGINAL = None
_BALANCERS = {}


def _update(balancer, entry):
    import torch

    mode = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode(0)
    try:
        layout = balancer.physical_to_logical_map.cpu().tolist()
        assignments = static_nearest(layout, balancer.logical_count.shape[1],
                                     balancer._ep_group.size(), entry['ranks_per_node'])
        selected = torch.tensor(assignments[balancer._ep_group.rank()],
                                dtype=entry['mapping'].dtype, device='cpu').unsqueeze(-1)
        entry['mapping'].copy_(selected)
        entry['updates'] += 1
    finally:
        torch.cuda.set_sync_debug_mode(mode)


def _install():
    global _ORIGINAL
    from deepinfer.model_executor import eplb

    if _ORIGINAL is not None:
        return
    original = eplb.ExpertLoadBalancer._rearrange_experts

    @functools.wraps(original)
    def rearrange(balancer):
        result = original(balancer)
        entry = _BALANCERS.get(balancer)
        if entry is not None:
            _update(balancer, entry)
        return result

    bind(eplb.ExpertLoadBalancer, '_rearrange_experts', rearrange)
    _ORIGINAL = original


def prepare(model):
    import torch
    from deepinfer.model_executor import eplb
    from deepinfer.model_executor.models.v4_modules.mlp import DeepseekMoE

    manager = eplb.current()
    if manager is None:
        return {'policy': 'sglang_static_nearest', 'groups': [], 'active': False}
    layers = [layer for layer in model.modules() if isinstance(layer, DeepseekMoE)]
    if not layers or any(not getattr(layer, 'use_mega_gate', True) or layer.use_mega_moe for layer in layers):
        raise ValueError('Static expert dispatch requires the prepared mega gate for every MoE layer')
    _install()
    groups = []
    mode = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode(0)
    try:
        for balancer in manager._load_balancers:
            if balancer not in _BALANCERS:
                group = balancer._ep_group
                hosts = [None] * group.size()
                torch.distributed.all_gather_object(hosts, socket.gethostname(), group=group)
                nodes = list(dict.fromkeys(hosts))
                ranks_per_node = len(hosts) // len(nodes)
                if hosts != [host for host in nodes for _ in range(ranks_per_node)]:
                    raise ValueError('Static nearest dispatch requires uniform contiguous node ranks')
                mapping = torch.empty((*balancer.logical_count.shape, 1),
                                      dtype=balancer.logical_to_physical_map.dtype,
                                      device=balancer.logical_to_physical_map.device)
                counts = torch.ones_like(balancer.logical_count)
                entry = {'mapping': mapping, 'counts': counts,
                         'ranks_per_node': ranks_per_node, 'updates': 0}
                _update(balancer, entry)
                _BALANCERS[balancer] = entry
                for index in range(mapping.shape[0]):
                    source = balancer.logical_to_physical_map[index]
                    router_bridge._STATIC_MAPS[(source.device, source.data_ptr())] = (
                        mapping[index], counts[index])
            entry = _BALANCERS[balancer]
            groups.append({'layers': entry['mapping'].shape[0],
                           'logical_experts': entry['mapping'].shape[1],
                           'physical_experts': balancer.physical_to_logical_map.shape[1],
                           'ranks_per_node': entry['ranks_per_node'],
                           'mapping_pointer': entry['mapping'].data_ptr(),
                           'count_pointer': entry['counts'].data_ptr()})
        router_bridge._STATIC_REQUIRED = True
    finally:
        torch.cuda.set_sync_debug_mode(mode)
    return {'policy': 'sglang_static_nearest', 'seed': 42, 'groups': groups,
            'active': True, 'refresh': 'after real expert shuffle, in place before next replay'}
