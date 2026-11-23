"""Own MegaMoE buffers and bridge batched physical counts to pinned EPLB."""
import functools
import hashlib
import os
from pathlib import Path
import socket

from .bindings import bind


_RUNTIME = None
PINS = {
    'eplb': '1b30c01b36cfc711281bd729ab5cbf09826b4ba22359573f46d96c10ea6e7260',
    'cuda_graph_runner': '9f559e88d60d057d23243852616aa9cd7264a59841d580731bec1f8cb8bd57b0',
    'dflash_cuda_graph_runner': 'e98d48d305de788a68eb899e8ae9d621ccefe8cda107dfeefe0c4ded732dbfc3',
    'mlp': '2541bcc83b178a9e2f18b387b301d60111d6d603e18e2d31df38196b03d290dd',
}


class Runtime:
    def __init__(self, provider):
        self.provider = provider
        self.buffers = {}
        self.groups = []
        self.manager = None
        self.steps = 0

    def reset_counts(self):
        for _, counts in self.groups:
            counts.zero_()

    def reduce_counts(self, manager):
        import torch.distributed as dist

        if manager is not self.manager:
            raise RuntimeError('MegaMoE counters belong to a different EPLB manager')
        for balancer, counts in self.groups:
            group = balancer._ep_group
            if group.size() > 1:
                dist.all_reduce(counts, group=group)
            local = balancer.expert_count.shape[1]
            start = group.rank() * local
            balancer.expert_count.copy_(counts[:, start:start + local])
            counts.zero_()
        self.steps += 1

    def destroy(self):
        for buffer in self.buffers.values():
            buffer.destroy()
        self.buffers.clear()
        self.groups.clear()
        self.manager = None


def install():
    global _RUNTIME
    from deepinfer.model_executor import eplb
    from deepinfer.model_executor.models.v4_modules import mlp
    from deepinfer.model_executor.parallel_utils.userbuffer import userbuffer
    from deepinfer.worker import cuda_graph_runner, dflash_cuda_graph_runner
    from deepinfer.worker.cuda_graph_runner import CudaGraphRunner
    from deepinfer.worker.dflash_cuda_graph_runner import DFlashCudaGraphRunner
    from hcu_quant_plugin.kernels.megamoe_dtk import preflight

    if _RUNTIME is not None:
        raise RuntimeError('MegaMoE may only be installed once per worker')
    if hashlib.sha256(Path(mlp.__file__).read_bytes()).hexdigest() != PINS['mlp']:
        raise RuntimeError('MegaMoE requires the pinned DeepInfer MoE lifecycle')
    for module in (eplb, cuda_graph_runner, dflash_cuda_graph_runner):
        name = module.__name__.rsplit('.', 1)[-1]
        if hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest() != PINS[name]:
            raise RuntimeError('Unqualified MegaMoE lifecycle module: ' + name)
    runtime = Runtime(preflight())
    os.environ.setdefault('K3_USE_ASM_TAIL_REDUCE', '0')
    original_step = eplb.ExpertLoadBalancerManager.step
    original_close = type(userbuffer).close

    def allocate(layer):
        if layer.use_mega_moe:
            raise RuntimeError('Upstream NVIDIA MegaMoE cannot coexist with HCU MegaMoE')
        # DeepInfer calls this during construction, before the post-load plugin.
        # The plugin allocates its buffers once after packing and releasing cache.
        layer.ep_buffer = None

    def step(manager, is_prompt):
        runtime.reduce_counts(manager)
        return original_step(manager, is_prompt)

    def close(manager):
        runtime.destroy()
        return original_close(manager)

    def capture_wrapper(original):
        @functools.wraps(original)
        def capture(*args, **kwargs):
            result = original(*args, **kwargs)
            runtime.reset_counts()
            return result
        return capture

    bind(mlp.DeepseekMoE, 'allocate_userbuffer', allocate)
    bind(eplb.ExpertLoadBalancerManager, 'step', step)
    bind(type(userbuffer), 'close', close)
    for runner in (CudaGraphRunner, DFlashCudaGraphRunner):
        bind(runner, 'capture', capture_wrapper(runner.capture))
    _RUNTIME = runtime


def prepare(model, config):
    import torch
    from deepinfer.model_executor import eplb
    from deepinfer.model_executor.models.v4_modules.mlp import DeepseekMoE
    from hcu_quant_plugin.kernels.megamoe_dtk import create_buffer, weight_pair

    runtime = _RUNTIME
    if runtime is None or runtime.manager is not None:
        raise RuntimeError('Expected a fresh installed MegaMoE runtime')
    manager = eplb.current()
    if manager is None:
        raise RuntimeError('MegaMoE requires the pinned expert layout manager')
    runtime.manager = manager
    count_tables = {}
    for balancer in manager._load_balancers:
        group = balancer._ep_group
        hosts = [None] * group.size()
        torch.distributed.all_gather_object(hosts, socket.gethostname(), group=group)
        if group.size() != 8 or len(set(hosts)) != 1:
            raise ValueError('This MegaMoE candidate requires EP8 on one node')
        counts = torch.zeros_like(balancer.physical_to_logical_map, dtype=torch.int32,
                                  device=balancer.expert_count.device)
        runtime.groups.append((balancer, counts))
        count_tables[balancer] = counts
    layers = [(name, layer) for name, layer in model.named_modules() if isinstance(layer, DeepseekMoE)]
    if len(layers) != manager.num_moe_layers:
        raise RuntimeError('MegaMoE/EPLB layer enumeration mismatch')
    records = []
    for index, (name, layer) in enumerate(layers):
        if layer.ep_buffer is not None or layer.max_num_decoding_tokens > config.decode_max_tokens:
            raise ValueError('Unexpected DeepEP allocation or insufficient MegaMoE decode capacity')
        if layer.max_num_prefilling_tokens > config.megamoe_max_tokens:
            raise ValueError('megamoe_max_tokens must cover the configured per-rank prefill limit')
        intermediate = layer.down_proj_weight.shape[-1]
        buffers = {}
        for phase, capacity in (('prefill', config.megamoe_max_tokens),
                                ('decode', config.decode_max_tokens)):
            key = (layer.ep_group, layer.num_physical_experts, layer.num_physical_topk,
                   layer.hidden_size, intermediate, capacity, config.decode_max_tokens)
            if key not in runtime.buffers:
                runtime.buffers[key] = create_buffer(
                    layer.ep_group, layer.num_physical_experts, capacity,
                    layer.num_physical_topk, layer.hidden_size, intermediate,
                    config.decode_max_tokens)
            buffers[phase] = runtime.buffers[key]
        balancer, local_index = manager._layer_refs[index]
        layer._hcu_megamoe = {
            'buffers': buffers, 'capacity': config.megamoe_max_tokens,
            'counts': count_tables[balancer][local_index],
            'l1': weight_pair(layer.gate_up_proj_weight), 'l2': weight_pair(layer.down_proj_weight),
        }
        records.append({'module': name, 'physical_experts': layer.num_physical_experts,
                        'local_experts': layer.num_local_physical_experts,
                        'topk': layer.num_physical_topk})
    return {'provider': runtime.provider, 'layers': records, 'buffers': len(runtime.buffers),
            'backend': 'normal', 'capacity': config.megamoe_max_tokens,
            'graph_capacity': config.decode_max_tokens,
            'buffer_policy': 'separate prefill and decode capacities per expert layout',
            'eplb_counts': 'device route histogram; one all-reduce per layout group per step, eager and Graph',
            'eager_capacity': 'fixed common upper bound; no per-layer CPU token synchronization',
            'status': 'candidate; CP/DP, MTP, Graph, accuracy and performance pending'}
