"""Standalone HCU FP8 MegaMoE provider; no framework or model ownership."""
import hashlib
from pathlib import Path


SOURCE_PINS = {
    '__init__.py': '103a3067f7a146060f21964b2c86566a1618ca13ebd406f26f5169cad1b03bf7',
    'opt.py': '3d329475ef06dcd29410dbec26ccaf909b65c2fa391fcab698b9eee67b26ee79',
    'dcu_megamoe_opt/v3_config.py': '919dd3470794da671d48a5797f4e87e63edbf471ac689494dc50c0f84d7ea6b0',
    'dcu_megamoe_opt/v3_layout.py': '54524cce679ba3197c9e206536b4b3f368b9831ae0f84b9f3bd8ff183f284117',
}


def preflight(*, check_quantization=True):
    import importlib.metadata
    import megamoe
    import torch
    from megamoe.dcu_megamoe_opt.v3_config import staged_pack5_dims_supported

    root = Path(megamoe.__file__).parent
    for name, expected in SOURCE_PINS.items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected:
            raise RuntimeError('Unqualified MegaMoE source: ' + name)
    for name in ('flatten_pack5_weight', 'get_symm_buffer_for_mega_moe', 'fp8_w8a8_mega_moe'):
        if not callable(getattr(megamoe, name, None)):
            raise RuntimeError('Missing MegaMoE interface: ' + name)
    graph_modules = ('megamoe.dcu_megamoe_opt.K1_fused.k1_fused_ext',
                     'megamoe.dcu_megamoe_opt.K3_fused.k3_fused_ext')
    for name in graph_modules:
        module = importlib.import_module(name)
        if not getattr(module, 'graph_parameter_updates', False):
            raise RuntimeError('MegaMoE requires the per-layer Graph argument fix: ' + name)
    if check_quantization:
        from lightop.quant import per_token_quant_fp8
    else:
        from lightop.op import per_token_quant_fp8
    if not callable(per_token_quant_fp8) or not staged_pack5_dims_supported(hidden=5120, intermediate_hidden=2304):
        raise RuntimeError('Required channel-FP8 quantization or model geometry unavailable')
    return {'module': str(root), 'version': importlib.metadata.version('megamoe'),
            'torch': torch.__version__, 'source_pins': SOURCE_PINS,
            'graph_parameter_updates': list(graph_modules),
            'quantization_check': 'Python wrapper import' if check_quantization else
                                  'native symbol only; Python wrapper import requires GPU and is pending',
            'status': 'import and API checks only; GPU qualification pending'}


def pack_weights(gate_up, down):
    import megamoe
    from megamoe.dcu_megamoe_opt.v3_config import staged_pack5_dims_supported

    experts, rows, hidden = gate_up.shape
    intermediate = down.shape[-1]
    if (down.shape != (experts, hidden, intermediate) or rows != 2 * intermediate
            or not staged_pack5_dims_supported(hidden=hidden, intermediate_hidden=intermediate)):
        raise ValueError('Unsupported MegaMoE grouped expert geometry')
    for weight in (gate_up, down):
        if getattr(weight.sf, 'hcu_megamoe_pack5', False):
            raise RuntimeError('MegaMoE expert weights must be packed exactly once')
        shape = weight.shape
        packed = megamoe.flatten_pack5_weight(weight.contiguous())
        if packed.shape != (experts, weight.numel() // experts) or not packed.is_contiguous():
            raise RuntimeError('MegaMoE pack5 must preserve independent contiguous expert rows')
        # EPLB retains the parameter and scale storage; each expert row moves
        # in place. Runtime views and captured graphs reference that same storage.
        weight.data = packed.view(shape)
        weight.sf.hcu_megamoe_pack5 = True
    return {'layout': 'unified_pack5', 'local_experts': experts,
            'hidden': hidden, 'intermediate': intermediate,
            'eplb_storage': 'canonical parameters and channel scales; no repacking after shuffle'}


def create_buffer(group, experts, capacity, topk, hidden, intermediate, graph_capacity):
    import megamoe

    from megamoe.dcu_megamoe_opt.v3_config import staged_v3_capability_supported

    if not staged_v3_capability_supported(
            quant='fp8', backend='normal', num_ranks=group.size(), num_experts=experts,
            num_topk=topk, hidden=hidden, intermediate_hidden=intermediate):
        raise ValueError('Unsupported MegaMoE rank/expert/top-k geometry')
    return megamoe.get_symm_buffer_for_mega_moe(
        group, experts, capacity, topk, hidden, intermediate,
        use_fp8_dispatch=True, activation='swiglu',
        cuda_graph_max_tokens_per_rank=graph_capacity)


def weight_pair(weight):
    if not getattr(weight.sf, 'hcu_megamoe_pack5', False):
        raise RuntimeError('MegaMoE requires prepared pack5 weights')
    return {'unified': (weight.view(weight.shape[0], -1), weight.sf.squeeze(-1))}


def routed(hidden, indices, weights, l1, l2, buffer, capacity, clamp, *, graph):
    import megamoe
    import torch
    from lightop.quant import per_token_quant_fp8

    rows = hidden.shape[0]
    if torch.cuda.is_current_stream_capturing() and not graph:
        raise RuntimeError('MegaMoE prefill is not a captured-graph path')
    limit = int(buffer.cuda_graph_max_tokens_per_rank) if graph else capacity
    if (rows > limit or hidden.dtype != torch.bfloat16 or hidden.ndim != 2
            or not hidden.is_contiguous() or indices.shape != weights.shape
            or indices.shape[0] != rows):
        raise ValueError('Invalid MegaMoE input or token capacity exceeded')
    if rows:
        per_token_quant_fp8(hidden, dtype=buffer.x.dtype, out_q=buffer.x[:rows],
                           out_scale=buffer.x_sf[:rows].view(rows, 1))
        buffer.topk_idx[:rows].copy_(indices)
        buffer.topk_weights[:rows].copy_(weights)
    if graph:
        # Captured bucket rows include padding; the gate marks padded routes -1.
        # This write is captured, so target/draft graphs cannot inherit an eager
        # request's token count in their shared symmetric buffer.
        buffer.cuda_graph_num_tokens.fill_(rows)
    output = torch.empty((limit if graph else rows, hidden.shape[1]),
                         device=hidden.device, dtype=torch.bfloat16)
    kwargs = {'graph': True} if graph else {'capacity_num_tokens': capacity}
    # Empty local ranks still enter the peer barriers. Capacity is identical on
    # every rank, even for uneven DP batches and compacted CP tails.
    megamoe.fp8_w8a8_mega_moe(
        output, l1, l2, buffer, cumulative_local_expert_recv_stats=None,
        activation_clamp=clamp, fast_math=True, megamoe_backend='normal', **kwargs)
    return output[:rows]
