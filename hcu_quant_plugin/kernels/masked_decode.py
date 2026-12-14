# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Native per-token FP8 masked MoE and one process-wide DeepEP LL buffer.

The opt-in path takes BF16 normalized input, quantizes in DeepEP, keeps expert
rows throughout both GEMMs, and applies routing weights exactly once in combine.
This differs numerically from the block32/weighted-SwiGLU contiguous reference.
"""

import torch

_STATE = None
_COUNTS = {'dispatch': 0, 'masked_gemm': 0, 'activation': 0, 'combine': 0, 'shapes': {}}


def usage():
    return {**_COUNTS, 'shapes': dict(_COUNTS['shapes']),
            'layout': None if _STATE is None else _STATE['layout']}


def prepare(group, hidden, experts, topk, max_tokens):
    """Collective, loading-time allocation; never allocate another LL runtime."""
    global _STATE
    from deep_ep import Buffer

    layout = (group.size(), hidden, experts, topk, max_tokens)
    if _STATE is not None:
        if _STATE['group'] is not group or _STATE['layout'] != layout:
            raise RuntimeError('All masked decode layers must share one compatible DeepEP LL buffer')
        return
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError('Prepare the LL buffer before graph capture')
    if group.size() != 8 or experts % group.size() or hidden != 5120 or topk not in (6, 8):
        raise ValueError(f'The masked LL candidate requires EP8/H5120/topk6-or-8; got {layout}')
    size = Buffer.get_low_latency_rdma_size_hint(max_tokens, hidden, group.size(), experts, num_topk=topk)
    buffer = Buffer(group, num_rdma_bytes=size, low_latency_mode=True,
                    num_qps_per_rank=experts // group.size(), explicitly_destroy=True)
    _STATE = {'group': group, 'layout': layout, 'buffer': buffer, 'rdma_bytes': size,
              'shared_stream': torch.cuda.Stream()}


def shared_stream():
    if _STATE is None:
        raise RuntimeError('Prepare the shared-expert stream before Graph capture')
    return _STATE['shared_stream']


def destroy():
    global _STATE
    if _STATE is not None:
        _STATE['buffer'].destroy()
        _STATE = None


def grouped(a, weight, masked_m, expected_m):
    import deepgemm

    q, sf = a
    scale = weight.sf
    if (q.dtype != torch.float8_e4m3fn or sf.dtype != torch.float32
            or q.ndim != 3 or sf.numel() != q.shape[0] * q.shape[1]
            or masked_m.dtype != torch.int32 or masked_m.shape != (q.shape[0],)
            or getattr(scale, 'hcu_moe_backend', None) != 'deepgemm'
            or q.shape[0] != weight.shape[0] or q.shape[2] != weight.shape[2]):
        raise ValueError('Masked GEMM requires E4M3 FN, token FP32 scales and Pair32 weights')
    # Match the pinned HCU runner: only masked_m valid rows are consumed.
    output = torch.empty((*q.shape[:2], weight.shape[1]), dtype=torch.bfloat16, device=q.device)
    deepgemm.m_grouped_fp8_gemm_nt_masked(
        (q, sf.reshape(q.shape[:2])),
        (weight.view(scale.hcu_pair32_shape), scale.squeeze(-1)),
        output, masked_m, expected_m)
    _COUNTS['masked_gemm'] += 1
    return output


def activate(gate_up, masked_m, clamp_value):
    """Fused LightOp masked clamp/SwiGLU/token FP8; no routing weight here."""
    from lightop.fuse_silu_mul_quant import fuse_silu_mul_fp8_quant_ep

    e, m, _ = gate_up.shape
    # Match HCU DeepEPMoE: BF16 input, native input-dtype clamp/activation.
    # Do not introduce an FP32 promotion or override the vendor launch hint.
    q, sf = fuse_silu_mul_fp8_quant_ep(
        gate_up, fp8type=0, tokens_per_expert=masked_m,
        limit=clamp_value)
    _COUNTS['activation'] += 1
    return q, sf.reshape(e, m)


def draft_routes(indices, weights, local_experts, wire_local_experts, wire_topk):
    if local_experts > wire_local_experts or weights.shape[1] > wire_topk:
        raise ValueError('Draft physical capacity exceeds the shared LL allocation')
    mapped = torch.where(indices >= 0,
                         indices // local_experts * wire_local_experts + indices % local_experts, -1)
    padding = (indices.shape[0], wire_topk - indices.shape[1])
    return (torch.cat((mapped, indices.new_full(padding, -1)), dim=1),
            torch.cat((weights, weights.new_zeros(padding)), dim=1))


def routed(x, indices, weights, gate_up_weight, down_weight, clamp_value, stats=None, *, draft=False):
    if _STATE is None:
        raise RuntimeError('LL runtime was not prepared at model loading')
    size, hidden, experts, topk, limit = _STATE['layout']
    logical_topk = 3 if draft else topk
    local_experts = gate_up_weight.shape[0] if draft else experts // size
    if draft and (size != 8 or hidden != 5120 or local_experts > experts // size):
        raise ValueError('Draft expert rows must fit the target LL rank capacity')
    if (x.ndim != 2 or x.dtype != torch.bfloat16 or not x.is_contiguous()
            or x.shape[1] != hidden or x.shape[0] > limit
            or indices.shape != (x.shape[0], logical_topk) or indices.dtype != torch.int64
            or weights.shape != indices.shape or weights.dtype != torch.float32
            or gate_up_weight.shape[0] != local_experts or down_weight.shape[0] != local_experts):
        raise ValueError('Decode input exceeds the qualified LL layout')
    if draft:
        indices, weights = draft_routes(indices, weights, local_experts, experts // size, topk)
    buffer = _STATE['buffer']
    recv, count, handle, event, hook = buffer.low_latency_dispatch(
        x, indices, weights, limit, experts, quant_type=2,
        quant_group_size=0, fp8_round_scale=False,
        async_finish=False, return_recv_hook=False)
    _COUNTS['dispatch'] += 1
    active_count = count[:local_experts]
    if stats is not None:
        stats.add_(active_count)
    active_recv = (recv[0][:local_experts], recv[1][:local_experts])
    expected = max(1, (x.shape[0] * logical_topk + local_experts - 1) // local_experts)
    up = grouped(active_recv, gate_up_weight, active_count, expected)
    down = grouped(activate(up, active_count, clamp_value), down_weight, active_count, expected)
    if draft:
        # Combine's handle uses the target wire layout. No route addresses the
        # inactive expert suffix, so its uninitialized rows must never be read.
        wire_down = torch.empty((*recv[0].shape[:2], hidden), dtype=down.dtype, device=down.device)
        wire_down[:local_experts].copy_(down)
        down = wire_down
    out, event, hook = buffer.low_latency_combine(
        down, indices, weights, handle, zero_copy=False,
        async_finish=False, return_recv_hook=False)
    _COUNTS['combine'] += 1
    key = f'{x.shape[0]}x{hidden}:experts{size * local_experts}:wire_experts{experts}:capacity{recv[0].shape[1]}'
    _COUNTS['shapes'][key] = _COUNTS['shapes'].get(key, 0) + 1
    return out
