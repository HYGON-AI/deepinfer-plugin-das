# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""SGLang HCU normal MoE contract: per-token FP8, Pair32, weighted gather.

The explicit prefill path reuses the already allocated normal DeepEP buffer.
It does not use the masked low-latency buffer or capture a normal dispatch.
"""
import torch
import triton
from .normal_prefill_triton import _count_experts

from .native_channel_fp8 import token_quantize

_COUNTS = {'dispatch': 0, 'scatter': 0, 'gemm': 0, 'activation': 0,
           'gather': 0, 'combine': 0}


def usage():
    return dict(_COUNTS)


def expert_core(q, scale, indices, weights, counts, gate_weight, down_weight, limit):
    """Post-dispatch computation, using the same vendor operators as SGLang."""
    import deepgemm
    from lightop import moe
    from lightop.fuse_silu_mul_quant import fuse_silu_mul_fp8_quant

    local_experts, gate_width, hidden = gate_weight.shape
    if (q.ndim != 2 or q.dtype != torch.float8_e4m3fn or q.shape[1] != hidden
            or scale.dtype != torch.float32 or scale.numel() != q.shape[0]
            or indices.dtype != torch.int64 or weights.dtype != torch.float32
            or indices.shape != weights.shape or indices.shape[0] != q.shape[0]
            or indices.shape[1] > 16 or limit != 10.0
            or len(counts) != local_experts or any(n < 0 or n % 256 for n in counts)
            or down_weight.shape != (local_experts, hidden, gate_width // 2)):
        raise ValueError('Normal MoE requires aligned per-token FP8 dispatch and clamp=10')
    for weight in (gate_weight, down_weight):
        if (weight.dtype != torch.float8_e4m3fn
                or getattr(weight.sf, 'hcu_moe_backend', None) != 'deepgemm'):
            raise ValueError('Normal MoE requires prepared Pair32 channel-FP8 weights')
    total = sum(counts)
    if total == 0:
        return torch.zeros(q.shape, dtype=torch.bfloat16, device=q.device)
    packed_q = torch.empty((total, hidden), dtype=q.dtype, device=q.device)
    packed_scale = torch.empty((total, 1), dtype=torch.float32, device=q.device)
    m_indices = torch.full((total,), -1, dtype=torch.int32, device=q.device)
    output_index = torch.full(indices.shape, -1, dtype=torch.int32, device=q.device)
    counts_gpu = torch.tensor(counts, dtype=torch.int32, device='cpu', pin_memory=True).to(
        q.device, non_blocking=True)
    moe.ep_scatter(q, scale.reshape(-1, 1), indices, None, counts_gpu,
                   packed_q, packed_scale, m_indices, output_index, local_experts, 256)
    _COUNTS['scatter'] += 1
    gate_up = torch.empty((total, gate_width), dtype=torch.bfloat16, device=q.device)
    deepgemm.m_grouped_fp8_gemm_nt_contiguous(
        (packed_q, packed_scale.reshape(-1)),
        (gate_weight.view(gate_weight.sf.hcu_pair32_shape), gate_weight.sf.squeeze(-1)),
        gate_up, m_indices)
    activation, activation_scale = fuse_silu_mul_fp8_quant(gate_up, fp8type=0, limit=limit)
    _COUNTS['activation'] += 1
    down = torch.empty((total, hidden), dtype=torch.bfloat16, device=q.device)
    deepgemm.m_grouped_fp8_gemm_nt_contiguous(
        (activation, activation_scale.reshape(-1)),
        (down_weight.view(down_weight.sf.hcu_pair32_shape), down_weight.sf.squeeze(-1)),
        down, m_indices)
    _COUNTS['gemm'] += 2
    output = torch.empty(q.shape, dtype=torch.bfloat16, device=q.device)
    moe.ep_gather(down, indices, weights, output_index, None, output)
    _COUNTS['gather'] += 1
    return output


def routed(x, indices, weights, gate_weight, down_weight, limit, buffer, expert_count):
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError('Normal prefill uses eager dispatch; decode must use masked LL')
    if x.dtype != torch.bfloat16 or x.ndim != 2:
        raise ValueError('Normal dispatch requires raw BF16 activations')
    indices = indices.to(torch.int64).contiguous()
    weights = weights.contiguous()
    q, scale = token_quantize(x, caller="normal_prefill.routed")
    experts = gate_weight.shape[0] * buffer.group.size()
    per_rank, per_rdma, per_expert, rank_mask, event = buffer.get_dispatch_layout(
        indices, experts, async_finish=False)
    recv, recv_ids, recv_weights, counts, handle, event = buffer.dispatch(
        (q, scale.reshape(-1, 1)), topk_idx=indices, topk_weights=weights,
        num_tokens_per_rank=per_rank, num_tokens_per_rdma_rank=per_rdma,
        num_tokens_per_expert=per_expert, is_token_in_rank=rank_mask,
        expert_alignment=256, async_finish=False)
    _COUNTS['dispatch'] += 1
    # Padded dispatch counts cannot be used as actual load-balancing counts.
    local = gate_weight.shape[0]
    if recv_ids.numel():
        _count_experts[(triton.cdiv(recv_ids.numel(), 256),)](
            recv_ids, expert_count, recv_ids.numel(), recv_ids.shape[1],
            *recv_ids.stride(), local, triton.next_power_of_2(local + 1), 256)
    output = expert_core(*recv, recv_ids, recv_weights, counts, gate_weight, down_weight, limit)
    combined, _, event = buffer.combine(output, handle, async_finish=False)
    _COUNTS['combine'] += 1
    return combined
