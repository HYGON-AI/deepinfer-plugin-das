"""Match SGLang HCU router GEMM rounding and fuse routing metadata."""
import torch
import triton
import triton.language as tl

from .tensor_contract import version

_WEIGHTS = {}
_ORIGINAL = None


def prepare(model):
    from deepinfer.model_executor.models.v4_modules.mlp import DeepseekMoE

    names = []
    for name, layer in model.named_modules():
        if isinstance(layer, DeepseekMoE) and layer.use_mega_gate:
            weight = layer.gate.weight
            _WEIGHTS[(weight.device, weight.data_ptr())] = (
                weight, version(weight))
            names.append(name)
    return {'gate_weights_registered': names,
            'math': 'SGLang HCU cublas: BF16 GEMM output rounded to BF16, then exposed as FP32 logits; FP32 weights retain FP32 GEMM'}


@triton.jit
def _map(S, W, Mask, Map, Count, I, O, Unmapped,
         N: tl.constexpr, K: tl.constexpr, RANK: tl.constexpr,
         HAS_MASK: tl.constexpr, HAS_MAP: tl.constexpr, HAS_UNMAPPED: tl.constexpr,
         S0: tl.constexpr, S1: tl.constexpr, W0: tl.constexpr, W1: tl.constexpr,
         M0: tl.constexpr, M1: tl.constexpr, CS: tl.constexpr, MS: tl.constexpr,
         I0: tl.constexpr, I1: tl.constexpr, O0: tl.constexpr, O1: tl.constexpr,
         U0: tl.constexpr, U1: tl.constexpr, BLOCK: tl.constexpr):
    off = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    row, col = off // K, off % K
    valid = row < N
    selected = tl.load(S + row * S0 + col * S1, valid, other=0).to(tl.int64)
    weight = tl.load(W + row * W0 + col * W1, valid, other=0)
    active = tl.full((BLOCK,), True, tl.int1)
    if HAS_MASK:
        active = tl.load(Mask + row * MS, valid, other=0)
    if HAS_UNMAPPED:
        tl.store(Unmapped + row * U0 + col * U1, tl.where(active, selected, -1), valid)
    if HAS_MAP:
        logical = tl.maximum(selected, 0)
        count = tl.load(Count + logical * CS, valid, other=1).to(tl.int64)
        replica = (RANK + row * 23333) % count
        selected = tl.load(Map + logical * M0 + replica * M1, valid, other=0).to(tl.int64)
    tl.store(I + row * I0 + col * I1, tl.where(active, selected, -1), valid)
    tl.store(O + row * O0 + col * O1, tl.where(active, weight, 0.), valid)


def gate(x, weight, *args, **kwargs):
    # Specialized text-model path; retain the existing provider for contracts
    # with image/fixed-routing/shared-expert outputs or unprepared draft weights.
    entry = _WEIGHTS.get((weight.device, weight.data_ptr()))
    if (entry is None or args or kwargs.get('scoring_func', 'sqrtsoftplus') != 'sqrtsoftplus'
            or kwargs.get('use_shared_as_routed') or kwargs.get('scores') is not None
            or kwargs.get('image_token_mask') is not None
            or kwargs.get('fix_routing_mask') is not None or weight.shape[0] != 384):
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

    if weight.dtype == torch.bfloat16:
        # Pinned bdb08e8 _linear_bf16_fp32_cublas deliberately preserves
        # the HCU BF16 output rounding before converting logits to FP32.
        logits = torch.mm(x.to(weight.dtype), weight.T).float()
    else:
        logits = torch.mm(x.float(), weight.float().T)
    bias = kwargs.get('bias')
    bias = torch.zeros(weight.shape[0], device=x.device) if bias is None else bias.float().contiguous()
    k = kwargs['num_topk']
    out = kwargs.get('out')
    if out is None:
        out = (torch.empty((x.shape[0], k), device=x.device, dtype=torch.int64),
               torch.empty((x.shape[0], k), device=x.device, dtype=torch.float32))
    if not x.shape[0]:
        return out
    weights, selected = lightop.moe_fused_gate_sqrtsoftplus_v41_hcu(
        logits, bias, k, 0, True, kwargs['routed_scaling_factor'], True)
    mask, mapping, counts = (kwargs.get(n) for n in ('mask', 'to_physical_map', 'logical_count'))
    unmapped = kwargs.get('unmapped_topk_idx')
    _map[(triton.cdiv(x.shape[0] * k, 256),)](
        selected, weights, mask if mask is not None else selected,
        mapping if mapping is not None else selected, counts if mapping is not None else selected,
        *out, unmapped if unmapped is not None else selected,
        x.shape[0], k, kwargs['ep_rank'], mask is not None, mapping is not None, unmapped is not None,
        *selected.stride(), *weights.stride(), *(mapping.stride() if mapping is not None else (0, 0)),
        counts.stride(0) if mapping is not None else 0, mask.stride(0) if mask is not None else 0,
        *out[0].stride(), *out[1].stride(), *(unmapped.stride() if unmapped is not None else (0, 0)), 256)
    return out


def install():
    global _ORIGINAL
    import deep_gemm

    if _ORIGINAL is None:
        _ORIGINAL = deep_gemm.bf16_mega_gate
        deep_gemm.bf16_mega_gate = gate
