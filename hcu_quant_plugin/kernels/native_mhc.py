"""Candidate mHC stats fusion matching pinned SGLang 7b91060a dispatch.

4096 <= M <= 65536 selects LightOp compensated BF16x3; other M selects
compensated TF32. Prepared weight parts remain owned by the caller, are
allocated outside Graph capture, and must follow any weight changes.
Explicit mhc_backend=sglang_stats binds only the stats candidate;
mhc_backend=sglang also selects pinned post/combine/BF16 RMSNorm boundaries.
The default existing policy and frozen runtime snapshots are unchanged.
"""
import torch
from .tensor_contract import version


def prepare_weight(fn):
    import lightop

    if fn.dtype != torch.float32 or fn.shape != (24, 20480) or not fn.is_contiguous():
        raise ValueError('Native mHC requires contiguous FP32 weight[24,20480]')
    return {'tf32': lightop.split_tf32_hc_weight(fn),
            'bf16x3': lightop.split_bf16_hc_weight(fn)}


def mix_stats(x, parts, scale, base, iters, rms_eps, hc_eps):
    import lightop

    if not x.shape[0]:
        return (torch.empty((0, 4), dtype=torch.float32, device=x.device),
                torch.empty((0, 4), dtype=torch.float32, device=x.device),
                torch.empty((0, 4, 4), dtype=torch.float32, device=x.device))

    if 'fp32_fn' in parts:
        from .sglang_mhc_split import split_sinkhorn

        value = x.float()
        projection = (value @ parts['fp32_fn'].T) * torch.rsqrt(
            value.square().mean(-1, keepdim=True) + rms_eps)
        return split_sinkhorn(projection, scale, base, iters, hc_eps)
    if 4096 <= x.shape[0] <= 65536:
        return lightop.hc_mix_stats_sinkhorn_bf16x3(
            x, parts['bf16x3'], scale, base, iters, rms_eps, hc_eps)
    return lightop.hc_mix_stats_sinkhorn_deepgemm(
        x, parts['tf32'], scale, base, iters, rms_eps, hc_eps)


def mega_mhc(x, residual, shifted_prev_mix, post_mix, comb_res_mix, fn, mix_scales, mix_bases,
             hc_mult, hc_norm_eps, hc_pre_eps, hc_post_scale, sinkhorn_eps, num_sinkhorn_iters,
             rmsnorm_weight, rmsnorm_eps, rmsnorm_scale, new_residual, new_prev_mix, new_post_mix,
             new_comb_res_mix, y_bf16=None, y_fp8=None, y_gemm_sf=None, y_routed_sf=None,
             y_shared_sf=None, shared_sf_block_m=0, weight_parts=None,
             sglang_boundary=False):
    """SGLang compensated projection + native Sinkhorn within DeepInfer's ABI.

    sglang_boundary additionally selects pinned post/combine/BF16 RMSNorm.
    Without it, only projection and mixing statistics are replaced.
    """
    if weight_parts is None or hc_mult != 4 or hc_post_scale != 2.0 or hc_pre_eps != sinkhorn_eps:
        raise ValueError('Native mHC requires prepared mult4/post2/equal-eps contract')
    if (shifted_prev_mix is None) != (new_prev_mix is None):
        raise ValueError("Shifted mHC needs both shifted_prev_mix and new_prev_mix")
    if (y_routed_sf is None) != (y_shared_sf is None) or (y_gemm_sf is not None and y_routed_sf is not None):
        raise ValueError("FP8 output needs y_gemm_sf alone, or y_routed_sf with y_shared_sf")
    if y_shared_sf is not None:
        raise NotImplementedError("HCU mega_mhc does not write the Mega MoE shared-expert SF layout")
    if y_bf16 is None and y_fp8 is None:
        raise ValueError("mega_mhc needs at least one of y_bf16 / y_fp8")
    tokens, hidden = x.shape
    if tokens == 0:
        return
    if sglang_boundary:
        from .sglang_mhc_boundary import combine, normalize, post

        post(x, residual, post_mix, comb_res_mix, new_residual)
    else:
        trunk = x.float().unsqueeze(1) * post_mix
        trunk = trunk + torch.einsum("tij,tih->tjh", comb_res_mix, residual.float())
        new_residual.copy_(trunk)
        trunk = new_residual.float()
    norm_input = None
    if shifted_prev_mix is not None:
        norm_input = (combine(new_residual, shifted_prev_mix) if sglang_boundary else
                      (trunk * shifted_prev_mix).sum(dim=1).to(torch.bfloat16))
    pre, post, comb = mix_stats(new_residual.flatten(1), weight_parts, mix_scales,
                                mix_bases, num_sinkhorn_iters, hc_norm_eps, sinkhorn_eps)
    pre_mix = pre.unsqueeze(2)
    from .mhc_output_copy import copy_coefficients

    copy_coefficients(pre, post, comb, new_prev_mix, new_post_mix, new_comb_res_mix)
    if norm_input is None:
        norm_input = (combine(new_residual, pre_mix) if sglang_boundary else
                      (trunk * pre_mix).sum(dim=1).to(torch.bfloat16))
    if sglang_boundary:
        y = normalize(norm_input, rmsnorm_weight, rmsnorm_eps, rmsnorm_scale, out=y_bf16)
    else:
        value = norm_input.float()
        y = (value * torch.rsqrt(value.square().mean(1) + rmsnorm_eps).unsqueeze(1)
             * (rmsnorm_weight.float() * rmsnorm_scale)).to(torch.bfloat16)
    if y_bf16 is not None and y_bf16 is not y:
        y_bf16.copy_(y)
    if y_fp8 is not None:
        from hcu_adapter.kernels.lightop_ops import per_token_cast

        q, sf = per_token_cast(y, "e4m3", 32, round_sf=True, use_packed_ue8m0=True)
        y_fp8.copy_(q)
        (y_gemm_sf if y_gemm_sf is not None else y_routed_sf).copy_(sf)


_PREPARED = {}
_DRAFT = {}
_COUNTS = {'native_calls': 0, 'draft_sglang_calls': 0, 'unprepared_calls': 0,
           'sglang_boundary_calls': 0}


def prepare_model_weight(fn):
    key = (fn.device, fn.data_ptr())
    if key in _PREPARED:
        raise ValueError('mHC parameter is already prepared')
    _PREPARED[key] = (fn, version(fn), prepare_weight(fn))
    return {'shape': list(fn.shape), 'dtype': str(fn.dtype),
            'parts': ['tf32_high_residual', 'bf16_high_middle_low']}


def prepare_draft_weight(fn):
    if fn.dtype != torch.float32 or fn.shape != (24, 20480) or not fn.is_contiguous():
        raise ValueError('Draft mHC requires contiguous FP32 weight[24,20480]')
    key = (fn.device, fn.data_ptr())
    if key in _PREPARED or key in _DRAFT:
        raise ValueError('mHC parameter is already registered')
    _DRAFT[key] = (fn, version(fn), {'fp32_fn': fn})
    return {'shape': list(fn.shape), 'dtype': str(fn.dtype),
            'projection': 'SGLang FP32 torch fallback', 'sinkhorn': 'pinned SGLang TileLang'}


def provider(original, *, sglang_boundary=False):
    import functools

    @functools.wraps(original)
    def forward(*args, **kwargs):
        fn = kwargs['fn'] if 'fn' in kwargs else args[5]
        key = (fn.device, fn.data_ptr())
        entry = _PREPARED.get(key)
        draft_entry = _DRAFT.get(key)
        if draft_entry is not None:
            if version(fn) != draft_entry[1]:
                raise RuntimeError('Draft mHC weight changed after registration')
            _COUNTS['draft_sglang_calls'] += 1
            _COUNTS['sglang_boundary_calls'] += int(sglang_boundary)
            return mega_mhc(*args, **kwargs, weight_parts=draft_entry[2],
                            sglang_boundary=sglang_boundary)
        if entry is None:
            _COUNTS['unprepared_calls'] += 1
            return original(*args, **kwargs)
        if version(fn) != entry[1]:
            raise RuntimeError('mHC weight changed after native parts preparation')
        _COUNTS['native_calls'] += 1
        _COUNTS['sglang_boundary_calls'] += int(sglang_boundary)
        return mega_mhc(*args, **kwargs, weight_parts=entry[2],
                        sglang_boundary=sglang_boundary)

    return forward


def usage():
    return {**_COUNTS, 'prepared_weights': len(_PREPARED), 'draft_weights': len(_DRAFT),
            'scope': 'Python calls including Graph capture; replay does not increment'}


def prepared_stats(residual, fn, scale, base, iters, rms_eps, hc_eps):
    """Use the same prepared target/draft statistics outside mega_mhc."""
    key = (fn.device, fn.data_ptr())
    entry = _PREPARED.get(key) or _DRAFT.get(key)
    if entry is None or version(fn) != entry[1]:
        raise RuntimeError('Non-mega mHC requires unchanged prepared weights')
    _COUNTS['nonmega_pre_calls'] = _COUNTS.get('nonmega_pre_calls', 0) + 1
    return mix_stats(residual.flatten(1), entry[2], scale, base, iters, rms_eps, hc_eps)


def apply_mix(residual, pre):
    from .sglang_mhc_boundary import combine

    # Upstream final-head ABI accepts [T,4,H]; pre-layer ABI adds batch=1.
    batched = residual.ndim == 4
    if batched:
        if residual.shape[0] != 1:
            raise ValueError('Only batch=1 mHC trunks are supported')
        residual = residual.squeeze(0)
    if pre.ndim == 4:
        if pre.shape[0] != 1:
            raise ValueError('Only batch=1 mHC coefficients are supported')
        pre = pre.squeeze(0)
    result = combine(residual, pre)
    _COUNTS['standalone_combine_calls'] = _COUNTS.get('standalone_combine_calls', 0) + 1
    return result.unsqueeze(0) if batched else result


def standalone_post(x, residual, post_mix, comb):
    from .sglang_mhc_boundary import post

    output = torch.empty_like(residual.squeeze(0))
    post(x, residual.squeeze(0), post_mix.squeeze(0), comb.squeeze(0), output)
    _COUNTS['standalone_post_calls'] = _COUNTS.get('standalone_post_calls', 0) + 1
    return output
