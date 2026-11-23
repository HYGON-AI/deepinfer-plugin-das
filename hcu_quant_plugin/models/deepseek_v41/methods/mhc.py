"""Pinned non-mega mHC call-site bindings; numerical work stays in hcu_adapter.kernels."""
import hashlib
from pathlib import Path
import sys
from hcu_quant_plugin.integrations.bindings import bind

_RUNTIME = None


def prepare_runtime():
    """Pin the loaded AITER binary, including rejection of the observed no-op build."""
    global _RUNTIME
    if _RUNTIME is None:
        from aiter.jit.core import get_module

        module = get_module('module_mhc')
        path = Path(module.__file__).resolve()
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest == 'ebceca636696d0b799bcffcd96ed5a1c485fef52905ef6e73369834538e9d376':
            raise RuntimeError(
                'This installed AITER mHC binary fails to launch on the qualified HCU runtime '
                'and leaves its output unwritten. Select the validated code-object-v5 build '
                'through AITER_JIT_DIR before starting Python. Binary: ' + str(path))
        _RUNTIME = {'module': str(path), 'sha256': digest,
                    'entry': 'aiter.ops.mhc.mhc_post',
                    'qualification': 'Binary identity only; full-model validation is separate'}
    return dict(_RUNTIME)


def install():
    from deepinfer.model_executor.models.v4_modules import hc, mhc_ops
    from hcu_quant_plugin.kernels import native_mhc
    from hcu_quant_plugin.kernels.sglang_mhc_boundary import combine, normalize

    prepare_runtime()
    if hashlib.sha256(Path(hc.__file__).read_bytes()).hexdigest() != '1dd2d2e880c28deaa77363f040c31b451d1aeedf4ea188ace6803798713e3701':
        raise RuntimeError('Full mHC binding requires the pinned upstream source')
    original_mix = mhc_ops.mhc_pre_apply_mix

    def pre(layer, residual, modules, previous_pre, cast_kwargs=None):
        if (layer.hc_mult != 4 or layer.hc_post_mult_value != 2.0
                or layer.hc_pre_eps != layer.hc_sinkhorn_eps
                or layer.hc_shifted != (previous_pre is not None)
                or modules.layer_norm.use_fp8 or cast_kwargs):
            raise ValueError('Full SGLang mHC requires mult4/post2 and raw BF16 norm consumers')
        pre_mix, post_mix, comb = native_mhc.prepared_stats(
            residual, modules.fn, modules.scale, modules.base,
            layer.hc_sinkhorn_repeat, layer.hc_norm_eps, layer.hc_sinkhorn_eps)
        selected = previous_pre.squeeze(0) if previous_pre is not None else pre_mix.unsqueeze(-1)
        value = combine(residual, selected)
        norm = modules.layer_norm
        value = normalize(value, norm.weight, norm.variance_epsilon, norm.out_scale)
        lazy = hc.HCLazyPostData(residual.unsqueeze(0), post_mix.unsqueeze(0).unsqueeze(-1),
                                comb.unsqueeze(0), pre_mix.unsqueeze(0).unsqueeze(-1)
                                if layer.hc_shifted else None)
        return value, value, lazy

    def post(x, lazy):
        return native_mhc.standalone_post(x, lazy.residual, lazy.post_layer_mix, lazy.comb_res_mix)

    bind(hc.HCLayerMixin, '_hc_pre', pre)
    bind(hc.HCLayerMixin, 'hc_post', staticmethod(post))
    for name, module in list(sys.modules.items()):
        if name.startswith('deepinfer.') and getattr(module, 'mhc_pre_apply_mix', None) is original_mix:
            bind(module, 'mhc_pre_apply_mix', native_mhc.apply_mix)
    return {'pre': 'prepared target/draft statistics, BF16 combine and LightOp RMSNorm',
            'post': 'AITER', 'final_shifted_mix': 'pinned SGLang combine'}
