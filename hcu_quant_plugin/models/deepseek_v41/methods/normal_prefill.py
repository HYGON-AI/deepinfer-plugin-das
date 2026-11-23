"""Pinned normal-MoE input and provider bindings for the existing plugin."""
import hashlib
from pathlib import Path


def prepare(model):
    from deepinfer.model_executor.models.v4_modules import mlp
    from deepinfer.model_executor.layers.layernorm import RMSNorm

    digest = hashlib.sha256(Path(mlp.__file__).read_bytes()).hexdigest()
    if digest != '2541bcc83b178a9e2f18b387b301d60111d6d603e18e2d31df38196b03d290dd':
        raise RuntimeError('Normal MoE requires the qualified upstream source')
    norms, layers = [], []
    for name, layer in model.named_modules():
        if isinstance(layer, mlp.DeepseekMoE):
            if layer.use_mega_moe or not layer.use_fp8_act or layer.swiglu_clamp_value != 10.0:
                raise ValueError('Normal MoE requires non-MegaMoE channel-FP8 experts, clamp=10')
            layers.append(name)
        norm = getattr(layer, 'ffn_layernorm', None)
        if norm is not None:
            if not isinstance(norm, RMSNorm):
                raise TypeError('Unsupported FFN normalization producer')
            norms.append((name, norm))
    if not norms or not layers:
        raise RuntimeError('No FFN producers or MoE layers found')
    for _, norm in norms:
        norm.use_fp8 = False
    return {'backend': 'sglang', 'source_sha256': digest, 'layers': layers,
            'bf16_ffn_norms': [name for name, _ in norms],
            'status': 'candidate; normal dispatch/core/whole-model qualification pending',
            'scope': 'raw BF16 to per-token FP8 dispatch; fused activation; weighted gather after down GEMM'}


def forward(layer, hidden_bf16, metadata):
    from hcu_quant_plugin.kernels.normal_prefill import routed

    if not metadata.is_prompt or layer.ep_buffer is None:
        raise RuntimeError('Normal prefill requires prompt metadata and the existing EPBuffer')
    indices, weights = layer.gate_forward(hidden_bf16, metadata)
    output = routed(hidden_bf16, indices, weights, layer.gate_up_proj_weight,
                    layer.down_proj_weight, layer.swiglu_clamp_value,
                    layer.ep_buffer.vendor, layer._eplb_layer().expert_count)
    shared = layer.shared_forward(hidden_bf16)
    if hasattr(layer, '_hcu_routed_output_scale'):
        from hcu_quant_plugin.kernels.moe_output_emu import merge

        return merge(shared, output, layer._hcu_routed_output_scale)
    return output if shared is None else shared + output
