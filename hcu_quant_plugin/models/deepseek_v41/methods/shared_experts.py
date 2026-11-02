"""Shared expert input policy, independent of routed-expert transport."""
import hashlib
from pathlib import Path


class WithRawBF16(tuple):
    """Keep the original routed pair and its existing unquantized sibling."""

    def __new__(cls, packed, raw):
        obj = super().__new__(cls, packed)
        obj.raw_bf16 = raw
        return obj


def attach_raw(hidden, raw):
    return WithRawBF16(hidden, raw) if isinstance(hidden, tuple) else raw


def prepare(model):
    from deepinfer.model_executor.models.v4_modules import mlp

    digest = hashlib.sha256(Path(mlp.__file__).read_bytes()).hexdigest()
    if digest != '2541bcc83b178a9e2f18b387b301d60111d6d603e18e2d31df38196b03d290dd':
        raise RuntimeError('Shared input policy requires the qualified MoE source')
    layers = [(name, layer) for name, layer in model.named_modules()
              if isinstance(layer, mlp.DeepseekMoE) and layer.has_shared]
    if not layers or any(layer.use_mega_moe or layer.swiglu_clamp_value != 10.0
                         for _, layer in layers):
        raise RuntimeError('Shared policy requires non-MegaMoE experts with clamp=10')
    for name, layer in layers:
        layer.shared_gate_up_proj._hcu_require_raw_bf16 = name + '.shared_gate_up_proj'
        layer.shared_down_proj._hcu_require_raw_bf16 = name + '.shared_down_proj'
    return {'policy': 'sglang_bf16', 'modules': [name for name, _ in layers],
            'source_sha256': digest, 'qualification': 'native SGLang fused provider; combined model acceptance pending',
            'scope': 'BF16 sibling to shared gate/up; BF16 SwiGLU to shared down; routed input controlled by the combined prefill/decode policies'}


def forward(layer, hidden, out_acc=None):
    if not layer.has_shared:
        return None
    from hcu_quant_plugin.kernels.shared_activation_cpp import activate

    raw = hidden.raw_bf16 if isinstance(hidden, WithRawBF16) else hidden
    gate_up = layer.shared_gate_up_proj(raw)
    value = activate(gate_up, layer.swiglu_clamp_value)
    return layer.shared_down_proj(value, out_acc=out_acc)
