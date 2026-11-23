import hashlib
from pathlib import Path

from .bindings import bind

_INSTALLED = False
_FUSED_ROPE = None
_SOURCE_SHA256 = '9da68b1c8ac2eeab6a331e0ce91bfae241c7ea3ebddc897a3abf3d933e70dc94'


def install(*, fused_rope=False):
    global _INSTALLED, _FUSED_ROPE
    if _INSTALLED:
        if fused_rope != _FUSED_ROPE:
            raise RuntimeError('Vision policy is already installed with a different RoPE provider')
        return
    from deepinfer.model_executor.models.vision_encoder import vit, mlp_projector as projector
    from ..kernels import vision_policy_emu as kernels

    rotary = kernels.rotary
    if fused_rope:
        from ..kernels.vision_policy_triton import rotary

    if hashlib.sha256(Path(vit.__file__).read_bytes()).hexdigest() != _SOURCE_SHA256:
        raise RuntimeError('Vision policy requires the qualified DeepInfer ViT source')
    if hashlib.sha256(Path(projector.__file__).read_bytes()).hexdigest() != '5691a4861bdc55f0c692bd0807ec70c1b794a243f1ed824bdb5cd93440e69ac7':
        raise RuntimeError('Vision policy requires the qualified DeepInfer projector source')
    original_projector_init = projector.MlpProjector.__init__
    original_init = vit.VisionTransformer.__init__

    def initialize(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self.rope_table = kernels.rope_table(vit.EMBED_DIM // vit.NUM_HEADS // 2,
                                             vit.MAX_GRID_SIZE, 10000.0,
                                             self.rope_table.device)

    def initialize_projector(self, *args, **kwargs):
        original_projector_init(self, *args, **kwargs)
        first = self.layers[0]
        replacement = kernels.ProjectorLinear(first.in_features, first.out_features,
                                               bias=first.bias is not None,
                                               device='meta', dtype=first.weight.dtype)
        replacement.weight, replacement.bias = first.weight, first.bias
        replacement.train(first.training)
        self.layers[0] = replacement

    for name, implementation in [('_linear', kernels.linear), ('_norm', kernels.norm),
                                  ('norm', kernels.final_norm), ('swiglu_forward', kernels.swiglu),
                                  ('apply_rotary', rotary)]:
        bind(vit, name, implementation)
    bind(vit.VisionTransformer, '__init__', initialize)
    bind(projector.MlpProjector, '__init__', initialize_projector)
    _FUSED_ROPE = fused_rope
    _INSTALLED = True
