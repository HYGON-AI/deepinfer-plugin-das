# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

from .bindings import bind

_INSTALLED = False
_FUSED_ROPE = None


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
