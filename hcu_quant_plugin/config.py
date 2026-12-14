# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Explicit policy for the independent DeepInfer quantization plugin."""

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class ChannelFP8Config:
    linear_backend: str = 'triton'
    moe_backend: str = 'triton'
    decode_backend: str = 'contiguous'
    prefill_backend: str = 'existing'
    decode_max_tokens: int = 32
    indexer_logits_dtype: str = 'fp32'
    enable_dspark: bool = False
    draft_decode_backend: str = 'masked_ll'
    attention_backend: str = 'existing'
    dense_input_policy: str = 'existing'
    shared_input_policy: str = 'existing'
    mhc_backend: str = 'existing'
    mhc_draft_backend: str = 'existing'
    packed_decode_inputs: bool = False
    scale_routed_output: bool = False
    compressor_bf16_rounding: bool = False
    expert_dispatch_policy: str = 'deepinfer'
    vision_policy: str = 'existing'
    eplb_stage_maps: bool = False
    megamoe_max_tokens: int = 8192

    def __post_init__(self):
        if type(self.megamoe_max_tokens) is not int or self.megamoe_max_tokens < 1:
            raise ValueError('megamoe_max_tokens must be a positive integer')
        if self.moe_backend == 'megamoe':
            if (self.prefill_backend != 'sglang' or self.decode_backend != 'megamoe'
                    or self.draft_decode_backend != 'megamoe' or not self.scale_routed_output):
                raise ValueError('MegaMoE requires the combined BF16 policy, output scaling and MegaMoE target/draft')
            if self.megamoe_max_tokens < self.decode_max_tokens:
                raise ValueError('MegaMoE capacity must cover decode_max_tokens')
        elif self.decode_backend == 'megamoe' or self.draft_decode_backend == 'megamoe':
            raise ValueError('MegaMoE decode requires MegaMoE expert weights')
        if type(self.eplb_stage_maps) is not bool:
            raise TypeError('eplb_stage_maps must be a boolean')
        if self.vision_policy not in ('existing', 'sglang_bf16', 'sglang_bf16_fused'):
            raise ValueError('Vision policy must be existing, sglang_bf16 or sglang_bf16_fused')
        if self.expert_dispatch_policy not in ('deepinfer', 'sglang_static'):
            raise ValueError('Expert dispatch policy must be deepinfer or sglang_static')
        if self.expert_dispatch_policy == 'sglang_static' and (
                self.prefill_backend != 'sglang' or self.indexer_logits_dtype != 'fp32'):
            raise ValueError('Static expert dispatch requires the combined SGLang router policy')
        if self.linear_backend == 'deepgemm' and (
                self.dense_input_policy != 'attention_bf16' or self.shared_input_policy != 'sglang_bf16'
                or self.attention_backend != 'sglang_bf16' or self.mhc_backend != 'sglang'
                or self.prefill_backend != 'sglang'):
            raise ValueError('Native channel FP8 requires the combined BF16 producer policy; packed activation compatibility is removed')
        if type(self.packed_decode_inputs) is not bool:
            raise TypeError('packed_decode_inputs must be a boolean')
        if type(self.compressor_bf16_rounding) is not bool:
            raise TypeError('compressor_bf16_rounding must be a boolean')
        if self.compressor_bf16_rounding and self.attention_backend != 'sglang_bf16':
            raise ValueError('Compressor BF16 rounding requires the SGLang attention policy')
        if type(self.scale_routed_output) is not bool:
            raise TypeError('scale_routed_output must be a boolean')
        if self.scale_routed_output and self.prefill_backend != 'sglang':
            raise ValueError('Output routing scale requires the combined SGLang MoE policy')
        if self.mhc_backend == 'sglang' and (
                self.dense_input_policy != 'attention_bf16' or self.prefill_backend != 'sglang'):
            raise ValueError('Full SGLang mHC requires BF16 attention and normal-prefill consumers')
        if self.prefill_backend not in ('existing', 'sglang'):
            raise ValueError('Prefill backend must be existing or sglang')
        if self.prefill_backend == 'sglang' and (
                self.linear_backend != 'deepgemm' or self.moe_backend not in ('deepgemm', 'megamoe')
                or self.decode_backend not in ('masked_ll', 'megamoe') or self.shared_input_policy != 'sglang_bf16'
                or (self.enable_dspark and self.draft_decode_backend not in ('masked_ll', 'megamoe'))):
            raise ValueError('SGLang prefill requires native FP8, BF16 shared inputs and masked or MegaMoE decode')
        if self.shared_input_policy not in ('existing', 'sglang_bf16'):
            raise ValueError('Shared input policy must be existing or sglang_bf16')
        if self.shared_input_policy == 'sglang_bf16' and self.linear_backend != 'deepgemm':
            raise ValueError('Shared BF16 inputs require native per-token FP8 Linears')
        if self.dense_input_policy not in ('existing', 'attention_bf16'):
            raise ValueError('Dense input policy must be existing or attention_bf16')
        if self.dense_input_policy != 'existing' and self.linear_backend != 'deepgemm':
            raise ValueError('Raw BF16 attention inputs require native per-token FP8 Linears')
        if self.attention_backend not in ('existing', 'sglang_bf16'):
            raise ValueError('Attention backend must be existing or sglang_bf16')
        if self.mhc_draft_backend not in ('existing', 'sglang'):
            raise ValueError('Draft mHC backend must be existing or sglang')
        if self.mhc_draft_backend == 'sglang' and not self.enable_dspark:
            raise ValueError('Draft mHC requires enable_dspark')
        if self.mhc_draft_backend == 'sglang' and self.mhc_backend not in ('sglang_stats', 'sglang'):
            raise ValueError('Draft mHC requires explicit SGLang stats policy')
        if self.mhc_backend not in ('existing', 'sglang_stats', 'sglang'):
            raise ValueError('mHC backend must be existing, sglang_stats or sglang')
        if self.linear_backend not in ('triton', 'deepgemm'):
            raise ValueError('Linear backend must be triton or deepgemm')
        if self.moe_backend not in ('triton', 'deepgemm', 'megamoe'):
            raise ValueError('MoE backend must be triton, deepgemm or megamoe')
        if type(self.enable_dspark) is not bool:
            raise TypeError('enable_dspark must be a boolean')
        if self.draft_decode_backend not in ('contiguous', 'masked_ll', 'megamoe'):
            raise ValueError('draft_decode_backend must be contiguous, masked_ll or megamoe')
        if self.indexer_logits_dtype not in ('bf16', 'fp32'):
            raise ValueError('Indexer logits dtype must be bf16 or fp32')
        if self.decode_backend not in ('contiguous', 'masked_ll', 'megamoe'):
            raise ValueError('Decode backend must be contiguous, masked_ll or megamoe')
        if type(self.decode_max_tokens) is not int or not 1 <= self.decode_max_tokens <= 128:
            raise ValueError('decode_max_tokens must be an integer in [1, 128]')
        if self.decode_backend == 'masked_ll' and self.moe_backend != 'deepgemm':
            raise ValueError('masked_ll requires DeepGEMM experts')
        if self.enable_dspark and self.decode_backend not in ('masked_ll', 'megamoe'):
            raise ValueError('DSpark requires masked_ll or MegaMoE target')

    @classmethod
    def sglang_aligned(cls, *, enable_dspark=False, moe_backend='deepgemm'):
        """One combined policy for this model; acceptance remains evidence-based."""
        if moe_backend not in ('deepgemm', 'megamoe'):
            raise ValueError('Aligned MoE backend must be deepgemm or megamoe')
        decode = 'megamoe' if moe_backend == 'megamoe' else 'masked_ll'
        return cls(linear_backend='deepgemm', moe_backend=moe_backend,
                   decode_backend=decode, prefill_backend='sglang',
                   decode_max_tokens=48, indexer_logits_dtype='fp32',
                   enable_dspark=enable_dspark, draft_decode_backend=decode,
                   attention_backend='sglang_bf16', dense_input_policy='attention_bf16',
                   shared_input_policy='sglang_bf16', mhc_backend='sglang',
                   mhc_draft_backend='sglang' if enable_dspark else 'existing',
                   packed_decode_inputs=True, scale_routed_output=True, compressor_bf16_rounding=True,
                   expert_dispatch_policy='sglang_static')

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, value):
        if not isinstance(value, dict) or set(value) - set(cls.__dataclass_fields__):
            raise ValueError('Unknown channel-FP8 configuration fields')
        return cls(**value)
