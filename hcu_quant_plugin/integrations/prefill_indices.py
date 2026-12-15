# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

from .bindings import bind

_INSTALLED = False


def install():
    global _INSTALLED
    if _INSTALLED:
        return
    from deepinfer.model_executor.models.v4_modules import attn
    from ..kernels.prefill_indices_triton import combine

    original = attn.V4Attention._prefill_attention

    def prefill(self, q_b, kv, kv_ca_index, kv_swa_full_index, total_k_swa_cached,
                total_k_swa_cur, input_metadata, cross_layer_runtime):
        if (not getattr(self, '_hcu_sglang_attention', False) or not self.use_swa
                or kv_ca_index is None):
            return original(self, q_b, kv, kv_ca_index, kv_swa_full_index,
                            total_k_swa_cached, total_k_swa_cur, input_metadata,
                            cross_layer_runtime)
        indices, lengths = combine(kv_ca_index, kv_swa_full_index, input_metadata.positions,
                                   self.kv_compress_ratio,
                                   total_k_swa_cached + total_k_swa_cur, kv.shape[0])
        context, _ = attn.prefill_attn_varlen_sparse(
            q_b, kv, indices, self.softmax_scale, attn_sink=self.attn_sink_params,
            index_length=lengths,
            fused_norm_rope_cast_kwargs=self._fused_norm_rope_cast_kwargs(input_metadata.positions))
        return context

    bind(attn.V4Attention, '_prefill_attention', prefill)
    _INSTALLED = True
