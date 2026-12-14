# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""DSpark integration with native SWA pages and bounded target replay.

Only existing DeepInfer fixed-length draft/verify scheduling is used. Target
and draft graph buffers remain owned by the upstream runners.
"""
from types import MethodType


def prepare(draft):
    from deepinfer.model_executor.models.v4_modules.attn import DFlashAttention
    from deepinfer.model_executor.layers.tilelang_ops.gather import gather
    from deepinfer.model_executor.parallel_utils.userbuffer import userbuffer
    from hcu_quant_plugin.kernels.sglang_native_cpp import swa_pack
    from hcu_quant_plugin.kernels.sglang_kv_cache import store_native
    from hcu_quant_plugin.models.deepseek_v41.methods.q_lora_norm import bind as bind_norm

    if (tuple(draft.target_layer_ids) != (37, 38, 39)
            or draft.window_size != 128 or draft.dflash_block_size != 5):
        raise ValueError('Native DSpark requires features37/38/39, window128, proposals5')
    if draft.projection_norm.use_fp8:
        raise ValueError('DSpark main KV projection must consume BF16 normalization')
    bind_norm(draft.projection_norm)
    if not draft.prefill_only:
        bind_norm(draft.post_norm)
        from hcu_quant_plugin.kernels.dspark_markov_emu import logits as markov_logits

        if not draft.enable_markov or draft.markov_w2.bias is not None:
            raise ValueError("DSpark V4.1 requires the bias-free Markov head")
        def markov_forward(layer, hidden, out_acc=None):
            return markov_logits(hidden, layer.weight, out_acc)

        draft.markov_w2.forward = MethodType(markov_forward, draft.markov_w2)

    def update_main_cache(attn, main_k, kv_cache, main_positions,
                          slot_mapping_store_swa, mirror_cp_reverse_index):
        # Gather the raw projection. Normalizing before CP would introduce a
        # BF16 rounding boundary absent from SGLang's fused KV writer.
        use_cp = mirror_cp_reverse_index is not None
        with userbuffer.cp_session(enabled=use_cp):
            if use_cp:
                send = userbuffer.cp.get_inplace_tensor(main_k.shape, main_k.dtype)
                send.copy_(main_k)
                main_k = gather(userbuffer.cp.all_gather(send.unsqueeze(1))(),
                                mirror_cp_reverse_index)
        packed = swa_pack(main_k.reshape(-1, 512), attn.kv_norm.weight,
                          attn.kv_norm.variance_epsilon,
                          attn.rotary_emb.cos_sin_cache, main_positions)
        store_native(packed, kv_cache.swa_cache, slot_mapping_store_swa)

    for layer in draft.layers:
        if not isinstance(layer.self_attn, DFlashAttention):
            raise TypeError('Unexpected DSpark attention')
        layer.self_attn.update_main_cache = MethodType(update_main_cache, layer.self_attn)
    return {'feature_layers': list(draft.target_layer_ids), 'window': 128,
            'main_kv': 'raw BF16 CP gather then fused FP32 norm/RoPE/native SWA store',
            'norm': 'BF16 feature and post norms; per-token FP8 Linear inputs',
            'markov': 'BF16 W2 GEMM output followed by FP32 logits addition',
            'cache': 'native SWA256 pages; upstream speculative ring ownership',
            'graph': 'upstream target verify and draft capture/replay; stable padded inputs',
            'verification': 'fixed five proposals; rejected draft positions overwritten before reading'}
