"""Opt-in integration of the pinned BF16 SGLang attention boundaries."""
import hashlib
from pathlib import Path
import sys
from hcu_quant_plugin.integrations.bindings import bind


def prepare(layer):
    from hcu_quant_plugin.kernels.sglang_attention import prepare_rope

    if (not layer.use_fused_norm_rope_attn_rope_cast or layer.use_q_b_norm
            or layer.num_heads not in (64, 128) or layer.qk_head_dim != 512):
        raise ValueError('Unsupported attention layout for SGLang BF16 candidate')
    if getattr(layer, '_hcu_sglang_attention', False):
        raise RuntimeError('Attention was already prepared')
    if not getattr(layer, '_hcu_logical_attention', False):
        raise RuntimeError('SGLang BF16 requires logical Q/Wv layout from the direct loader')
    prepare_rope(layer.rotary_emb.cos_sin_cache)
    layer._hcu_sglang_attention = True
    from hcu_quant_plugin.models.deepseek_v41.methods.q_lora_norm import bind as bind_q_lora_norm

    bind_q_lora_norm(layer.q_a_norm)
    return {'policy': 'sglang_bf16', 'q_lora_norm': 'SGLang HCU BF16 RMSNorm', 'query': 'logical Q + pinned flat BF16 RoPE',
            'attention': 'native sparse BF16 output',
            'wv': 'inverse BF16 RoPE + logical BF16 Wv einsum; no block-FP8 roundtrip',
            'decode': 'native V4 paged FlashMLA with direct cache views and integer indices'}


def install():
    from deepinfer.model_executor.layers import attention_backend as backend
    from deepinfer.model_executor.models.v4_modules.attn import V4Attention, V4AttentionBase
    from hcu_quant_plugin.kernels import sglang_attention as ops

    if hashlib.sha256(Path(backend.__file__).read_bytes()).hexdigest() != '0ad1c371863524dacf199e2e8be25b02033221c3c85c9922d39d9696c6a247d3':
        raise RuntimeError('SGLang BF16 requires the pinned DeepInfer attention backend')
    original_prefill = backend.prefill_attn_varlen_sparse
    original_decode = backend.decode_mla_mqa_sparse
    original_wv = V4AttentionBase._wv_and_o_proj
    original_kwargs = V4AttentionBase._fused_norm_rope_cast_kwargs

    def fused_kwargs(layer, positions):
        args = original_kwargs(layer, positions)
        if args is not None and getattr(layer, '_hcu_sglang_attention', False):
            args['decode_swa_latest_first'] = isinstance(layer, V4Attention) and layer.use_swa
        return args

    def prefill(query, kv_a_with_mqa, index_topk, softmax_scale, attn_sink=None,
                index_length=None, fused_norm_rope_cast_kwargs=None):
        if fused_norm_rope_cast_kwargs is None:
            return original_prefill(query, kv_a_with_mqa, index_topk, softmax_scale,
                                    attn_sink, index_length, None)
        return ops.prefill(query, kv_a_with_mqa, index_topk, softmax_scale,
                           attn_sink, index_length, {**fused_norm_rope_cast_kwargs, 'query_layout': 'logical'})

    def decode(query, key_cache, head_dim_v, indices_in_kvcache, sched_meta,
               softmax_scale, attn_sink=None, batch_invariant=False, index_length=None,
               key_cache_extra=None, indices_in_kvcache_extra=None,
               index_length_extra=None, fused_norm_rope_cast_kwargs=None):
        if fused_norm_rope_cast_kwargs is None:
            return original_decode(query, key_cache, head_dim_v, indices_in_kvcache,
                                   sched_meta, softmax_scale, attn_sink, batch_invariant,
                                   index_length, key_cache_extra, indices_in_kvcache_extra,
                                   index_length_extra, None)
        if head_dim_v != 512 or batch_invariant:
            raise ValueError('Unsupported decode contract for SGLang BF16 candidate')
        return ops.decode_paged(query, key_cache, indices_in_kvcache, softmax_scale,
                                 attn_sink, index_length, key_cache_extra,
                                 indices_in_kvcache_extra, index_length_extra,
                                 {**fused_norm_rope_cast_kwargs, 'query_layout': 'logical'},
                                 sched_meta=sched_meta)

    def wv(layer, context, positions):
        if not getattr(layer, '_hcu_sglang_attention', False):
            return original_wv(layer, context, positions)
        value = ops.project_wv(context, layer.wv_weight, positions,
                               layer.rotary_emb.cos_sin_cache, layer.einsum_out_clamp_value)
        return layer.out_proj(value)

    for name, module in list(sys.modules.items()):
        if not name.startswith('deepinfer.'):
            continue
        if getattr(module, 'prefill_attn_varlen_sparse', None) is original_prefill:
            bind(module, 'prefill_attn_varlen_sparse', prefill)
        if getattr(module, 'decode_mla_mqa_sparse', None) is original_decode:
            bind(module, 'decode_mla_mqa_sparse', decode)
    bind(backend, 'prefill_attn_varlen_sparse', prefill)
    bind(backend, 'decode_mla_mqa_sparse', decode)
    bind(V4AttentionBase, '_wv_and_o_proj', wv)
    bind(V4AttentionBase, '_fused_norm_rope_cast_kwargs', fused_kwargs)
    from hcu_quant_plugin.integrations.prefill_indices import install as install_prefill_indices

    install_prefill_indices()
    return {'backend_source_sha256': hashlib.sha256(Path(backend.__file__).read_bytes()).hexdigest()}
