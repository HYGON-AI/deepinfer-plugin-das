"""Opt-in V4 KV allocation and call-site bindings; upstream files stay intact."""
import hashlib
import importlib
from pathlib import Path
import sys
from hcu_quant_plugin.integrations.bindings import bind

_INSTALLED = None


def install():
    global _INSTALLED
    if _INSTALLED is not None:
        return _INSTALLED
    import torch
    from deepinfer.worker import cache_engine
    from deepinfer.model_executor.models.v4_modules import attn, compress
    from deepinfer.model_executor.layers.tilelang_ops.fused_transform import KVCacheOutArgs
    from deepinfer.model_executor.layers.tilelang_ops.cache_common import KVCacheTensors
    from hcu_quant_plugin.kernels import sglang_kv_cache as ops
    from hcu_quant_plugin.kernels.sglang_kv_transform import compressed_values

    from hcu_quant_plugin.models.deepseek_v41.methods.native_cache import install as install_native_cache
    from hcu_quant_plugin.kernels.native_pages_triton import load_index, store_index

    originals = {}
    for module in (cache_engine, attn, compress):
        originals[module.__name__] = hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
    if originals != {'deepinfer.worker.cache_engine': 'ca3d80120fe6bc50971b180278dd575d585e1a6c7a3c2174a8a6fd6213454161', 'deepinfer.model_executor.models.v4_modules.attn': 'cb228c8fd4c76200e2ec266c51872107cfe7b384fdc88458b3d1c0ff101f3116', 'deepinfer.model_executor.models.v4_modules.compress': '11bd28990062349369890f274051873dba98152bd9224d8164495eb1fadc53f2'}:
        raise RuntimeError("Plugin V4 KV requires the pinned upstream allocation/writer sources")
    native_policy = install_native_cache()
    from hcu_quant_plugin.integrations.native_indexer import install as install_native_indexer

    install_native_indexer()
    # Allocate the same width for SWA and compressed main KV; Indexer allocation
    # goes through a separate helper and must keep its existing format.
    original_bytes = cache_engine._kv_bytes_per_token
    original_transform = attn.fused_norm_rope_hadamard_cast_store_kvcache
    original_compress = compress.Compressor.forward_store_kv_cache
    store_module = importlib.import_module('deepinfer.model_executor.layers.tilelang_ops.store_kv_cache')
    load_module = importlib.import_module('deepinfer.model_executor.layers.tilelang_ops.load_paged_kv_cache')
    original_store, original_load = store_module.store_kv_cache, load_module.load_paged_kv_cache

    def token_bytes(kv_lora_rank, rope_head_dim, per_n_cast, use_fp4):
        # Preserve validation against the original config before changing layout.
        original_bytes(kv_lora_rank, rope_head_dim, per_n_cast, use_fp4)
        if (kv_lora_rank, rope_head_dim) != (448, 64):
            raise ValueError('Plugin V4 KV requires 448 non-RoPE + 64 RoPE dimensions')
        return 584

    def store(kv, kv_cache, slot_mapping, *, layout=None):
        if kv_cache.shape[-1] != 584:
            return original_store(kv, kv_cache, slot_mapping, layout=layout)
        if layout is not None:
            raise ValueError('Upstream V41 layout cannot describe plugin V4 storage')
        return ops.store(kv, kv_cache, slot_mapping)

    def load(kv_cache, load_segments, total_k, out=None, *, layout=None, sf_format=None):
        if kv_cache.shape[-1] == 68:
            if out is not None:
                raise ValueError('Native Indexer load does not accept a BF16 output')
            q, sf = load_index(kv_cache, load_segments, total_k)
            return KVCacheTensors(q, sf, None)
        if kv_cache.shape[-1] != 584:
            return original_load(kv_cache, load_segments, total_k, out, layout=layout, sf_format=sf_format)
        if layout is not None or sf_format not in (None, 'ue8m0'):
            raise ValueError('Upstream layout cannot describe plugin V4 storage')
        return KVCacheTensors(None, None, ops.load(kv_cache, load_segments, total_k, out))

    def transform(x, norm_args=None, rope_args=None, hadamard_args=None,
                  cast_args=None, out_args=None):
        cache_out = isinstance(out_args, KVCacheOutArgs)
        if cache_out and out_args.kv_cache.shape[-1] == 68:
            q, sf = original_transform(x, norm_args, rope_args, hadamard_args, cast_args, None)
            store_index(q, sf, out_args.kv_cache, out_args.slot_mapping)
            return None
        is_v4 = cache_out and out_args.kv_cache.shape[-1] == 584
        swa_prefill = (x.shape[-1] == 512 and cast_args is not None and cast_args.cast_back
                       and rope_args is not None)
        if not (is_v4 or swa_prefill):
            return original_transform(x, norm_args, rope_args, hadamard_args, cast_args, out_args)
        if (hadamard_args is not None or cast_args is None or cast_args.fmt != 'e4m3'
                or rope_args is None or rope_args.rotary_dim != 64 or rope_args.is_neox):
            raise ValueError('Unsupported plugin V4 SWA transform')
        if cache_out and (out_args.out is not None or out_args.layout is not None):
            raise ValueError('Compressed KV must use the dedicated plugin binding')
        from hcu_quant_plugin.kernels.sglang_native_cpp import swa_pack

        if norm_args is None or rope_args.conjugate or rope_args.offset not in (None, 448):
            raise ValueError('Native SWA writer requires forward RoPE and normalization')
        packed = swa_pack(x.reshape(-1, 512), norm_args.weight, norm_args.eps,
                          rope_args.cos_sin_cache, rope_args.positions)
        if cache_out:
            ops.store_native(packed, out_args.kv_cache, out_args.slot_mapping)
            return None
        value = ops.native_roundtrip(packed).reshape(x.shape)
        if out_args is not None:
            if not isinstance(out_args, torch.Tensor) or out_args.shape != value.shape:
                raise ValueError('SWA CP output must be a matching tensor')
            out_args.copy_(value)
            return out_args
        return value

    def compressed(layer, projected_kv, kv_cache, state_cache, input_metadata, *, return_pre_rope_kv):
        if kv_cache.shape[-1] != 584:
            return original_compress(layer, projected_kv, kv_cache, state_cache, input_metadata,
                                     return_pre_rope_kv=return_pre_rope_kv)
        if layer.kv_compress_ratio not in (1, 2):
            raise ValueError('Only pinned low-ratio compressors are covered')
        if layer.kv_compress_ratio == 2:
            from hcu_quant_plugin.integrations.c2_compress import store as store_c2

            return store_c2(layer, projected_kv, kv_cache, state_cache, input_metadata,
                            return_pre_rope_kv=return_pre_rope_kv)
        values = layer.forward_pre_norm(projected_kv, state_cache, input_metadata)
        normed, value = compressed_values(
            values, layer.norm.weight, layer.norm.variance_epsilon,
            layer.rotary_emb.cos_sin_cache, input_metadata.positions_c[layer.ratio_key])
        ops.store(value, kv_cache, input_metadata.slot_mapping_store_ca[layer.ratio_key])
        return normed if return_pre_rope_kv else None

    pairs = ((original_store, store), (original_load, load), (original_transform, transform))
    for name, module in list(sys.modules.items()):
        if not name.startswith('deepinfer.'):
            continue
        for original, replacement in pairs:
            symbol = original.__name__
            if getattr(module, symbol, None) is original:
                bind(module, symbol, replacement)
    bind(cache_engine, '_kv_bytes_per_token', token_bytes)
    bind(compress.Compressor, 'forward_store_kv_cache', compressed)
    _INSTALLED = {'layout': 'v4', 'internal': 'native_SWA256_C1_256_C2_128_SOA_584', 'native_pages': native_policy,
                  'native_decode': 'direct native pages with integer index mapping',
                  'compressed': 'C2 native SGLang pool/norm/RoPE/quant with DeepInfer ring and page addressing; C1 separate norm/RoPE/write',
                  'swa_preprocessing': 'pinned SGLang native FP32-register norm/RoPE/quant writer; byte-preserving storage glue',
                  'upstream_sha256': originals, 'status': 'candidate'}
    return _INSTALLED


def report():
    return _INSTALLED
