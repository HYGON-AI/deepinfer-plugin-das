# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Native page layout inside DeepInfer-owned blocks, without a second pool."""

import math
from hcu_quant_plugin.integrations.bindings import bind

_REPORT = None


def install():
    global _REPORT
    if _REPORT is not None:
        return _REPORT
    from deepinfer.worker import cache_engine as ce
    from deepinfer.config import CacheConfig
    from hcu_quant_plugin.kernels.native_pages_triton import copy_state_ring

    original_config = CacheConfig.__init__
    original_state = ce.StateBlock.__init__
    original_process = ce.KVCacheManager.process
    original_finalize = ce.KVCacheManager.finalize

    def cache_config(config, block_size, gpu_memory_utilization, lookahead_tokens=0):
        if block_size not in (128, 256):
            raise ValueError('SGLang target cache requires logical block256')
        # Apply before engine/scheduler/worker construction so every owner and
        # slot map sees the same allocation grain; never change it after load.
        original_config(config, 256, gpu_memory_utilization, lookahead_tokens)

    def state_init(state, **kwargs):
        original_state(state, **kwargs)
        # Logical ring sizes remain unchanged. Account for complete native pages
        # and their padding before the engine decides its cache capacity.
        for kind in ('kvstore', 'inference'):
            ring = getattr(state, 'swa_block_size_' + kind)
            padded = ((ring + 255) // 256) * 149760
            setattr(state, 'swa_bytes_per_layer_' + kind + '_pad', padded)
            for group, count in (('', state.swa_num_layer),
                                 ('store_', state.swa_store_num_layer),
                                 ('drop_', state.swa_drop_num_layer)):
                setattr(state, 'swa_' + group + 'total_bytes_' + kind + '_pad', count * padded)
            total = state.swa_num_layer * padded + state.compress_total_bytes_kvstore
            setattr(state, 'total_bytes_' + kind, (total + 1151) // 1152 * 1152)
        state.dropped_bytes_inference = (state.swa_drop_total_bytes_inference_pad
                                        + state.compress_total_bytes_kvstore)
        state.state_size_to_disk = state.swa_store_total_bytes_inference_pad

    def process(manager, layer_id, attn_module, block_size, cache_list):
        cache, (layer, offset, length) = original_process(
            manager, layer_id, attn_module, block_size, cache_list)
        ratio = attn_module.cfg.get('kv_compress_ratio', 0)
        mapped_id = (manager._shared_topology.layer_kv_map[layer_id]
                     if manager._shared_topology is not None else layer_id)
        if ratio > 0 and mapped_id == layer_id:
            if block_size != 256 or ratio not in (1, 2):
                raise ValueError("Native target cache expects block256 and ratios1/2")
            tokens = block_size // ratio
            old = (tokens * 584 + 31) // 32 * 32
            page = 256 // ratio
            new = ((tokens + page - 1) // page) * ((page * 584 + 575) // 576 * 576)
            manager._kv_offset += new - old
            length += new - old
        return cache, (layer, offset, length)

    def finalize(manager):
        original_finalize(manager)
        # Kernels use explicit byte strides; the historical /584 flattening
        # requirement no longer applies. Keep Indexer stride4352, and a larger
        # main-page pitch so virtual int32 slots cover the allocated slab.
        alignment = math.lcm(manager._align_to, 4608, 4352)
        manager.kv_total_in_bytes = (manager._kv_offset + alignment - 1) // alignment * alignment

    bind(CacheConfig, '__init__', cache_config)
    bind(ce.StateBlock, '__init__', state_init)
    bind(ce.KVCacheManager, 'process', process)
    bind(ce.KVCacheManager, 'finalize', finalize)
    bind(ce, 'select_state_slice', lambda tensor, cache, end: copy_state_ring(cache, tensor, end))
    bind(ce, 'load_state_to_cache', lambda tensor, cache, end: copy_state_ring(tensor, cache, end))
    _REPORT = {'main': 'native SWA256/C1-256/C2-128 SOA, payload576 + scale8',
               'indexer': 'native page64 SOA, payload64 + scale4, stride4352',
               'allocation': 'logical block256 for scheduler and workers; native page padding included in capacity',
               'decode': 'direct cache views and integer index translation; no KV repack',
               'state_transfer': 'native-page-aware SWA ring copy', 'status': 'candidate'}
    return _REPORT
