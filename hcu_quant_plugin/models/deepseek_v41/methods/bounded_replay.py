# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

from hcu_quant_plugin.integrations.bindings import bind
"""SGLang target and DSpark tail: last KV source + 1, 128 rows, layout-dependent CP."""

_INSTALLED = False


def install():
    global _INSTALLED
    if _INSTALLED:
        return
    from deepinfer import envs
    from deepinfer.model_executor import model_metadata_utils as metadata
    from deepinfer.model_executor.models.decoder_layer import DeepseekDecoderLayer
    from deepinfer.model_executor.models.v4_modules.yoco import compact_yoco_boundary, yoco_boundary_compact
    from deepinfer.model_executor.utils import Movable
    from deepinfer.worker.model_runner import ModelRunner
    from deepinfer.model_executor.models.v4_modules.attn import V4Attention
    from hcu_adapter.kernels import context_parallel_rccl as context_parallel
    from hcu_quant_plugin.kernels.interleave_cp_triton import prepare, boundary

    if envs.DEEPINFER_USE_NEXTN_DECODE not in (0, 5):
        raise ValueError('Native replay supports target-only or five-proposal DSpark')
    mode = envs.DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE
    if mode not in ('off', 'compact'):
        raise ValueError('Native-flow replay uses compact mode')
    if mode == 'compact' and envs.DEEPINFER_YOCO_PREFILL_KEEP_TOKENS != 128:
        raise ValueError('SGLang bounded replay requires 128 retained tokens')

    original_prompt = metadata.prepare_prompt_v4
    original_load = ModelRunner.load_model
    original_forward = DeepseekDecoderLayer.forward
    original_prefill_kv = V4Attention._prepare_prefill_kv

    def prompt(args):
        # Prompt initialization needs only the SWA window, including the captured
        # DSpark features. Physical rollback rings retain their full capacity.
        if mode == 'compact':
            args.max_backtracking_tokens = 0
        return original_prompt(args)

    def load(runner, *args, **kwargs):
        # The upstream load-time assertion couples physical rollback capacity
        # to computed query rows. The plugin separates these two quantities.
        keep = envs.DEEPINFER_YOCO_PREFILL_KEEP_TOKENS
        if mode == 'compact':
            envs.DEEPINFER_YOCO_PREFILL_KEEP_TOKENS = keep + envs.DEEPINFER_MAX_BACKTRACKING_TOKENS
        try:
            return original_load(runner, *args, **kwargs)
        finally:
            envs.DEEPINFER_YOCO_PREFILL_KEEP_TOKENS = keep
            # State rings are allocated with the configured native layout.
            from deepinfer.worker.cache_engine import get_kvstore_swa_block_size
            if runner.model is not None:
                runner.swa_block_size = get_kvstore_swa_block_size(runner.model.cfg)

    def forward(layer, hidden_states, kv_cache, input_metadata, residual,
                embed_hook=None, cross_layer_runtime=None, dflash_input=None):
        cross = cross_layer_runtime
        if (cross is not None and cross.consumer_full_metadata is not None
                and cross.consumer_full_hidden is None):
            hidden_states = hidden_states.move() if isinstance(hidden_states, Movable) else hidden_states
            (hidden_states, residual), _ = compact_yoco_boundary(
                hidden_states, residual, input_metadata, cross, hc_enabled=layer.hc_enabled)
            # All main KV sources have already executed. If the model does
            # not share normalized hidden, no full-row norm is needed here.
            # The empty view marks the boundary as consumed for the upstream
            # wrapper; it is never read by a later KV source (there are none).
            cross.consumer_full_hidden = (cross.shared_hidden if cross.shared_hidden is not None
                                          else hidden_states[:0])
            if cross.shared_hidden is not None:
                cross.shared_hidden = yoco_boundary_compact(input_metadata, cross.shared_hidden)
        return original_forward(layer, hidden_states, kv_cache, input_metadata, residual,
                                embed_hook, cross, dflash_input)

    def prefill_kv(layer, total, offset, device, cross):
        if (layer.use_shared_kv and not layer.is_kv_source
                and cross.consumer_full_metadata is not None):
            old = cross.loaded_prefill_kv
            old_offset = cross.loaded_prefill_kv_main_offset
            if old is not None and old.shape[0] != total:
                delta = old_offset - offset
                if delta < 0 or old.shape[0] - old_offset != total - offset:
                    raise ValueError('Late replay changed the shared main-KV extent')
                # Shrink the SWA prefix using a view. The complete main KV stays
                # at the same address; each consumer overwrites only its prefix.
                cross.loaded_prefill_kv = old[delta:delta + total]
                cross.loaded_prefill_kv_main_offset = offset
        return original_prefill_kv(layer, total, offset, device, cross)

    original_prepare = context_parallel.prepare_mirror
    original_boundary = context_parallel.yoco_boundary

    def prepare_mirror(cu_q, cu_k, prefixes, reverse, index, ks, ke, rank, *, cp_size, ratios,
                       layout_compress_ratio=1):
        if layout_compress_ratio != 1:
            return original_prepare(cu_q, cu_k, prefixes, reverse, index, ks, ke, rank,
                                    cp_size=cp_size, ratios=ratios,
                                    layout_compress_ratio=layout_compress_ratio)
        return prepare(cu_q, cu_k, prefixes, reverse, index, ks, ke, rank,
                       cp_size=cp_size, ratios=ratios,
                       layout_compress_ratio=layout_compress_ratio)

    def yoco_boundary(cu_q, cu_k, cu_compact, prefixes, contribution, reverse, rank, *, cp_size,
                      layout_compress_ratio=1):
        if layout_compress_ratio != 1:
            return original_boundary(cu_q, cu_k, cu_compact, prefixes, contribution, reverse, rank,
                                     cp_size=cp_size, layout_compress_ratio=layout_compress_ratio)
        return boundary(cu_q, cu_k, cu_compact, prefixes, contribution, reverse, rank,
                        cp_size=cp_size, layout_compress_ratio=layout_compress_ratio)

    bind(V4Attention, '_prepare_prefill_kv', prefill_kv)
    bind(metadata, 'prepare_prompt_v4', prompt)
    bind(ModelRunner, 'load_model', load)
    bind(DeepseekDecoderLayer, 'forward', forward)
    bind(context_parallel, 'prepare_mirror', prepare_mirror)
    bind(context_parallel, 'yoco_boundary', yoco_boundary)
    _INSTALLED = True


def prepare(model):
    from deepinfer import envs
    from deepinfer.model_executor.parallel_utils.parallel_state import PG

    trunk = model.model
    sources = [i for i, layer in enumerate(trunk.layers)
               if layer.self_attn.has_packed_kv and layer.self_attn.is_kv_source]
    boundary = max(sources) + 1
    if sources != [2, 8, 14, 20]:
        raise ValueError(f'Unexpected target KV source topology: {sources}')
    draft = model.MTP_module
    target_ids = tuple(draft.target_layer_ids) if draft is not None else ()
    if target_ids and any(i < boundary for i in target_ids):
        raise ValueError('DSpark feature capture must follow the native replay boundary')
    mode = envs.DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE
    if mode == 'compact':
        trunk.yoco_boundary_layer_idx = boundary
        trunk.dflash_targets_in_consumer = bool(target_ids)
    cp_enabled = PG.context_parallel_group().size() > 1
    metadata = model.model_metadata
    ratio = max([1, *metadata.dense_compress_ratios, *metadata.sparse_compress_ratios])
    full_layout = 'round-robin' if ratio == 1 else 'adapter mirror groups'
    return {'kv_sources': sources, 'late_layer_start': boundary, 'keep_tokens': 128 if mode == 'compact' else None,
            'cp': full_layout if cp_enabled else 'disabled',
            'cp_layout_compress_ratio': ratio if cp_enabled else None,
            'compact_cp': 'round-robin' if cp_enabled and mode == 'compact' else None,
            'dspark_feature_layers': list(target_ids),
            'scope': 'shared target/draft tail; full physical rollback ring retained',
            'mode': mode}
