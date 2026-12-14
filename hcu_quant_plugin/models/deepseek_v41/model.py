# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import gc
import hashlib
import json
import os
from pathlib import Path
import time


def _write_report(report):
    from hcu_quant_plugin.integrations.bindings import adapter_registry
    report["adapter_overrides"] = adapter_registry().overrides()
    template = os.environ.get('HCU_QUANT_REPORT')
    if not template:
        raise RuntimeError('Explicit HCU_QUANT_REPORT is required for experimental quantization')
    target = Path(template.replace('{pid}', str(os.getpid())))
    temporary = target.with_name(target.name + '.tmp')
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(target)


def _bind_model(model, config):
    import torch
    from deepinfer.model_executor.layers.linear import ReplicatedLinear
    from deepinfer.model_executor.models.v4_modules.mlp import DeepseekMoE
    from deepinfer.model_executor.models.v4_modules.attn import V4AttentionBase
    from hcu_quant_plugin.layers.channel_fp8 import BF16WvMethod, ChannelFP8LinearMethod, ChannelFP8MoEMethod
    from hcu_quant_plugin.direct_checkpoint import report as checkpoint_report

    root = Path(__file__).resolve().parents[2]
    report = {'pid': os.getpid(), 'config': config.to_dict(), 'bound': [], 'excluded': [],
              'source_sha256': {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                                for p in sorted(root.rglob('*.py'))},
              'scope': 'ReplicatedLinear including Q projection weights and routed MoE use channel FP8; Wv uses BF16; original BF16/router/head and Engram policies retained',
              'indexer_quantization': 'Independent of weight loading: upstream Indexer runtime Q/K and index cache remain E2M1 FP4 with packed UE8M0 scales; this matches the supplied SGLang FP8-W8A8-MoE plus FP4-Indexer trace',
              'activation_contract': ('Linear: per-token FP8/FP32 scale; producers supply BF16/FP32; packed activation inputs are rejected'
                                      if config.linear_backend == 'deepgemm' else 'existing block32 FP8 with packed UE8M0'),
              'gemm_math': ('Linear: native deepgemm.fp8_gemm (hipBLASLt), native BF16 output without C; FP32 scratch with C before the final cast; routed MoE backend is recorded separately'
                            if config.linear_backend == 'deepgemm' else 'BF16 dot, FP32 accumulation, FP32 row weight scale after accumulation'),
              'native_grouped_status': ('Selected explicit c9ec7b8 Pair32 candidate; model accuracy qualification is separate'
                                        if config.moe_backend == 'deepgemm' else 'Not selected; Triton grouped backend'),
              'bindings': {'model_loader.get_model': 'hcu_quant_plugin.models.deepseek_v41.hooks.get_model wrapper',
                           'ReplicatedLinear.apply_weight_fp8': 'ChannelFP8LinearMethod.apply',
                           'mlp._grouped_gemm': 'ChannelFP8MoEMethod.apply_grouped',
                           'deep_gemm.fp8_einsum': 'plugin BF16 Wv dispatch'},
              'indexer_policy': {'logits_dtype': config.indexer_logits_dtype,
                                 'head_projection_and_qk_quantization': 'unchanged',
                                 'scope': 'native FP32 MQA and FP32 block maxima through candidate/final top-k when selected'},
              'timing_scope': 'post-checkpoint model loading, before graph capture',
              'checkpoint_loading': checkpoint_report()}
    report['moe_activation_contract'] = (
        'Normal prefill and masked low-latency decode both consume raw BF16 and quantize per token'
        if config.prefill_backend == 'sglang' and config.decode_backend == 'masked_ll'
        else 'Stage-specific dispatch; inspect prefill_backend and decode_backend in config')
    if checkpoint_report() is None or not checkpoint_report()['complete']:
        raise RuntimeError('Direct checkpoint loading must complete before binding')
    if config.mhc_backend == 'sglang':
        from hcu_quant_plugin.models.deepseek_v41.methods.mhc import prepare_runtime

        report['mhc_post_runtime'] = prepare_runtime()
    if config.attention_backend == 'sglang_bf16':
        from hcu_quant_plugin.models.deepseek_v41.methods.kv_cache import report as kv_report
        from hcu_quant_plugin.models.deepseek_v41.methods.engram import install as install_engram

        from hcu_quant_plugin.models.deepseek_v41.methods.bounded_replay import prepare as prepare_bounded_replay

        report['bounded_replay'] = prepare_bounded_replay(model)
        report['kv_cache_policy'] = kv_report()
        report['engram_movement_policy'] = install_engram()
        from hcu_quant_plugin.integrations.decode_movement import install as install_decode_movement

        report['decode_movement'] = install_decode_movement()
        from hcu_quant_plugin.integrations.sglang_indexer_quant import install as install_indexer_quant
        from hcu_quant_plugin.models.deepseek_v41.methods.greedy_sampling import install as install_greedy_sampling

        report['indexer_quantization'] = install_indexer_quant()
        report['greedy_sampling'] = install_greedy_sampling()
        from hcu_quant_plugin.models.deepseek_v41.methods.lm_head import install as install_lm_head

        report['lm_head_boundary'] = install_lm_head()
    label = 'HCU_QUANT_BOUND'
    started = time.perf_counter()
    if config.moe_backend == 'deepgemm':
        import deepgemm
        from deepgemm.version import git_hash

        report['native_grouped_provider'] = {'python_file': deepgemm.__file__, 'git_hash': git_hash}
        report['activation_contract'] = {
            'linear': ('per-token FP8/FP32 scales from BF16/FP32 producers; packed inputs rejected'
                       if config.linear_backend == 'deepgemm' else 'existing block32 FP8/packed UE8M0'),
            'moe': report['moe_activation_contract'],
        }
        report['gemm_math'] = {
            'linear': ('DeepGEMM hipBLASLt FP8: native BF16 D without C, FP32 scratch with C before final rounding'
                       if config.linear_backend == 'deepgemm' else 'Triton BF16 dot/FP32 accumulation'),
            'moe': 'DeepGEMM WASP Pair32 FP8 with BF16 output',
        }
        report['moe_layout'] = 'Logical [E,N,K], physical Pair32 7D; device-only PSUM128 to expert-tile256 packing'
    try:
        report['allocated_before_gc'] = torch.cuda.memory_allocated()
        gc.collect()
        report['allocated_after_gc'] = torch.cuda.memory_allocated()
        if config.dense_input_policy == 'attention_bf16':
            from hcu_quant_plugin.models.deepseek_v41.methods.activation_inputs import prepare as prepare_activation_inputs

            report['dense_input_policy'] = prepare_activation_inputs(model)
        if config.shared_input_policy == 'sglang_bf16':
            from hcu_quant_plugin.models.deepseek_v41.methods.shared_experts import prepare as prepare_shared_inputs

            report['shared_input_policy'] = prepare_shared_inputs(model)
        if config.prefill_backend == 'sglang':
            from hcu_quant_plugin.models.deepseek_v41.methods.normal_prefill import prepare as prepare_normal_prefill
            from hcu_quant_plugin.integrations.router_bridge import prepare as prepare_router

            report['prefill_policy'] = prepare_normal_prefill(model)
            report['router_bridge'] = prepare_router(model)
            if config.expert_dispatch_policy == 'sglang_static':
                from hcu_quant_plugin.integrations.expert_dispatch import prepare as prepare_expert_dispatch

                report['expert_dispatch'] = prepare_expert_dispatch(model)
        if config.compressor_bf16_rounding:
            from hcu_quant_plugin.integrations.compressor_projection import prepare as prepare_compressor_projection

            report['compressor_projection'] = prepare_compressor_projection(model)
        if config.scale_routed_output:
            from hcu_quant_plugin.integrations.routed_scaling import prepare as prepare_routed_scaling

            report['routed_scaling'] = prepare_routed_scaling(model)
        if config.shared_input_policy == 'sglang_bf16' or config.attention_backend == 'sglang_bf16':
            from hcu_quant_plugin.kernels.sglang_native_cpp import prepare as prepare_native_kernels

            prepare_native_kernels()
        modules = list(model.named_modules())
        if config.attention_backend == 'sglang_bf16':
            from hcu_quant_plugin.kernels.sglang_attention import prepare_rope

            for _, module in modules:
                rotary = getattr(module, 'rotary_emb', None)
                if rotary is not None and rotary.cos_sin_cache.shape[1] == 64:
                    prepare_rope(rotary.cos_sin_cache)
        draft_moe_ids = set()
        if config.enable_dspark:
            from deepinfer.model_executor.models.mtp.dflash import DFlash

            drafts = [layer for _, layer in modules if isinstance(layer, DFlash)]
            if len(drafts) != 1 or drafts[0].MTP_num_layers != 3 or drafts[0].max_MTP_value != 5:
                raise RuntimeError('DSpark requires the pinned three-layer, five-proposal draft')
            draft = drafts[0]
            from hcu_quant_plugin.models.deepseek_v41.methods.dspark import prepare as prepare_dspark

            draft_contract = prepare_dspark(draft)
            draft_moes = [layer for layer in draft.modules() if isinstance(layer, DeepseekMoE)]
            if len(draft_moes) != 3 or any(
                    layer.hidden_size != 5120 or layer.num_physical_topk != 3
                    or layer.num_physical_experts < 128 or layer.num_physical_experts % 8
                    for layer in draft_moes):
                raise RuntimeError('Unsupported DSpark draft expert layout')
            draft_moe_ids = {id(layer) for layer in draft_moes}
            report['dspark'] = {
                'native_cache_contract': draft_contract,
                'status': 'candidate', 'draft_layers': 3, 'max_proposals': 5,
                'target_layer_ids': list(draft.target_layer_ids),
                'target_decode_backend': config.decode_backend,
                'draft_decode_backend': config.draft_decode_backend,
                'draft_experts': draft_moes[0].num_physical_experts, 'draft_topk': 3,
                'buffer_policy': 'One target LL allocation. Draft physical expert IDs map into each target rank prefix; inactive routes and expert rows remain masked. Physical capacity includes EPLB replicas.',
            }
        if config.mhc_backend in ('sglang_stats', 'sglang'):
            from hcu_quant_plugin.kernels.native_mhc import prepare_model_weight

            excluded = {id(layer) for draft in drafts for layer in draft.modules()} if config.enable_dspark else set()
            prepared = []
            for prefix, layer in modules:
                if id(layer) in excluded:
                    continue
                for name in ('hc_attn_fn', 'hc_ffn_fn'):
                    fn = getattr(layer, name, None)
                    if fn is not None:
                        prepared.append({'module': prefix + '.' + name, **prepare_model_weight(fn)})
            if config.mhc_draft_backend == 'sglang':
                from hcu_quant_plugin.kernels.native_mhc import prepare_draft_weight

                draft_prepared = []
                for prefix, layer in modules:
                    if id(layer) not in excluded:
                        continue
                    for name in ('hc_attn_fn', 'hc_ffn_fn'):
                        fn = getattr(layer, name, None)
                        if fn is not None:
                            draft_prepared.append({'module': prefix + '.' + name, **prepare_draft_weight(fn)})
                if len(draft_prepared) != 6:
                    raise RuntimeError('SGLang draft mHC qualification requires six draft weights')
                report['draft_mhc_policy'] = {'backend': 'sglang', 'prepared': draft_prepared,
                                              'status': 'candidate; qualification required'}
            if len(prepared) != 80:
                raise RuntimeError('SGLang stats qualification requires 80 target mHC weights')
            report['mhc_policy'] = {'backend': config.mhc_backend, 'prepared': prepared,
                                    'dispatch': 'BF16x3 for 4096<=M<=65536; compensated TF32 otherwise',
                                    'scope': ('Target mega and non-mega mHC, AITER post, SGLang combine/final mix, LightOp BF16 RMSNorm'
                                              if config.mhc_backend == 'sglang' else
                                              'Target mega_mhc stats only; non-mega boundaries retain existing path'),
                                    'status': 'candidate; finite and full model qualification are separate'}
        moe_indices = {id(layer): index for index, (_, layer) in enumerate(
            (entry for entry in modules if isinstance(entry[1], DeepseekMoE)))}
        for prefix, layer in modules:
            if isinstance(layer, V4AttentionBase):
                if config.attention_backend == 'sglang_bf16':
                    from hcu_quant_plugin.models.deepseek_v41.methods.attention import prepare

                    report.setdefault('attention_boundaries', []).append(
                        {'module': prefix, **prepare(layer)})
                method = BF16WvMethod()
                record = method.process_weights_after_loading(layer)
                report['bound'].append({'module': prefix + '.wv_weight', 'method': type(method).__name__, 'weights': record})
                print(label, prefix, 'Wv BF16', flush=True)
            if isinstance(layer, DeepseekMoE):
                method = ChannelFP8MoEMethod(config.moe_backend)
                record = method.process_weights_after_loading(layer)
                from hcu_quant_plugin.integrations.eplb import refresh

                references = refresh(layer, moe_indices[id(layer)])
                report['bound'].append({'module': prefix, 'method': type(method).__name__,
                                            'weights': record, 'eplb_references': references})
                print(label, prefix, 'MoE', flush=True)
            elif isinstance(layer, ReplicatedLinear):
                if layer.weight.dtype != torch.float8_e4m3fn:
                    report['excluded'].append({'module': prefix, 'reason': 'official BF16/FP32 policy retained'})
                else:
                    layer.weight._hcu_channel_input_name = prefix
                    method = ChannelFP8LinearMethod(config.linear_backend)
                    record = method.process_weights_after_loading(layer)
                    report['bound'].append({'module': prefix, 'method': type(method).__name__, 'weights': record})
                    print(label, prefix, 'Linear', flush=True)
        if not any(r['method'] == 'ChannelFP8MoEMethod' for r in report['bound']):
            raise RuntimeError('Expected routed experts were not bound')
        # DeepEP allocates outside PyTorch. Return freed loading/packing blocks
        # before allocating its symmetric heap, rather than after preparation.
        report['before_external_allocator'] = {
            'allocated_bytes': torch.cuda.memory_allocated(),
            'reserved_bytes': torch.cuda.memory_reserved(),
            'free_bytes': torch.cuda.mem_get_info()[0],
        }
        gc.collect()
        torch.cuda.empty_cache()
        report['after_loading_cache_release'] = {
            'allocated_bytes': torch.cuda.memory_allocated(),
            'reserved_bytes': torch.cuda.memory_reserved(),
            'free_bytes': torch.cuda.mem_get_info()[0],
        }
        report.update(complete=False, phase='prepare_decode_communication')
        if config.moe_backend == 'megamoe':
            from hcu_quant_plugin.integrations.megamoe import prepare

            report['megamoe'] = prepare(model, config)
            report['native_grouped_status'] = 'Not selected; standalone MegaMoE candidate'
            report['moe_activation_contract'] = 'BF16 to per-token FP8 for both prefill and decode'
            report['moe_layout'] = 'Standalone MegaMoE unified pack5, expert-major; channel FP32 scales'
            report['gemm_math'] = {'moe': 'megamoe.fp8_w8a8_mega_moe, normal backend',
                                  'linear': 'deepgemm.fp8_gemm'}
            report['prefill_policy']['backend'] = 'megamoe'
            report['routed_scaling']['placement'] = 'after MegaMoE combine, fused with shared addition'
            if config.enable_dspark:
                report['dspark']['buffer_policy'] = 'Separate target/draft symmetric buffers, including EPLB replicas'
        _write_report(report)
        if config.decode_backend == 'masked_ll':
            from hcu_quant_plugin.kernels import masked_decode

            report['decode_layers'] = []
            for prefix, layer in modules:
                if isinstance(layer, DeepseekMoE):
                    is_draft = id(layer) in draft_moe_ids
                    layer._hcu_decode_backend = config.draft_decode_backend if is_draft else 'masked_ll'
                    layer._hcu_dspark_draft = is_draft
                    report['decode_layers'].append({
                        'module': prefix, 'backend': layer._hcu_decode_backend,
                        'experts': layer.num_physical_experts, 'topk': layer.num_physical_topk,
                        'max_num_decoding_tokens': layer.max_num_decoding_tokens,
                    })
                    if layer.max_num_decoding_tokens > config.decode_max_tokens:
                        raise ValueError('Configured decode capacity exceeds decode_max_tokens')
                    if is_draft:
                        continue
                    masked_decode.prepare(layer.ep_group, layer.hidden_size,
                                          layer.num_physical_experts, layer.num_physical_topk,
                                          config.decode_max_tokens)
            report['decode_policy'] = {
                'backend': 'masked_ll', 'status': 'candidate',
                'input': 'BF16 normalized input, DeepEP quant_type=2 per-token FP8',
                'activation': 'BF16 input to LightOp fused masked clamp/SwiGLU/per-token FP8, matching pinned HCU DeepEPMoE',
                'routing_weight': 'once at low_latency_combine after down GEMM',
                'shared': 'existing shared expert branch, BF16 add after combine',
                'buffer': masked_decode.usage()['layout'],
            }
        gc.collect()
        torch.cuda.empty_cache()
        report.update(complete=True, phase='ready', seconds=time.perf_counter() - started,
                      allocated_bytes=torch.cuda.memory_allocated(), reserved_bytes=torch.cuda.memory_reserved(),
                      peak_allocated_bytes=torch.cuda.max_memory_allocated())
        model._hcu_quant_report = report
        _write_report(report)
        print('HCU_QUANT_LOADED', os.getpid(), len(report['bound']), report['seconds'], flush=True)
    except Exception as error:
        report.update(complete=False, error=repr(error), seconds=time.perf_counter() - started)
        _write_report(report)
        raise
    return model
