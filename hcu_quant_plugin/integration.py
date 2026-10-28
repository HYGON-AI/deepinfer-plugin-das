"""Pinned DeepInfer integration; opt-in, external to the HCU compatibility adapter."""

import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time

from .config import ChannelFP8Config
from .integrations.bindings import bind

_INSTALLED = None


def _write_report(report):
    from hcu_adapter.ops.registry import overrides
    report["adapter_overrides"] = overrides()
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
    from .methods import BF16WvMethod, ChannelFP8LinearMethod, ChannelFP8MoEMethod
    from .direct_checkpoint import report as checkpoint_report

    root = Path(__file__).resolve().parent
    report = {'pid': os.getpid(), 'config': config.to_dict(), 'bound': [], 'excluded': [],
              'source_sha256': {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                                for p in sorted(root.rglob('*.py'))},
              'scope': 'ReplicatedLinear including Q projection weights and routed MoE use channel FP8; Wv uses BF16; original BF16/router/head and Engram policies retained',
              'indexer_quantization': 'Independent of weight loading: upstream Indexer runtime Q/K and index cache remain E2M1 FP4 with packed UE8M0 scales; this matches the supplied SGLang FP8-W8A8-MoE plus FP4-Indexer trace',
              'activation_contract': ('Linear: per-token FP8/FP32 scale; selected BF16 inputs bypass upstream block32 quantization; block32 inputs are explicitly requantized when supplied'
                                      if config.linear_backend == 'deepgemm' else 'existing block32 FP8 with packed UE8M0'),
              'gemm_math': ('Linear: native deepgemm.fp8_gemm (hipBLASLt), native BF16 output without C; FP32 scratch with C before the final cast; routed MoE backend is recorded separately'
                            if config.linear_backend == 'deepgemm' else 'BF16 dot, FP32 accumulation, FP32 row weight scale after accumulation'),
              'native_grouped_status': ('Selected explicit c9ec7b8 Pair32 candidate; model accuracy qualification is separate'
                                        if config.moe_backend == 'deepgemm' else 'Not selected; Triton grouped backend'),
              'bindings': {'model_loader.get_model': 'hcu_quant_plugin.integration.get_model wrapper',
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
        from .mhc import prepare_runtime

        report['mhc_post_runtime'] = prepare_runtime()
    if config.attention_backend == 'sglang_bf16':
        from .kv_cache import report as kv_report
        from .engram import install as install_engram

        from .bounded_replay import prepare as prepare_bounded_replay

        report['bounded_replay'] = prepare_bounded_replay(model)
        report['kv_cache_policy'] = kv_report()
        report['engram_movement_policy'] = install_engram()
        from .integrations.decode_movement import install as install_decode_movement

        report['decode_movement'] = install_decode_movement()
        from .integrations.sglang_indexer_quant import install as install_indexer_quant
        from .greedy_sampling import install as install_greedy_sampling

        report['indexer_quantization'] = install_indexer_quant()
        report['greedy_sampling'] = install_greedy_sampling()
        from .lm_head import install as install_lm_head

        report['lm_head_boundary'] = install_lm_head()
    label = 'HCU_QUANT_BOUND'
    started = time.perf_counter()
    if config.moe_backend == 'deepgemm':
        import deepgemm
        from deepgemm.version import git_hash

        report['native_grouped_provider'] = {'python_file': deepgemm.__file__, 'git_hash': git_hash}
        report['activation_contract'] = {
            'linear': ('per-token FP8/FP32 scales, requantized from block32 when supplied'
                       if config.linear_backend == 'deepgemm' else 'existing block32 FP8/packed UE8M0'),
            'moe': 'block32 FP8/packed UE8M0 decoded and requantized to per-token FP8/FP32 scales',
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
            from .activation_inputs import prepare as prepare_activation_inputs

            report['dense_input_policy'] = prepare_activation_inputs(model)
        if config.shared_input_policy == 'sglang_bf16':
            from .shared_experts import prepare as prepare_shared_inputs

            report['shared_input_policy'] = prepare_shared_inputs(model)
        if config.prefill_backend == 'sglang':
            from .normal_prefill import prepare as prepare_normal_prefill
            from .integrations.router_bridge import prepare as prepare_router

            report['prefill_policy'] = prepare_normal_prefill(model)
            report['router_bridge'] = prepare_router(model)
        if config.shared_input_policy == 'sglang_bf16' or config.attention_backend == 'sglang_bf16':
            from .kernels.sglang_native import prepare as prepare_native_kernels

            prepare_native_kernels()
        modules = list(model.named_modules())
        if config.attention_backend == 'sglang_bf16':
            from .kernels.sglang_attention import prepare_rope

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
            draft_moes = [layer for layer in draft.modules() if isinstance(layer, DeepseekMoE)]
            if len(draft_moes) != 3 or any(
                    (layer.hidden_size, layer.num_physical_experts, layer.num_physical_topk) != (5120, 128, 3)
                    for layer in draft_moes):
                raise RuntimeError('Unsupported DSpark draft expert layout')
            draft_moe_ids = {id(layer) for layer in draft_moes}
            report['dspark'] = {
                'status': 'candidate', 'draft_layers': 3, 'max_proposals': 5,
                'target_layer_ids': list(draft.target_layer_ids),
                'target_decode_backend': 'masked_ll',
                'draft_decode_backend': config.draft_decode_backend,
                'draft_experts': 128, 'draft_topk': 3,
                'buffer_policy': 'One target 384/top6 LL allocation. Masked draft maps 128/top3 expert IDs into the first 16 of each rank\'s 48 slots, pads three inactive routes, and computes only those 16 experts. Contiguous remains an explicit control arm.',
            }
        if config.mhc_backend in ('sglang_stats', 'sglang'):
            from .kernels.native_mhc import prepare_model_weight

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
                from .kernels.native_mhc import prepare_draft_weight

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
                    from .attention import prepare

                    report.setdefault('attention_boundaries', []).append(
                        {'module': prefix, **prepare(layer)})
                method = BF16WvMethod()
                record = method.process_weights_after_loading(layer)
                report['bound'].append({'module': prefix + '.wv_weight', 'method': type(method).__name__, 'weights': record})
                print(label, prefix, 'Wv BF16', flush=True)
            if isinstance(layer, DeepseekMoE):
                method = ChannelFP8MoEMethod(config.moe_backend)
                record = method.process_weights_after_loading(layer)
                references = _refresh_expert_references(layer, moe_indices[id(layer)])
                report['bound'].append({'module': prefix, 'method': type(method).__name__,
                                            'weights': record, 'eplb_references': references})
                print(label, prefix, 'MoE', flush=True)
            elif isinstance(layer, ReplicatedLinear):
                if layer.weight.dtype != torch.float8_e4m3fn:
                    report['excluded'].append({'module': prefix, 'reason': 'official BF16/FP32 policy retained'})
                else:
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
        _write_report(report)
        if config.decode_backend == 'masked_ll':
            from .kernels import masked_decode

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


def _refresh_expert_references(layer, global_index):
    """Release stale EPLB views after replacing storage, with shuffling disabled."""
    from deepinfer.model_executor import eplb
    import torch

    manager = eplb.current()
    if manager is None or global_index >= manager.num_moe_layers:
        raise RuntimeError('Expected the pinned EPLB layer reference table')
    balancer, index = manager._layer_refs[global_index]
    if balancer._rearrangement_interval != 0 or balancer._shuffle_initialized:
        raise RuntimeError('Cannot replace EPLB storage while rearrangement is active')
    weights = [layer.gate_up_proj_weight, layer.down_proj_weight]
    old = balancer._expert_weights[index]
    record = {'old_weight_shapes': [list(weight.shape) for weight in old[:2]],
              'old_weight_strides': [list(weight.stride()) for weight in old[:2]],
              'same_parameter_objects': [old[i] is weights[i] for i in range(2)],
              'allocated_before_refresh': torch.cuda.memory_allocated()}
    weights += [weight.sf.mT for weight in weights]
    balancer._expert_weights[index] = [weight.mT if weight.stride(-1) != 1 else weight for weight in weights]
    del old
    record['allocated_after_refresh'] = torch.cuda.memory_allocated()
    return record


def _install(config=None):
    """Install once after adapter bootstrap, before constructing the LLM."""
    global _INSTALLED
    config = ChannelFP8Config() if config is None else config
    if not isinstance(config, ChannelFP8Config):
        raise TypeError('Expected ChannelFP8Config')
    if _INSTALLED is not None:
        if _INSTALLED != config:
            raise RuntimeError('Cannot change quantization policy inside a model process')
        return
    from deepinfer.model_executor import model_loader
    from deepinfer import envs
    from deepinfer.model_executor.layers.linear import ReplicatedLinear
    from deepinfer.model_executor.models.v4_modules import mlp
    from .methods import ChannelFP8MoEMethod
    import deep_gemm

    if envs.DEEPINFER_EXPERT_REARRANGEMENT_STEP_INTERVAL != 0:
        raise NotImplementedError('Channel-FP8 EPLB weight/scale migration is not yet qualified; disable rearrangement')

    if not hasattr(model_loader, 'load_hf_checkpoint') or not hasattr(ReplicatedLinear, '_flatten_output'):
        raise RuntimeError('Unsupported DeepInfer loading/Linear interface')
    source = Path(model_loader.__file__).read_bytes()
    expected = os.environ.get('HCU_QUANT_LOADER_SHA256')
    if expected is None or hashlib.sha256(source).hexdigest() != expected:
        raise RuntimeError('DeepInfer loader does not match the explicit source pin')
    from .direct_checkpoint import install as install_checkpoint_loader

    install_checkpoint_loader(logical_attention=config.attention_backend == 'sglang_bf16')
    original_get_model = model_loader.get_model
    original_linear = ReplicatedLinear.apply_weight_fp8
    original_grouped = mlp._grouped_gemm
    original_einsum = deep_gemm.fp8_einsum
    original_moe_forward = mlp.DeepseekMoE.forward
    if config.decode_backend == 'masked_ll':
        expected_nextn = 5 if config.enable_dspark else 0
        if envs.DEEPINFER_USE_NEXTN_DECODE != expected_nextn:
            raise ValueError(f'This plugin policy requires NEXTN={expected_nextn}')
        if config.enable_dspark:
            from deepinfer.model_executor.models.mtp import dflash

            if envs.DEEPINFER_ENABLE_MTP_VARLEN:
                raise NotImplementedError('Initial DSpark qualification requires fixed-length verification')
            if hashlib.sha256(Path(dflash.__file__).read_bytes()).hexdigest() != '12ebfb9c793062844d40e0fab17164d5365d965c318f8b9f0f4adf51b3afb684':
                raise RuntimeError('DSpark requires the qualified DeepInfer draft source pin')
        if hashlib.sha256(Path(mlp.__file__).read_bytes()).hexdigest() != '2541bcc83b178a9e2f18b387b301d60111d6d603e18e2d31df38196b03d290dd':
            raise RuntimeError('masked_ll requires the qualified DeepInfer MoE source pin')

    def moe_forward(layer, hidden_states, hidden_states_bf16, input_metadata):
        if config.prefill_backend == 'sglang' and input_metadata.is_prompt:
            from .normal_prefill import forward as normal_forward

            return normal_forward(layer, hidden_states_bf16, input_metadata)
        if config.shared_input_policy == 'sglang_bf16':
            from .shared_experts import attach_raw

            hidden_states = attach_raw(hidden_states, hidden_states_bf16)
        if (config.decode_backend != 'masked_ll' or input_metadata.is_prompt
                or getattr(layer, '_hcu_decode_backend', None) == 'contiguous'):
            return original_moe_forward(layer, hidden_states, hidden_states_bf16, input_metadata)
        from .kernels import masked_decode

        if layer.use_mega_moe or getattr(layer, '_hcu_channel_method', None) is None:
            raise RuntimeError('masked_ll requires bound EPBuffer experts')
        indices, weights = layer.gate_forward(hidden_states_bf16, input_metadata)
        import torch

        current = torch.cuda.current_stream()
        shared_stream = masked_decode.shared_stream()
        shared_stream.wait_stream(current)
        with torch.cuda.stream(shared_stream):
            shared = layer.shared_forward(hidden_states)
        # As in SGLang's DeepEP forward, the independent shared branch runs
        # alongside routed dispatch/GEMMs/combine, with a join before addition.
        output = masked_decode.routed(
            hidden_states_bf16, indices, weights, layer.gate_up_proj_weight,
            layer.down_proj_weight, layer.swiglu_clamp_value, layer._eplb_layer().expert_count,
            draft=getattr(layer, '_hcu_dspark_draft', False))
        current.wait_stream(shared_stream)
        if shared is not None:
            if not torch.cuda.is_current_stream_capturing():
                shared.record_stream(current)
            output = output + shared
        return output

    def get_model(*args, **kwargs):
        return _bind_model(original_get_model(*args, **kwargs), config)

    def linear(layer, x, bias=None, out_acc=None):
        if config.dense_input_policy == 'attention_bf16' or config.shared_input_policy == 'sglang_bf16':
            from .activation_inputs import observe

            observe(layer, x)
        method = getattr(layer, '_hcu_channel_method', None)
        return original_linear(layer, x, bias, out_acc) if method is None else method.apply(layer, x, bias, out_acc)

    def grouped(a, b, d, psum, expected_m, fp8_a, fp4_b):
        if isinstance(b, tuple) and getattr(b[1], 'hcu_channel_fp8', False):
            if not fp8_a or fp4_b:
                raise RuntimeError('Channel-FP8 experts must use the FP8-by-FP8 runtime contract')
            return ChannelFP8MoEMethod.apply_grouped(a, b, d, psum)
        return original_grouped(a, b, d, psum, expected_m, fp8_a, fp4_b)

    def einsum(expr, a, b, d, c=None, recipe=(1, 128, 128), epilogue=None):
        if isinstance(b, tuple) and getattr(b[1], 'hcu_bf16_wv', False):
            from .kernels.wv_bf16 import wv_einsum

            return wv_einsum(expr, a, b, d, c, recipe, epilogue)
        return original_einsum(expr, a, b, d, c, recipe, epilogue)

    # WorkerBase may import get_model by value. Update only exact holders.
    for name, module in list(sys.modules.items()):
        if name.startswith('deepinfer.') and getattr(module, 'get_model', None) is original_get_model:
            bind(module, 'get_model', get_model)
    bind(model_loader, 'get_model', get_model)
    bind(ReplicatedLinear, 'apply_weight_fp8', linear)
    bind(mlp, '_grouped_gemm', grouped)
    bind(deep_gemm, 'fp8_einsum', einsum)
    if config.shared_input_policy == 'sglang_bf16':
        from .shared_experts import forward as shared_forward

        bind(mlp.DeepseekMoE, 'shared_forward', shared_forward)
    if config.decode_backend == 'masked_ll' or config.shared_input_policy == 'sglang_bf16':
        bind(mlp.DeepseekMoE, 'forward', moe_forward)
    if config.decode_backend == 'masked_ll':
        from deepinfer.model_executor.parallel_utils.userbuffer import userbuffer

        manager_type = type(userbuffer)
        original_close = manager_type.close

        def close_buffers(manager):
            from .kernels import masked_decode

            masked_decode.destroy()
            return original_close(manager)

        bind(manager_type, 'close', close_buffers)
    if config.attention_backend == 'sglang_bf16':
        from .attention import install as install_attention

        from .kv_cache import install as install_kv_cache

        from .bounded_replay import install as install_bounded_replay

        install_bounded_replay()
        install_kv_cache()
        install_attention()
    if config.mhc_backend in ('sglang_stats', 'sglang'):
        from .kernels.native_mhc import provider

        original_mhc = deep_gemm.mega_mhc
        if original_mhc.__module__ != 'hcu_adapter.kernels.lightop_ops':
            raise RuntimeError('SGLang mHC stats requires the qualified LightOp provider')
        replacement = provider(original_mhc, sglang_boundary=config.mhc_backend == 'sglang')
        for module_name, module in list(sys.modules.items()):
            if module_name.startswith('deepinfer.') and getattr(module, 'mega_mhc', None) is original_mhc:
                bind(module, 'mega_mhc', replacement)
        bind(deep_gemm, 'mega_mhc', replacement)
        if config.mhc_backend == 'sglang':
            from .mhc import install as install_full_mhc

            install_full_mhc()
    if config.indexer_logits_dtype == 'fp32':
        import inspect
        from .kernels.indexer_logits import candidate_block_max_fp32, fp32_provider
        from .integrations.index_bridge import install as install_index_bridge
        from .integrations.router_bridge import install as install_router_bridge
        from .integrations.topk_bridge import install as install_topk_bridge
        from deepinfer.model_executor.models.v4_modules import index_attn

        if hashlib.sha256(Path(index_attn.__file__).read_bytes()).hexdigest() != 'e269196c3c8d2db7041f7f1073597b8023dc4ecd58b40303ebf392171c02d462':
            raise RuntimeError('Indexer FP32 requires the qualified DeepInfer Indexer source pin')
        install_index_bridge()
        install_router_bridge()
        install_topk_bridge()
        original_candidate = index_attn.candidate_block_max

        names = ('fp8_fp4_mqa_logits', 'fp8_fp4_sparse_mqa_logits',
                 'fp8_fp4_paged_mqa_logits', 'fp8_fp4_paged_sparse_mqa_logits')
        providers = {name: getattr(deep_gemm, name) for name in names}
        for name, provider in providers.items():
            if (provider.__module__ != 'hcu_adapter.kernels.lightop_mqa'
                    or 'output_dtype' not in inspect.signature(provider).parameters):
                raise RuntimeError(f'Indexer FP32 requires the qualified LightOp adapter: {name}')
        for name, provider in providers.items():
            from .integrations.native_indexer import paged_sparse_decode

            replacement = fp32_provider(provider, sparse_decode=paged_sparse_decode)
            for module_name, module in list(sys.modules.items()):
                if module_name.startswith('deepinfer.') and getattr(module, name, None) is provider:
                    bind(module, name, replacement)
            bind(deep_gemm, name, replacement)
        for module_name, module in list(sys.modules.items()):
            if module_name.startswith('deepinfer.') and getattr(module, 'candidate_block_max', None) is original_candidate:
                bind(module, 'candidate_block_max', candidate_block_max_fp32)
    _INSTALLED = config
    if config.linear_backend == 'deepgemm' or config.moe_backend == 'deepgemm':
        import atexit

        def save_native_usage():
            from .kernels.native_channel_fp8 import usage
            from .kernels.native_grouped_fp8 import usage as grouped_usage
            import deepgemm

            value = {'pid': os.getpid(), 'backend': 'deepgemm.fp8_gemm',
                     'backend_file': deepgemm.__file__, 'counts': usage(),
                     'grouped_counts': grouped_usage(),
                     'counting_scope': 'Python dispatches including loading/warmup; graph replay does not increment Python counters'}
            optimized = sys.modules.get('hcu_adapter.kernels.lightop_ops')
            value['lightop_counts'] = {} if optimized is None else optimized.usage()
            attention = sys.modules.get('hcu_adapter.kernels.native_flashmla')
            value['flashmla_counts'] = {} if attention is None else attention.usage()
            decode = sys.modules.get('hcu_quant_plugin.kernels.masked_decode')
            value['masked_decode_counts'] = {} if decode is None else decode.usage()
            normal = sys.modules.get('hcu_quant_plugin.kernels.normal_prefill')
            value['normal_prefill_counts'] = {} if normal is None else normal.usage()
            indexer = sys.modules.get('hcu_quant_plugin.kernels.indexer_logits')
            value['indexer_fp32_counts'] = {} if indexer is None else indexer.usage()
            mhc = sys.modules.get('hcu_quant_plugin.kernels.native_mhc')
            value['mhc_stats_counts'] = {} if mhc is None else mhc.usage()
            greedy = sys.modules.get('hcu_quant_plugin.greedy_sampling')
            value['greedy_sampling_counts'] = {} if greedy is None else greedy.usage()
            template = os.environ.get('HCU_QUANT_REPORT')
            if template:
                target = Path(template.replace('{pid}', str(os.getpid()))).with_suffix('.native-runtime.json')
                target.write_text(json.dumps(value, indent=2) + '\n')
            print('HCU_NATIVE_FP8_USAGE', json.dumps(value, sort_keys=True), flush=True)

        atexit.register(save_native_usage)
    print('HCU_QUANT_INSTALLED', json.dumps(config.to_dict(), sort_keys=True), flush=True)


_INSTALL_ERROR = None


def install(config=None):
    global _INSTALL_ERROR
    if _INSTALL_ERROR is not None:
        raise RuntimeError("Plugin installation failed; start a fresh worker") from _INSTALL_ERROR
    try:
        return _install(config)
    except Exception as error:
        _INSTALL_ERROR = error
        raise
