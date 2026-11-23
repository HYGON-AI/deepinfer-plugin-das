import hashlib
import json
import os
from pathlib import Path
import sys

from hcu_quant_plugin.config import ChannelFP8Config
from hcu_quant_plugin.integrations.bindings import bind
from .model import _bind_model

_INSTALLED = None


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
    from hcu_quant_plugin.layers.channel_fp8 import ChannelFP8MoEMethod
    import deep_gemm


    if not hasattr(model_loader, 'load_hf_checkpoint') or not hasattr(ReplicatedLinear, '_flatten_output'):
        raise RuntimeError('Unsupported DeepInfer loading/Linear interface')
    source = Path(model_loader.__file__).read_bytes()
    expected = os.environ.get('HCU_QUANT_LOADER_SHA256')
    if expected is None or hashlib.sha256(source).hexdigest() != expected:
        raise RuntimeError('DeepInfer loader does not match the explicit source pin')
    from hcu_quant_plugin.direct_checkpoint import install as install_checkpoint_loader

    install_checkpoint_loader(logical_attention=config.attention_backend == 'sglang_bf16')
    if config.eplb_stage_maps:
        from hcu_quant_plugin.integrations.eplb_transfer import install as install_eplb_transfer

        install_eplb_transfer()
    if config.vision_policy in ('sglang_bf16', 'sglang_bf16_fused'):
        from hcu_quant_plugin.integrations.vision_policy import install as install_vision_policy

        install_vision_policy(fused_rope=config.vision_policy == 'sglang_bf16_fused')
    if config.packed_decode_inputs:
        from hcu_quant_plugin.integrations.input_transfer import install as install_input_transfer

        install_input_transfer()
    original_get_model = model_loader.get_model
    original_linear = ReplicatedLinear.apply_weight_fp8
    original_grouped = mlp._grouped_gemm
    original_einsum = deep_gemm.fp8_einsum
    original_moe_forward = mlp.DeepseekMoE.forward
    if config.decode_backend in ('masked_ll', 'megamoe'):
        expected_nextn = 5 if config.enable_dspark else 0
        if envs.DEEPINFER_USE_NEXTN_DECODE != expected_nextn:
            raise ValueError(f'This plugin policy requires NEXTN={expected_nextn}')
        if config.enable_dspark:
            from deepinfer.model_executor.models.mtp import dflash

            if hashlib.sha256(Path(dflash.__file__).read_bytes()).hexdigest() != '12ebfb9c793062844d40e0fab17164d5365d965c318f8b9f0f4adf51b3afb684':
                raise RuntimeError('DSpark requires the qualified DeepInfer draft source pin')
        if hashlib.sha256(Path(mlp.__file__).read_bytes()).hexdigest() != '2541bcc83b178a9e2f18b387b301d60111d6d603e18e2d31df38196b03d290dd':
            raise RuntimeError('masked_ll requires the qualified DeepInfer MoE source pin')

    if config.moe_backend == 'megamoe':
        from hcu_quant_plugin.integrations.megamoe import install as install_megamoe

        install_megamoe()

    def moe_forward(layer, hidden_states, hidden_states_bf16, input_metadata):
        if config.moe_backend == 'megamoe':
            from hcu_quant_plugin.models.deepseek_v41.methods.megamoe import forward

            return forward(layer, hidden_states_bf16, input_metadata)
        if config.prefill_backend == 'sglang' and input_metadata.is_prompt:
            from hcu_quant_plugin.models.deepseek_v41.methods.normal_prefill import forward as normal_forward

            return normal_forward(layer, hidden_states_bf16, input_metadata)
        if config.shared_input_policy == 'sglang_bf16':
            from hcu_quant_plugin.models.deepseek_v41.methods.shared_experts import attach_raw

            hidden_states = attach_raw(hidden_states, hidden_states_bf16)
        if (config.decode_backend != 'masked_ll' or input_metadata.is_prompt
                or getattr(layer, '_hcu_decode_backend', None) == 'contiguous'):
            return original_moe_forward(layer, hidden_states, hidden_states_bf16, input_metadata)
        from hcu_quant_plugin.kernels import masked_decode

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
        if config.scale_routed_output:
            from hcu_quant_plugin.kernels.moe_output_emu import merge

            return merge(shared, output, layer._hcu_routed_output_scale)
        if shared is not None:
            output = output + shared
        return output

    def get_model(*args, **kwargs):
        return _bind_model(original_get_model(*args, **kwargs), config)

    def linear(layer, x, bias=None, out_acc=None):
        if config.dense_input_policy == 'attention_bf16' or config.shared_input_policy == 'sglang_bf16':
            from hcu_quant_plugin.models.deepseek_v41.methods.activation_inputs import observe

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
            from hcu_quant_plugin.kernels.wv_bf16_emu import wv_einsum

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
        from hcu_quant_plugin.models.deepseek_v41.methods.shared_experts import forward as shared_forward

        bind(mlp.DeepseekMoE, 'shared_forward', shared_forward)
    if config.decode_backend == 'masked_ll' or config.shared_input_policy == 'sglang_bf16':
        bind(mlp.DeepseekMoE, 'forward', moe_forward)
    if config.decode_backend == 'masked_ll':
        from deepinfer.model_executor.parallel_utils.userbuffer import userbuffer

        manager_type = type(userbuffer)
        original_close = manager_type.close

        def close_buffers(manager):
            from hcu_quant_plugin.kernels import masked_decode

            masked_decode.destroy()
            return original_close(manager)

        bind(manager_type, 'close', close_buffers)
    if config.attention_backend == 'sglang_bf16':
        from hcu_quant_plugin.models.deepseek_v41.methods.attention import install as install_attention

        from hcu_quant_plugin.models.deepseek_v41.methods.kv_cache import install as install_kv_cache

        from hcu_quant_plugin.models.deepseek_v41.methods.bounded_replay import install as install_bounded_replay

        install_bounded_replay()
        install_kv_cache()
        install_attention()
    if config.mhc_backend in ('sglang_stats', 'sglang'):
        from hcu_quant_plugin.kernels.native_mhc import provider

        original_mhc = deep_gemm.mega_mhc
        if original_mhc.__module__ != 'hcu_adapter.kernels.mhc_lightop':
            raise RuntimeError('SGLang mHC stats requires the qualified LightOp provider')
        replacement = provider(original_mhc, sglang_boundary=config.mhc_backend == 'sglang')
        for module_name, module in list(sys.modules.items()):
            if module_name.startswith('deepinfer.') and getattr(module, 'mega_mhc', None) is original_mhc:
                bind(module, 'mega_mhc', replacement)
        bind(deep_gemm, 'mega_mhc', replacement)
        if config.mhc_backend == 'sglang':
            from hcu_quant_plugin.models.deepseek_v41.methods.mhc import install as install_full_mhc

            install_full_mhc()
    if config.indexer_logits_dtype == 'fp32':
        import inspect
        from hcu_quant_plugin.kernels.indexer_logits import candidate_block_max_fp32, fp32_provider
        from hcu_quant_plugin.integrations.index_bridge import install as install_index_bridge
        from hcu_quant_plugin.integrations.router_bridge import install as install_router_bridge
        from hcu_quant_plugin.integrations.topk_bridge import install as install_topk_bridge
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
            if (provider.__module__ != 'hcu_adapter.kernels.mqa_logits_lightop'
                    or 'output_dtype' not in inspect.signature(provider).parameters):
                raise RuntimeError(f'Indexer FP32 requires the qualified LightOp adapter: {name}')
        for name, provider in providers.items():
            from hcu_quant_plugin.integrations.native_indexer import paged_sparse_decode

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
            from hcu_quant_plugin.kernels.native_channel_fp8 import usage
            from hcu_quant_plugin.kernels.native_grouped_fp8 import usage as grouped_usage
            import deepgemm

            value = {'pid': os.getpid(), 'backend': 'deepgemm.fp8_gemm',
                     'backend_file': deepgemm.__file__, 'counts': usage(),
                     'grouped_counts': grouped_usage(),
                     'counting_scope': 'Python dispatches including loading/warmup; graph replay does not increment Python counters'}
            optimized = sys.modules.get('hcu_adapter.kernels.lightop_usage')
            value['lightop_counts'] = {} if optimized is None else optimized.usage()
            attention = sys.modules.get('hcu_adapter.kernels.mla_attention_dtk')
            value['flashmla_counts'] = {} if attention is None else attention.usage()
            decode = sys.modules.get('hcu_quant_plugin.kernels.masked_decode')
            value['masked_decode_counts'] = {} if decode is None else decode.usage()
            normal = sys.modules.get('hcu_quant_plugin.kernels.normal_prefill')
            value['normal_prefill_counts'] = {} if normal is None else normal.usage()
            indexer = sys.modules.get('hcu_quant_plugin.kernels.indexer_logits')
            value['indexer_fp32_counts'] = {} if indexer is None else indexer.usage()
            mhc = sys.modules.get('hcu_quant_plugin.kernels.native_mhc')
            value['mhc_stats_counts'] = {} if mhc is None else mhc.usage()
            greedy = sys.modules.get('hcu_quant_plugin.models.deepseek_v41.methods.greedy_sampling')
            value['greedy_sampling_counts'] = {} if greedy is None else greedy.usage()
            template = os.environ.get('HCU_QUANT_REPORT')
            if template:
                target = Path(template.replace('{pid}', str(os.getpid()))).with_suffix('.native-runtime.json')
                target.write_text(json.dumps(value, indent=2) + '\n')
            print('HCU_NATIVE_FP8_USAGE', json.dumps(value, sort_keys=True), flush=True)

        atexit.register(save_native_usage)
    print('HCU_QUANT_INSTALLED', json.dumps(config.to_dict(), sort_keys=True), flush=True)
