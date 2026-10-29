"""Read the serialized SGLang channel-FP8 checkpoint without requantizing.

Only the pinned HF loading and container-to-runtime seams are extended. The
upstream files, checkpoint files and forward numerical providers are unchanged.
"""

import hashlib
import json
from pathlib import Path
import time
from .integrations.bindings import bind

_INFO = {}
_REPORT = None
_INSTALLED = False
_LOGICAL_ATTENTION = None


def _channel(path):
    config = json.loads((Path(path) / 'config.json').read_text())
    return config.get('quantization_config', {}).get('is_per_channel') is True


def _require_channel(path):
    if not _channel(path):
        raise ValueError(
            'This plugin requires a serialized channel-FP8 checkpoint, such as '
            'DeepSeek-V4.1-Flash-Channel-FP8. Runtime weight conversion was removed.'
        )


def _info(path):
    path = Path(path).resolve()
    _require_channel(path)
    if path in _INFO:
        return _INFO[path]
    raw = json.loads((path / 'model.safetensors.index.json').read_text())['weight_map']
    actual = {}
    index = {}
    headers = {}
    stored_index = {}
    for shard in set(raw.values()):
        with (path / shard).open('rb') as handle:
            prefix = handle.read(8)
            size = int.from_bytes(prefix, 'little')
            if len(prefix) != 8 or not 0 < size < 100_000_000:
                raise ValueError(f'Invalid safetensors header: {shard}')
            header = json.loads(handle.read(size))
        for name, entry in header.items():
            if name != '__metadata__':
                if name in headers:
                    raise ValueError(f'Duplicate checkpoint tensor: {name}')
                headers[name] = entry
                stored_index[name] = shard
    # Converted checkpoints can retain the original index's .scale entries.
    # Validate those references against actual headers, then build an in-memory
    # index of stored tensors. Never rewrite the checkpoint or recreate scales.
    renamed = omitted = 0
    for name, shard in raw.items():
        resolved = name
        if name not in headers and name.endswith('.scale'):
            prefix = name.removesuffix('.scale')
            resolved = prefix + '.weight_scale_inv'
            if resolved not in headers:
                weight = prefix + '.weight'
                if headers.get(weight, {}).get('dtype') == 'BF16' and stored_index[weight] == shard:
                    omitted += 1
                    continue
            renamed += 1
        if stored_index.get(resolved) != shard:
            raise ValueError(f'Missing or misplaced checkpoint tensor: {name} in {shard}')
    for name, shard in stored_index.items():
        alias = name.removesuffix('.weight_scale_inv') + '.scale' if name.endswith('.weight_scale_inv') else name
        if alias in actual:
            raise ValueError(f'Ambiguous channel checkpoint key: {alias}')
        actual[alias], index[alias] = name, shard
    value = {'raw_index': stored_index, 'index': index, 'actual': actual, 'headers': headers,
             'index_scale_aliases': renamed, 'index_absent_bf16_scales': omitted}
    _INFO[path] = value
    return value


def _coverage(gpt_cfg, *, hf_dir):
    from deepinfer.hugging_face.weights import build_coverage

    return build_coverage(_info(hf_dir)['index'], gpt_cfg=gpt_cfg)


def _mark(scale):
    scale.hcu_channel_fp8 = True
    return scale


def _prepare_meta(model, model_cfg):
    import torch
    from deepinfer.hugging_face.parameters import model_params

    path = model_cfg.hcu_channel_checkpoint
    info = _info(path)
    coverage = _coverage(model_cfg.gpt, hf_dir=path)
    params = model_params(model)
    for name, names in coverage.tensors.items():
        param = params.get(name)
        if param is None:
            continue
        entries = [info['headers'][info['actual'][key]] for key in names]
        dtypes = {entry['dtype'] for entry in entries}
        if len(dtypes) != 1:
            raise ValueError(f'Mixed dtypes in fused parameter: {name}')
        dtype = {'BF16': torch.bfloat16, 'F32': torch.float32,
                 'F8_E4M3': torch.float8_e4m3fn}[entries[0]['dtype']]
        shape = tuple(entries[0]['shape']) if len(entries) == 1 else (
            sum(entry['shape'][0] for entry in entries), *entries[0]['shape'][1:])
        if tuple(param.shape) != shape:
            raise ValueError(f'{name}: checkpoint shape {shape} != model shape {tuple(param.shape)}')
        if param.dtype != dtype:
            if not param.is_meta:
                raise ValueError(f'Unexpected materialized dtype change: {name}')
            param.data = torch.empty(shape, dtype=dtype, device='meta')
        if dtype == torch.float8_e4m3fn:
            param.sf = _mark(torch.empty((shape[0], 1), dtype=torch.float32, device='meta'))
        elif hasattr(param, 'sf'):
            del param.sf
    for name, experts in coverage.expert_tensors.items():
        param = params.get(name)
        if param is None:
            continue
        entries = [info['headers'][info['actual'][key]] for key in experts[0]]
        n = sum(entry['shape'][0] for entry in entries)
        k = entries[0]['shape'][1]
        count = param.n_experts
        if tuple(param.shape) != (count * k, n) or any(entry['dtype'] != 'F8_E4M3' for entry in entries):
            raise ValueError(f'Unexpected channel expert shape: {name}, {param.shape}')
        param.data = torch.empty((count, n, k), dtype=torch.float8_e4m3fn, device='meta')
        param.sf = _mark(torch.empty((count, n, 1), dtype=torch.float32, device='meta'))
    return model


def _load(model, *, hf_dir, hf_coverage):
    import torch
    from deepinfer.hugging_face import model_params, validate_hf_shapes
    from deepinfer.hugging_face.names import scale_name
    from deepinfer.hugging_face.weights import _TensorReader, _load_engram_tables, _local_expert_ids

    global _REPORT
    started = time.perf_counter()
    info = _info(hf_dir)
    params = model_params(model)
    if missing := set(params) - hf_coverage.model_names():
        raise ValueError(f'Uncovered channel checkpoint parameters: {sorted(missing)}')
    validate_hf_shapes(params, hf_coverage, hf_dir=hf_dir)
    record = {'checkpoint': str(Path(hf_dir).resolve()), 'mode': 'direct_channel_fp8',
              'index_scale_aliases': info['index_scale_aliases'],
              'index_absent_bf16_scales': info['index_absent_bf16_scales'],
              'requantized_weights': 0, 'copied_tensors': 0, 'copied_bytes': 0,
              'verified_tensors': 0, 'ordinary_parameters': 0, 'expert_parameters': 0,
              'local_expert_slices': 0, 'complete': False}
    _REPORT = record

    class Reader(_TensorReader):
        def read(self, name, device):
            return super().read(info['actual'][name], device)

    def copy(destination, source, name):
        if destination.shape != source.shape or destination.dtype != source.dtype:
            raise ValueError(f'{name}: direct copy requires identical shape and dtype')
        destination.copy_(source)
        record['copied_tensors'] += 1
        record['copied_bytes'] += source.numel() * source.element_size()
        # Loading-only verification. Never used in forward or graph capture.
        if not torch.equal(destination.reshape(-1).view(torch.uint8), source.reshape(-1).view(torch.uint8)):
            raise ValueError(f'{name}: checkpoint byte equality failed')
        record['verified_tensors'] += 1
        if record['verified_tensors'] % 2000 == 0:
            print('HCU_CHANNEL_CHECKPOINT_PROGRESS', record['verified_tensors'],
                  record['copied_bytes'], name, flush=True)

    with Reader(Path(hf_dir), info['raw_index']) as reader:
        for name, names in sorted(hf_coverage.tensors.items()):
            param = params.get(name)
            if param is None:
                continue
            source = reader.read_concat(names, param.device)
            copy(param.data, source, name)
            if param.dtype == torch.float8_e4m3fn:
                scale = reader.read_concat((scale_name(key) for key in names), param.device)
                if scale.dtype != torch.float32 or tuple(scale.shape) != (param.shape[0], 1):
                    raise ValueError(f'{name}: expected unchanged FP32 channel scales')
                param.sf = _mark(torch.empty_like(scale))
                copy(param.sf, scale, name + '.scale')
            record['ordinary_parameters'] += 1
        ids_by_name = _local_expert_ids(model, params)
        for name, experts in sorted(hf_coverage.expert_tensors.items()):
            param = params.get(name)
            if param is None:
                continue
            ids = ids_by_name[name]
            if len(ids) != param.shape[0] or param.dtype != torch.float8_e4m3fn:
                raise ValueError(f'{name}: invalid local channel expert layout')
            param.sf = _mark(torch.empty((*param.shape[:2], 1), dtype=torch.float32, device=param.device))
            for local, expert in enumerate(ids):
                names = experts[expert]
                source = reader.read_concat(names, param.device)
                copy(param.data[local], source, f'{name}[{expert}]')
                scale = reader.read_concat((scale_name(key) for key in names), param.device)
                copy(param.sf[local], scale, f'{name}[{expert}].scale')
                record['local_expert_slices'] += 1
            record['expert_parameters'] += 1
    # Engram keeps its original FP8 bytes and UE8M0 table scales in this
    # checkpoint; preserve the upstream bounded row reader and ENP sharding.
    record['engram'] = _load_engram_tables(params, hf_coverage, Path(hf_dir))
    record.update(complete=True, seconds=time.perf_counter() - started)
    print('HCU_CHANNEL_CHECKPOINT_LOADED', json.dumps(record), flush=True)


def report():
    return _REPORT


def install(*, logical_attention=False):
    global _INSTALLED, _LOGICAL_ATTENTION
    if _INSTALLED:
        if _LOGICAL_ATTENTION != logical_attention:
            raise RuntimeError('Cannot change attention weight layout after loader installation')
        return
    import torch
    from deepinfer import hugging_face
    from deepinfer.hugging_face import config as hf_config
    from deepinfer.model_executor import model_loader
    from deepinfer.model_executor.layers.linear import ReplicatedLinear
    from deepinfer.model_executor.models import deepseek
    from deepinfer.model_executor.models.mtp import dflash
    from deepinfer.model_executor.models.v4_modules import attn, mlp, utils
    from deepinfer.model_executor.utils import reconstruct_param
    from .channel_config import load_hf_model_config
    from .kernels.channel_layout_emu import permute_q_rows, permute_wv_bf16

    upstream = Path(model_loader.__file__).resolve().parents[2]
    pins = {'deepinfer/hugging_face/config.py': '978c863928ece0e7f81c3e619c02d1287ade442f9282d7eb67bc739411595e49', 'deepinfer/hugging_face/weights.py': '7d2cbad153411ee5876278bf90c970944f5ccc05700fbe67f1d0a246d7ae321d', 'deepinfer/hugging_face/loading.py': 'd65964296fcf69e6b80e958e45bf5d99ac6b8e6f0c667ffef1ed5788757cf414', 'deepinfer/model_executor/models/deepseek.py': '881fe2839b34d191ffd50ca6d5b7b57443b43ed8d811e204e4d48164f31f613a', 'deepinfer/model_executor/models/v4_modules/attn.py': 'cb228c8fd4c76200e2ec266c51872107cfe7b384fdc88458b3d1c0ff101f3116', 'deepinfer/model_executor/models/v4_modules/mlp.py': '2541bcc83b178a9e2f18b387b301d60111d6d603e18e2d31df38196b03d290dd', 'deepinfer/model_executor/models/v4_modules/containers.py': '1e1b48b06ed5319515f601ae59fc2ca0bdabf22bd6b3e88a8d1029f7d29f5e9e', 'deepinfer/model_executor/models/mtp/dflash.py': '12ebfb9c793062844d40e0fab17164d5365d965c318f8b9f0f4adf51b3afb684'}
    for relative, digest in pins.items():
        if hashlib.sha256((upstream / relative).read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"Direct channel loader requires pinned source: {relative}")

    original_build = model_loader.build_model_on_meta
    original_linear = ReplicatedLinear.__init__
    original_merge = utils.merge_linear_weights
    original_clone = dflash._clone_linear_weight

    def config(path):
        _require_channel(Path(path).parent)
        return load_hf_model_config(path)

    def coverage(gpt_cfg, *, hf_dir):
        if not gpt_cfg.get('hcu_channel_checkpoint'):
            raise ValueError('Direct channel-FP8 configuration is required')
        return _coverage(gpt_cfg, hf_dir=hf_dir)

    def build(model_cfg):
        if not model_cfg.get('hcu_channel_checkpoint'):
            raise ValueError('Direct channel-FP8 configuration is required')
        return _prepare_meta(original_build(model_cfg), model_cfg)

    def load(model, *, hf_dir, hf_coverage):
        _require_channel(hf_dir)
        return _load(model, hf_dir=hf_dir, hf_coverage=hf_coverage)

    def linear(self, input_size, output_size, use_fp32_output=False, *, weight, bias=None):
        if not getattr(getattr(weight, 'sf', None), 'hcu_channel_fp8', False):
            if weight.element_size() == 1:
                raise ValueError('FP8 Linear requires directly loaded channel scales')
            return original_linear(self, input_size, output_size, use_fp32_output, weight=weight, bias=bias)
        if use_fp32_output or tuple(weight.shape) != (output_size, input_size):
            raise ValueError('Unsupported channel Linear shape/output policy')
        torch.nn.Module.__init__(self)
        self.input_size, self.output_size = input_size, output_size
        self.use_fp32_output = False
        self.weight = reconstruct_param(weight)
        if bias is None:
            self.register_parameter('bias', None)
        else:
            self.bias = bias

    def merge(weights, dim=0):
        channel = [getattr(getattr(weight, 'sf', None), 'hcu_channel_fp8', False) for weight in weights]
        if any(channel) and (not all(channel) or dim != 0):
            raise ValueError('Only complete channel-FP8 row concatenation is supported')
        result = original_merge(weights, dim=dim)
        if all(channel):
            _mark(result.sf)
        return result

    def moe(src_w, n_experts, use_fp4=False):
        if not getattr(getattr(src_w, 'sf', None), 'hcu_channel_fp8', False):
            raise ValueError('MoE requires directly loaded channel-FP8 weights')
        if use_fp4 or src_w.ndim != 3 or src_w.shape[0] != n_experts:
            raise ValueError('Direct channel experts require logical [E,N,K] FP8 storage')
        return reconstruct_param(src_w)

    def clone(weight):
        result = original_clone(weight)
        if getattr(getattr(weight, 'sf', None), 'hcu_channel_fp8', False):
            _mark(result.sf)
        return result

    def q(self):
        weight = self.q_b_proj.weight
        if not getattr(getattr(weight, 'sf', None), 'hcu_channel_fp8', False):
            raise ValueError('Q projection requires directly loaded channel-FP8 weights')
        if logical_attention:
            return
        rows = self.num_heads * self.qk_head_dim
        moved, scale = permute_q_rows(weight[:rows], weight.sf[:rows], self.num_heads, self.qk_head_dim)
        weight.data[:rows].copy_(moved)
        weight.sf[:rows].copy_(scale)

    def wv(self, attn_module, cfg):
        source = attn_module.Wv.weight
        if source.dtype != torch.bfloat16 or not cfg.get('hcu_channel_checkpoint'):
            raise ValueError('Wv requires directly loaded BF16 weights')
        weight = source.view(self.n_wv_group, self.o_head_dim, self.wv_group_dim)
        if self.use_fused_norm_rope_attn_rope_cast and not logical_attention:
            weight = permute_wv_bf16(weight, self.num_heads // self.n_wv_group, self.qk_head_dim)
        self.wv_weight = torch.nn.Parameter(weight, requires_grad=False)
        self.wv_weight.sf = torch.empty(0, dtype=torch.float32, device=weight.device)
        self.wv_weight.sf.hcu_bf16_wv = True
        self._hcu_logical_attention = logical_attention
        self.einsum_out_clamp_value = getattr(attn_module, 'einsum_out_clamp_value', None)
        self.use_fp8_einsum_output = self.einsum_out_clamp_value is None
        self.out_proj = ReplicatedLinear(self.n_wv_group * self.o_head_dim, cfg.hidden_size,
                                         weight=attn_module.out_proj.weight)

    hf_config.load_hf_model_config = hugging_face.load_hf_model_config = config
    bind(hugging_face, 'prepare_hf_coverage', coverage)
    model_loader.build_model_on_meta = deepseek.build_model_on_meta = build
    model_loader.load_hf_checkpoint = deepseek.load_hf_checkpoint = load
    bind(ReplicatedLinear, '__init__', linear)
    utils.merge_linear_weights = attn.merge_linear_weights = dflash.merge_linear_weights = merge
    bind(dflash, '_clone_linear_weight', clone)
    bind(mlp, 'process_moe_weight', moe)
    bind(attn.V4AttentionBase, '_permute_q_b_proj_for_fused', q)
    bind(attn.V4AttentionBase, '_init_wv_o_proj', wv)
    _LOGICAL_ATTENTION = logical_attention
    _INSTALLED = True
