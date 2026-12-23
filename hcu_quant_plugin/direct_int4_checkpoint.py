# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Rewrite DeepInfer meta layouts and load the INT4 checkpoint in place."""

import time
from pathlib import Path

from hcu_quant_plugin.int4_checkpoint import (
    build_coverage,
    inspect_checkpoint,
    require_channel_int4,
    scale_name,
    shape_name,
)
from hcu_quant_plugin.layers.channel_int4 import mark_int4, mark_int8

_REPORT = None
_DTYPES = {
    'BF16': 'bfloat16',
    'F32': 'float32',
    'F8_E4M3': 'float8_e4m3fn',
    'I8': 'int8',
    'I32': 'int32',
}


def _torch_dtype(name):
    import torch

    return getattr(torch, _DTYPES[name])


def coverage_for(gpt_cfg, *, hf_dir):
    return build_coverage(inspect_checkpoint(hf_dir)['index'], gpt_cfg=gpt_cfg)


def _concat_shape(entries):
    if len(entries) == 1:
        return tuple(entries[0]['shape'])
    if any(tuple(entry['shape'][1:]) != tuple(entries[0]['shape'][1:]) for entry in entries):
        raise ValueError('Fused checkpoint tensors have incompatible trailing shapes')
    return (sum(entry['shape'][0] for entry in entries), *entries[0]['shape'][1:])


def _logical_k(checkpoint, packed_name):
    from safetensors import safe_open

    info = inspect_checkpoint(checkpoint)
    shard = info['raw_index'][shape_name(packed_name)]
    with safe_open(str(checkpoint / shard), framework='pt', device='cpu') as handle:
        shape = handle.get_tensor(shape_name(packed_name))
    return int(shape[1])


def _replace_meta_parameter(model, name, param, *, shape, dtype):
    import torch

    module_name, _, attr = name.rpartition('.')
    module = model.get_submodule(module_name) if module_name else model
    replacement = torch.nn.Parameter(
        torch.empty(shape, dtype=dtype, device='meta'),
        requires_grad=False,
    )
    for key, value in param.__dict__.items():
        if key != 'sf':
            setattr(replacement, key, value)
    setattr(module, attr, replacement)
    return replacement


def prepare_meta(model, model_cfg):
    import torch
    from deepinfer.hugging_face.parameters import model_params

    path = Path(model_cfg.hcu_channel_int4_checkpoint)
    info = inspect_checkpoint(path)
    coverage = coverage_for(model_cfg.gpt, hf_dir=path)
    params = model_params(model)
    headers = info['headers']

    for name, names in coverage.tensors.items():
        param = params.get(name)
        if param is None:
            continue
        entries = [headers[key] for key in names]
        dtypes = {entry['dtype'] for entry in entries}
        if len(dtypes) != 1:
            raise ValueError(f'Mixed dtypes in fused parameter: {name}')
        dtype_name = entries[0]['dtype']
        if dtype_name not in _DTYPES:
            raise ValueError(f'{name}: unsupported checkpoint dtype {dtype_name}')
        dtype = _torch_dtype(dtype_name)
        shape = _concat_shape(entries)
        if tuple(param.shape) != shape:
            raise ValueError(f'{name}: checkpoint shape {shape} != model shape {tuple(param.shape)}')
        if not param.is_meta and param.dtype != dtype:
            raise ValueError(f'Unexpected materialized dtype change: {name}')
        if param.dtype != dtype:
            param = _replace_meta_parameter(model, name, param, shape=shape, dtype=dtype)
            params[name] = param
        if dtype == torch.int8:
            for key in names:
                scale = headers[scale_name(key)]
                if scale['dtype'] != 'F32' or tuple(scale['shape']) != (headers[key]['shape'][0], 1):
                    raise ValueError(f'{name}: expected FP32 channel scales')
            param.sf = mark_int8(torch.empty((shape[0], 1), dtype=torch.float32, device='meta'))
        elif hasattr(param, 'sf') and not getattr(param, 'is_engram', False):
            del param.sf

    for name, experts in coverage.expert_tensors.items():
        param = params.get(name)
        if param is None:
            continue
        count = getattr(param, 'n_experts', None)
        if not isinstance(count, int) or count <= 0:
            raise ValueError(f'{name}: expert parameter is missing n_experts')
        packed_names = experts[0]
        packed_entries = [headers[key] for key in packed_names]
        if any(entry['dtype'] != 'I32' for entry in packed_entries):
            raise ValueError(f'{name}: packed experts must be INT32')
        rows = sum(entry['shape'][0] for entry in packed_entries)
        packed_k = packed_entries[0]['shape'][1]
        if any(entry['shape'][1] != packed_k for entry in packed_entries):
            raise ValueError(f'{name}: fused packed widths differ')
        logical = [_logical_k(path, key) for key in packed_names]
        if len(set(logical)) != 1 or packed_k != (logical[0] + 7) // 8:
            raise ValueError(f'{name}: packed width {packed_k} does not cover K={logical}')
        if tuple(param.shape) not in {(count * logical[0], rows), (count, rows, packed_k)}:
            raise ValueError(
                f'{name}: expert shape {tuple(param.shape)} != official {(count * logical[0], rows)} '
                f'or packed {(count, rows, packed_k)}'
            )
        for key in packed_names:
            scale = headers[scale_name(key)]
            if scale['dtype'] != 'BF16' or tuple(scale['shape']) != (headers[key]['shape'][0], 1):
                raise ValueError(f'{name}: expected BF16 expert channel scales')
        param = _replace_meta_parameter(
            model,
            name,
            param,
            shape=(count, rows, packed_k),
            dtype=torch.int32,
        )
        param.sf = mark_int4(torch.empty((count, rows, 1), dtype=torch.bfloat16, device='meta'))
        param.hcu_channel_int4 = True
        param.logical_k = logical[0]
        params[name] = param
    return model


def load_checkpoint(model, *, hf_dir, hf_coverage, expert_ids=None):
    import torch
    from deepinfer.hugging_face import model_params, validate_hf_shapes
    from deepinfer.hugging_face.weights import _TensorReader, _load_engram_tables, _local_expert_ids

    global _REPORT
    started = time.perf_counter()
    hf_dir = Path(hf_dir)
    require_channel_int4(hf_dir)
    info = inspect_checkpoint(hf_dir)
    params = model_params(model)
    missing = set(params) - hf_coverage.model_names()
    if missing:
        raise ValueError(f'Uncovered Channel-INT4 parameters: {sorted(missing)[:8]}')
    validate_hf_shapes(params, hf_coverage, hf_dir=hf_dir)
    record = {
        'checkpoint': str(hf_dir.resolve()),
        'mode': 'direct_channel_int4',
        'ordinary_parameters': 0,
        'expert_parameters': 0,
        'local_expert_slices': 0,
        'copied_tensors': 0,
        'copied_bytes': 0,
        'complete': False,
    }
    _REPORT = record

    def copy(destination, source, name):
        if destination.shape != source.shape or destination.dtype != source.dtype:
            raise ValueError(f'{name}: direct copy requires identical shape and dtype')
        destination.copy_(source)
        record['copied_tensors'] += 1
        record['copied_bytes'] += source.numel() * source.element_size()

    with _TensorReader(hf_dir, info['index']) as reader:
        for name, names in sorted(hf_coverage.tensors.items()):
            param = params.get(name)
            if param is None:
                continue
            source = reader.read_concat(names, param.device)
            copy(param.data, source, name)
            if param.dtype == torch.int8:
                scale = reader.read_concat((scale_name(key) for key in names), param.device)
                if scale.dtype != torch.float32 or tuple(scale.shape) != (param.shape[0], 1):
                    raise ValueError(f'{name}: expected unchanged FP32 channel scales')
                param.sf = mark_int8(torch.empty_like(scale))
                copy(param.sf, scale, name + '.scale')
            record['ordinary_parameters'] += 1

        ids_by_name = expert_ids if expert_ids is not None else _local_expert_ids(model, params)
        for name, experts in sorted(hf_coverage.expert_tensors.items()):
            param = params.get(name)
            if param is None:
                continue
            ids = ids_by_name[name]
            if param.dtype != torch.int32 or param.ndim != 3 or len(ids) != param.shape[0]:
                raise ValueError(f'{name}: invalid local packed expert layout {tuple(param.shape)}')
            param.sf = mark_int4(torch.empty((*param.shape[:2], 1), dtype=torch.bfloat16, device=param.device))
            for local, expert in enumerate(ids):
                names = experts[expert]
                packed = reader.read_concat(names, param.device)
                copy(param.data[local], packed, f'{name}[{expert}]')
                scale = reader.read_concat((scale_name(key) for key in names), param.device)
                if scale.dtype != torch.bfloat16 or tuple(scale.shape) != (param.shape[1], 1):
                    raise ValueError(f'{name}[{expert}]: expected BF16 channel scales')
                copy(param.sf[local], scale, f'{name}[{expert}].scale')
                record['local_expert_slices'] += 1
            record['expert_parameters'] += 1

    if hf_coverage.engram_tables and any(getattr(param, 'is_engram', False) for param in params.values()):
        record['engram'] = _load_engram_tables(params, hf_coverage, hf_dir)
    else:
        record['engram'] = {'engram_tables': 0, 'engram_rows': 0, 'skipped': True}
    record.update(complete=True, seconds=time.perf_counter() - started)
    return record


def report():
    return _REPORT
