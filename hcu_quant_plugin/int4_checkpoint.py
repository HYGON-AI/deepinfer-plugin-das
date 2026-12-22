# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Read a Channel-INT4-w4a8 checkpoint without requantizing."""

import json
import re
from pathlib import Path

from deepinfer.hugging_face.names import hf_layer_module_prefix, hf_to_model
from deepinfer.hugging_face.weights import HFCoverage, _is_engram_table

_EXPERT_RE = re.compile(
    r'^(?P<prefix>layers\.\d+|mtp\.\d+)\.ffn\.experts\.(?P<expert>\d+)\.(?P<which>w1|w2|w3)\.weight_packed$'
)
_INFO = {}


def is_channel_int4(path):
    config = json.loads((Path(path) / 'config.json').read_text())
    quant = config.get('quantization_config') or {}
    return quant.get('quant_method') == 'compressed-tensors' and 'group_int4_routed_experts' in (
        quant.get('config_groups') or {}
    )


def require_channel_int4(path):
    if not is_channel_int4(path):
        raise ValueError(
            'This plugin path requires a compressed-tensors Channel-INT4-w4a8 checkpoint, '
            'such as DeepSeek-V4.1-Flash-1214-Channel-INT4-w4a8.'
        )


def inspect_checkpoint(path):
    path = Path(path).resolve()
    require_channel_int4(path)
    if path in _INFO:
        return _INFO[path]
    raw = json.loads((path / 'model.safetensors.index.json').read_text())['weight_map']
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
            if name == '__metadata__':
                continue
            if name in headers:
                raise ValueError(f'Duplicate checkpoint tensor: {name}')
            headers[name] = entry
            stored_index[name] = shard
    missing = [name for name in raw if stored_index.get(name) != raw[name]]
    if missing:
        raise ValueError(f'Index/header mismatch, first missing tensor: {missing[0]}')
    value = {'raw_index': stored_index, 'headers': headers, 'index': raw}
    _INFO[path] = value
    return value


def scale_name(weight_name):
    if weight_name.endswith('.weight_packed'):
        return weight_name[: -len('.weight_packed')] + '.weight_scale'
    if weight_name.endswith('.weight'):
        return weight_name[: -len('.weight')] + '.weight_scale'
    raise ValueError(f'No channel scale name for {weight_name}')


def shape_name(packed_name):
    return packed_name[: -len('.weight_packed')] + '.weight_shape'


def build_coverage(weight_map, *, gpt_cfg):
    n_layer = gpt_cfg.num_hidden_layers
    available = set(weight_map)
    tensors = {}
    for name in sorted(available):
        if (
            name.endswith('.scale')
            or name.endswith('.weight_scale')
            or name.endswith('.weight_shape')
            or name.endswith('.weight_packed')
            or _is_engram_table(name)
            or ('.experts.' in name and 'shared_experts' not in name)
        ):
            continue
        model_name = hf_to_model(name, n_layer=n_layer)
        if model_name is not None:
            tensors.setdefault(model_name, []).append(name)

    layers = {}
    for name in sorted(available):
        match = _EXPERT_RE.match(name.removeprefix('model.'))
        if match is None:
            continue
        if scale_name(name) not in available or shape_name(name) not in available:
            continue
        layers.setdefault(match['prefix'], {}).setdefault(int(match['expert']), {})[match['which']] = name

    expert_tensors = {}
    for prefix, experts in layers.items():
        expert_ids = sorted(experts)
        if expert_ids != list(range(len(expert_ids))):
            continue
        if any(set(per) != {'w1', 'w2', 'w3'} for per in experts.values()):
            continue
        expected = gpt_cfg.moe.n_routed_experts
        if prefix.startswith('mtp.'):
            override = (gpt_cfg.get('dflash_cfg') or {}).get('moe') or {}
            expected = override.get('n_routed_experts', expected)
        if len(experts) != expected:
            continue
        module_prefix = hf_layer_module_prefix(prefix, n_layer=n_layer)
        expert_tensors[f'{module_prefix}experts.linear1.weight'] = tuple(
            (experts[e]['w1'], experts[e]['w3']) for e in expert_ids
        )
        expert_tensors[f'{module_prefix}experts.linear2.weight'] = tuple((experts[e]['w2'],) for e in expert_ids)

    tables = {}
    for name in sorted(available):
        if not _is_engram_table(name):
            continue
        scale = name.removesuffix('.weight') + '.scale'
        if scale not in available:
            continue
        model_name = hf_to_model(name, n_layer=n_layer)
        if model_name is not None:
            tables[model_name] = name

    return HFCoverage(
        weight_map=weight_map,
        tensors={
            name: tuple(items)
            for name, items in tensors.items()
            if not name.endswith('experts.shared_experts.0.linear1.weight') or len(items) == 2
        },
        expert_tensors=expert_tensors,
        engram_tables=tables,
    )


def coverage_report(path, gpt_cfg):
    info = inspect_checkpoint(path)
    coverage = build_coverage(info['index'], gpt_cfg=gpt_cfg)
    headers = info['headers']
    packed = sum(1 for name in info['index'] if name.endswith('.weight_packed'))
    int8 = [
        name
        for name, entry in headers.items()
        if entry.get('dtype') == 'I8' and name.endswith('.weight')
    ]
    return {
        'checkpoint': str(Path(path).resolve()),
        'tensors': len(info['index']),
        'ordinary_groups': len(coverage.tensors),
        'expert_groups': len(coverage.expert_tensors),
        'expert_layers': len(coverage.expert_tensors) // 2,
        'engram_tables': len(coverage.engram_tables),
        'packed_experts': packed,
        'int8_linears': len(int8),
        'sample_int8': int8[:8],
        'sample_expert': next(iter(coverage.expert_tensors), None),
    }
