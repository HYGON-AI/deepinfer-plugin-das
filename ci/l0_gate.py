# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import ast
import hashlib
import json
from pathlib import Path
import re
import sys
from urllib.parse import unquote, urlsplit


ROOT = Path(__file__).resolve().parents[1]
SKIP = {'.git', '__pycache__', '.venv', 'venv', 'artifacts', 'outputs', 'build', 'dist'}


KERNEL_TIERS = {'emu', 'triton', 'cpp', 'fork', 'ref', 'aiter', 'lightop', 'dtk', 'rccl'}
# Each bare module has state, validation or multi-provider orchestration responsibilities.
KERNEL_FACADES = {
    'decode_movement', 'dspark_greedy', 'engram_fetch', 'indexer_logits',
    'indexer_pages', 'masked_decode', 'native_channel_fp8', 'native_grouped_fp8',
    'native_indexer', 'native_mhc', 'normal_prefill', 'router_bridge',
    'sglang_attention', 'sglang_kv_cache', 'sglang_kv_transform',
    'sglang_mhc_boundary', 'sglang_paged_cache', 'topk_bridge',
}
KERNEL_MECHANISMS = {'packed_upload', 'tensor_contract'}
NUMERICAL_CALLS = {'mm', 'matmul', 'einsum', 'cumsum', 'cummax', 'rsqrt',
                   'softmax', 'sigmoid', 'square', 'mean', 'sum'}


def check_layering(tree, rel, failures):
    if rel.parts[0] != 'hcu_quant_plugin':
        return
    in_kernels = rel.parts[:2] == ('hcu_quant_plugin', 'kernels')
    tier = rel.stem.rsplit('_', 1)[-1]
    if in_kernels and rel.stem != '__init__' and tier not in KERNEL_TIERS:
        if rel.stem not in KERNEL_FACADES | KERNEL_MECHANISMS:
            failures.append(f'{rel}: undocumented bare kernel module; declare its role or add a tier')
    if in_kernels and tier in KERNEL_TIERS:
        return
    for node in ast.walk(tree):
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.MatMult):
            failures.append(f'{rel}:{node.lineno}: matrix arithmetic belongs in a tier implementation')
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr in NUMERICAL_CALLS):
            failures.append(f'{rel}:{node.lineno}: {node.func.attr} computation belongs in a tier implementation')


def main():
    failures = []
    counts = {'python': 0, 'json': 0, 'markdown': 0, 'links': 0, 'native_sources': 0}
    files = [p for p in ROOT.rglob('*') if p.is_file() and not SKIP.intersection(p.relative_to(ROOT).parts)]
    for path in files:
        rel = path.relative_to(ROOT)
        if path.suffix not in {'.py', '.json', '.md', '.yml', '.yaml'}:
            continue
        try:
            source = path.read_text(encoding='utf-8')
            if path.suffix == '.py':
                tree = ast.parse(source, filename=str(rel))
                check_layering(tree, rel, failures)
                if rel.parts[:2] == ('hcu_quant_plugin', 'kernels'):
                    for node in ast.walk(tree):
                        modules = ([node.module or ''] if isinstance(node, ast.ImportFrom)
                                   else [alias.name for alias in node.names] if isinstance(node, ast.Import) else [])
                        for module in modules:
                            if module.split('.')[0] in {'deepinfer', 'sglang', 'vllm', 'integrations'} or module.startswith(('hcu_adapter.bridges', 'hcu_quant_plugin.integrations')):
                                failures.append(f'{rel}:{node.lineno}: kernel imports framework glue {module}')
                    for node in tree.body:
                        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            is_triton = any(
                                isinstance(decorator, ast.Attribute)
                                and isinstance(decorator.value, ast.Name)
                                and decorator.value.id == 'triton' and decorator.attr == 'jit'
                                for decorator in node.decorator_list)
                            if is_triton and not path.stem.endswith('_triton'):
                                failures.append(f'{rel}:{node.lineno}: Triton implementation requires _triton module tier')
                        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in {'install', '_install'}:
                            failures.append(f'{rel}:{node.lineno}: kernel installs framework bindings')
                counts['python'] += 1
            elif path.suffix == '.json':
                json.loads(source)
                counts['json'] += 1
            elif path.suffix == '.md':
                counts['markdown'] += 1
                for number, line in enumerate(source.splitlines(), 1):
                    if line != line.rstrip():
                        failures.append(f'{rel}:{number}: trailing whitespace')
                prose = re.sub(r'```.*?```', '', source, flags=re.S)
                for target in re.findall(r'\[[^\]\n]+\]\(([^)\n]+)\)', prose):
                    url = urlsplit(target.strip().strip('<>'))
                    if url.scheme or url.netloc or not url.path:
                        continue
                    destination = (path.parent / unquote(url.path)).resolve()
                    if not destination.is_relative_to(ROOT):
                        failures.append(f'{rel}: nonportable link: {target}')
                    elif not destination.exists():
                        failures.append(f'{rel}: missing link: {target}')
                    counts['links'] += 1
        except (OSError, UnicodeError, SyntaxError, ValueError) as error:
            failures.append(f'{rel}: {error}')
    native = ROOT / 'hcu_quant_plugin/kernels/sglang_native_src'
    try:
        manifest = json.loads((native / 'source-manifest.json').read_text())
        for name, expected in manifest['files'].items():
            path = (native / name).resolve()
            if not path.is_relative_to(native) or not path.is_file():
                failures.append(f'native source missing or outside root: {name}')
            elif hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                failures.append(f'native source manifest mismatch: {name}')
            counts['native_sources'] += 1
    except (OSError, ValueError, KeyError, TypeError) as error:
        failures.append(f'native manifest: {error}')
    for failure in failures:
        print('FAIL', failure)
    print(json.dumps({'checks': counts, 'failures': len(failures)}, sort_keys=True))
    return bool(failures)


if __name__ == '__main__':
    sys.exit(main())
