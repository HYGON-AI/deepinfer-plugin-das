# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Build the pinned SGLang HIP kernels without importing its serving framework."""
import fcntl
import functools
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess

import torch
from .tensor_contract import version


def _sanitize_display_text(text):
    text = text.replace('-D__HIP_PLATFORM_AMD__=1', '-D__HIP_PLATFORM_HCU__=1')
    text = text.replace('-lamdhip64', '-lhcuhip64')
    text = re.sub(r'amd', lambda m: 'HCU' if m.group(0).isupper() else 'hcu', text, flags=re.IGNORECASE)
    return re.sub(r'xgmi', lambda m: 'HSL' if m.group(0).isupper() else 'hsl', text, flags=re.IGNORECASE)


def _decode_output(data):
    if not data:
        return ''
    return data.decode('utf-8', errors='replace') if isinstance(data, bytes) else data


@functools.lru_cache(maxsize=1)
def prepare():
    from tvm_ffi import load_module
    from tvm_ffi.libinfo import find_dlpack_include_path, find_include_path, find_libtvm_ffi

    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError('Prepare native SGLang kernels before Graph capture')
    arch = torch.cuda.get_device_properties(torch.cuda.current_device()).gcnArchName
    if not arch.startswith('gfx938'):
        raise ValueError('This native kernel build is pinned to gfx938')
    root = Path(__file__).with_name('sglang_native_src')
    sources = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
               for p in sorted(root.rglob('*')) if p.is_file() and p.name != 'source-manifest.json'}
    compiler = shutil.which('hipcc') or '/opt/rocm/bin/hipcc'
    toolkit = Path(compiler).resolve().parent.parent
    library = Path(find_libtvm_ffi())
    includes = [str(root / 'include'), find_include_path(), find_dlpack_include_path(),
                str(toolkit / 'include')]
    source = '\n'.join([
        '#include <tvm/ffi/function.h>',
        '#include <tvm/ffi/extra/c_env_api.h>',
        f'#include "{root / "main_norm_rope.cuh"}"',
        f'#include "{root / "silu_and_mul_masked_post_quant.cuh"}"',
        f'#include "{root / "rope_fp4.cuh"}"',
        f'#include "{root / "c2_owned.cuh"}"',
        'using namespace sglang;',
        'TVM_FFI_DLL_EXPORT_TYPED_FUNC(c2_prefill, (owned_c2_prefill));',
        'TVM_FFI_DLL_EXPORT_TYPED_FUNC(c2_decode, (owned_c2_decode));',
        'TVM_FFI_DLL_EXPORT_TYPED_FUNC(compressed_rope, (compressed_rope_fp4));',

        'TVM_FFI_DLL_EXPORT_TYPED_FUNC(swa, (FusedKNormRopeFlashMLAKernel<bf16_t, 512, 64, 1, deepseek_v4::KVLayout::V4, false>::forward));',
        'TVM_FFI_DLL_EXPORT_TYPED_FUNC(silu, (SiluAndMulClampKernel<bf16_t, false>::run));',
    ])
    flags = ['-std=c++20', '-O3', '-fPIC', '-D__HIP_PLATFORM_AMD__=1',
             '-fno-gpu-rdc', '-DUSE_ROCM', '-DHIP_FP8_TYPE_FNUZ=1', f'--offload-arch={arch}']
    identity = {'sources': sources, 'wrapper': source, 'flags': flags,
                'compiler': subprocess.check_output([compiler, '--version'], text=True),
                'tvm': hashlib.sha256(library.read_bytes()).hexdigest(), 'includes': includes}
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    build = Path.home() / '.cache/hcu_quant_plugin/native' / key
    build.mkdir(parents=True, exist_ok=True)
    output = build / 'native.so'
    with (build / 'build.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not output.exists():
            unit = build / 'native.cu'
            unit.write_text(source)
            partial = build / 'native.partial.so'
            command = [compiler, *flags, *[f'-I{x}' for x in includes], str(unit),
                       '-shared', f'-L{library.parent}', f'-l{library.stem.removeprefix("lib")}',
                       f'-Wl,-rpath,{library.parent}', '-lamdhip64', '-o', str(partial)]
            display_meta = {
                **identity,
                'flags': [_sanitize_display_text(flag) for flag in flags],
                'compiler': _sanitize_display_text(identity['compiler']),
                'command': [_sanitize_display_text(arg) for arg in command],
            }
            (build / 'build.json').write_text(json.dumps(display_meta, indent=2))
            timeout = 300
            try:
                result = subprocess.run(command, text=True, capture_output=True, timeout=timeout)
            except subprocess.TimeoutExpired as error:
                (build / 'build.log').write_text(_decode_output(error.stdout) + _decode_output(error.stderr))
                raise RuntimeError(
                    f'SGLang native kernel build timed out after {timeout}s during compile: {build / "build.log"}'
                ) from None
            (build / 'build.log').write_text(result.stdout + result.stderr)
            if result.returncode:
                raise RuntimeError(f'SGLang native kernel build failed: {build / "build.log"}')
            load_module(str(partial))
            partial.replace(output)
    return load_module(str(output))


def swa_pack(x, weight, eps, cache, positions):
    from .sglang_attention import _ROPE

    if (x.dtype != torch.bfloat16 or x.ndim != 2 or x.shape[1] != 512
            or weight.dtype != torch.bfloat16 or weight.shape != (512,)
            or positions.shape != (x.shape[0],)):
        raise ValueError('SWA native writer requires BF16 [T,512], BF16 weight and positions[T]')
    entry = _ROPE.get((cache.device, cache.data_ptr()))
    if entry is None or entry[1] != version(cache):
        raise RuntimeError('Prepare the rotary table before native SWA writes')
    # Native V4 page_size=1 has 584 useful bytes padded to 1152 bytes. This
    # temporary retains the original writer math; storage glue copies bytes.
    packed = torch.empty((x.shape[0], 1152), dtype=torch.uint8, device=x.device)
    locations = torch.arange(x.shape[0], dtype=torch.int32, device=x.device)
    if x.shape[0]:
        prepare().swa(x, weight, entry[2], positions, locations, packed, eps)
    return packed
