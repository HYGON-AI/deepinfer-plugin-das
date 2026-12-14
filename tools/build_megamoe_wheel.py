# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Build the pinned upstream HIP wheel in a fresh directory without using GPUs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--source-manifest', type=Path, required=True)
    parser.add_argument('--reference-api', type=Path, required=True)
    args = parser.parse_args()
    source, work = args.source.resolve(), args.work.resolve()
    manifest_path = args.source_manifest.resolve()
    manifest = json.loads(manifest_path.read_text())
    reference_api = json.loads(args.reference_api.read_text())
    if manifest['commit'] != '2dee1d7fe1a7606c6bc348dbcd91c5018a8ea8e6':
        raise RuntimeError('Expected the reference MegaMoE source revision')
    if sys.version_info[:2] != (3, 12):
        raise RuntimeError('This rebuild targets Python 3.12')
    if work.exists():
        raise FileExistsError('Use a fresh build directory: ' + str(work))
    for name, expected in manifest['files'].items():
        path = (source / name).resolve()
        if not path.is_relative_to(source) or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise RuntimeError('Upstream source mismatch: ' + name)
    os.environ.update(CUDA_VISIBLE_DEVICES='', HIP_VISIBLE_DEVICES='', ROCR_VISIBLE_DEVICES='',
                      PYTORCH_ROCM_ARCH='gfx938', MEGAMOE_DCU_ARCH='gfx938', MAX_JOBS='2',
                      DG_FORCE_BUILD='1', DG_SKIP_CUDA_BUILD='0', DG_USE_LOCAL_VERSION='0',
                      DG_HIP_PACKAGE_NAME='megamoe',
                      DG_HIP_USE_HSA_FABRIC='1' if reference_api['hsa_fabric_symbols'] else '0')
    import torch
    from torch.utils.cpp_extension import IS_HIP_EXTENSION

    if not IS_HIP_EXTENSION or not torch.__version__.startswith('2.11.'):
        raise RuntimeError('Expected the qualified HIP Torch 2.11 environment')
    work.mkdir(parents=True)
    for name in manifest['files']:
        target = work / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source / name, target)
    command = [sys.executable, 'setup.py', 'egg_info', '--egg-base', 'build',
               'build', '--build-base', 'build', '--build-lib', 'build/lib',
               'bdist_wheel', '--skip-build', '--bdist-dir', 'build/bdist',
               '--dist-dir', 'build/whl']
    (work / 'build/whl').mkdir(parents=True)
    record = {'python': sys.version, 'torch': torch.__version__, 'hip': torch.version.hip,
              'repository': manifest['repository'], 'commit': manifest['commit'],
              'source_patches': manifest.get('patches', []),
              'source_manifest_sha256': hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
              'builder_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'architecture': 'gfx938', 'max_jobs': 2, 'pid': os.getpid(), 'command': command,
              'compiler_flags': 'unmodified upstream setup.py; per-extension flags retained',
              'hsa_fabric': bool(reference_api['hsa_fabric_symbols']),
              'gpu_initialized_before_build': torch.cuda.is_initialized(), 'complete': False}
    report = work / 'build-record.json'
    report.write_text(json.dumps(record, indent=2) + '\n')
    if record['gpu_initialized_before_build']:
        raise RuntimeError('Build preparation unexpectedly initialized a GPU')
    result = subprocess.run(command, cwd=work)
    record.update(returncode=result.returncode,
                  gpu_initialized_after_build=torch.cuda.is_initialized(),
                  wheels={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in (work / 'build/whl').glob('*.whl')})
    record['complete'] = result.returncode == 0 and bool(record['wheels'])
    report.write_text(json.dumps(record, indent=2) + '\n')
    result.check_returncode()
    if not record['complete']:
        raise RuntimeError('Upstream build did not produce a wheel')


if __name__ == '__main__':
    main()
