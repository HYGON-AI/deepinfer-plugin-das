# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""CPU-only dependency check; never allocate a GPU tensor or start a model."""
import argparse
import json
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    os.environ.update(CUDA_VISIBLE_DEVICES='', HIP_VISIBLE_DEVICES='', ROCR_VISIBLE_DEVICES='')
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    result = {'ready': False, 'python': sys.version, 'gpu_model_started': False}
    try:
        import torch
        from hcu_quant_plugin.kernels.megamoe_dtk import preflight

        result['provider'] = preflight(check_quantization=False)
        result['scope'] = 'Native dependencies and source pins; GPU-dependent quantization wrapper pending'
        result['cuda_initialized'] = torch.cuda.is_initialized()
        if result['cuda_initialized']:
            raise RuntimeError('Dependency imports unexpectedly initialized the GPU')
        result['ready'] = True
    except (ImportError, OSError, RuntimeError) as error:
        result['error'] = repr(error)
    payload = json.dumps(result, indent=2) + '\n'
    if args.output:
        args.output.write_text(payload)
    print(payload, end='')
    return 0 if result['ready'] else 1


if __name__ == '__main__':
    sys.exit(main())
