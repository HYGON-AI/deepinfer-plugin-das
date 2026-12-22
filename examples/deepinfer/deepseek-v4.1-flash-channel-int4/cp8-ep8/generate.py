# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Generate a text completion with DeepSeek-V4.1-Flash Channel-INT4-w4a8 on CP8/EP8."""

import argparse
import os
from pathlib import Path

from hcu_quant_plugin import register


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-path', required=True)
    parser.add_argument('--prompt', action='append')
    parser.add_argument('--max-new-tokens', type=int, default=16)
    parser.add_argument('--max-model-len', type=int, default=32768)
    parser.add_argument('--load-only', action='store_true')
    args = parser.parse_args()

    import yaml

    with Path(os.environ['HCU_CONFIG']).open(encoding='utf-8') as handle:
        config = yaml.safe_load(handle)
    os.environ.update(config.get('x-launch-env') or {})
    os.environ['HCU_INT4_CONTEXT'] = '1'
    os.environ['DEEPINFER_ENGRAM_FORCE_GPU_STORAGE'] = '0'
    register()
    from hcu_adapter.bridges.deepinfer import install_runtime

    install_runtime()
    from deepinfer.entrypoints.llm import LLM
    from deepinfer.sampling_params import SamplingParams

    llm = LLM(
        model=args.model_path,
        context_parallel_size=8,
        expert_parallel_size=8,
        engram_parallel_size=8,
        data_parallel_size=1,
        engine_rank=0,
        max_num_batched_tokens=8192,
        max_model_len=args.max_model_len,
        max_num_seqs=8,
        gpu_memory_utilization=0.95,
        chunked_prefill=True,
        trust_remote_code=True,
        seed=0,
    )
    try:
        if args.load_only:
            print('HCU_INT4_LOAD_OK', flush=True)
            return
        sampling = SamplingParams(temperature=0, max_tokens=args.max_new_tokens, seq_seed=0)
        prompts = args.prompt or ['1+1=']
        for prompt in prompts:
            outputs = llm.generate(prompts=[prompt], sampling_params=sampling, use_tqdm=False)
            print(outputs[0], flush=True)
    finally:
        llm.close()


if __name__ == '__mp_main__':
    register()
elif __name__ == '__main__':
    main()
