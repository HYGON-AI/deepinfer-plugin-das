"""Generate a text completion with DeepSeek-V4.1-Flash-Channel-FP8 on CP8/EP8."""

import argparse
import json
import os
from dataclasses import replace
from pathlib import Path

from hcu_quant_plugin import register


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--prompt", default="The capital of France is")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--report-dir", type=Path, default=Path("outputs/deepseek-v41-flash"))
    parser.add_argument("--preset", choices=("target", "dspark", "eplb"), default="target")
    parser.add_argument("--repeat", type=int, default=1, help="Sequential requests on the same engine")
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")

    import yaml
    from hcu_quant_plugin.config import ChannelFP8Config

    with Path(os.environ["HCU_CONFIG"]).open(encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)
    os.environ.update(config["x-launch-env"])
    if args.preset != "target":
        os.environ.update(config["x-presets"][args.preset])
    policy = ChannelFP8Config.sglang_aligned(enable_dspark=os.environ["DEEPINFER_USE_NEXTN_DECODE"] == "5")
    if args.preset == "eplb":
        policy = replace(policy, eplb_stage_maps=True)
    args.report_dir.mkdir(parents=True, exist_ok=True)
    os.environ.update(
        HCU_QUANT_CONTEXT=json.dumps(policy.to_dict()),
        HCU_QUANT_LOADER_SHA256="a79705921224c117255b6472c614fed280122d431a8b3d5cf349604f55009549",
        HCU_QUANT_REPORT=str(args.report_dir.resolve() / "quant-{pid}.json"),
    )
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
        max_model_len=32768,
        max_num_seqs=8,
        gpu_memory_utilization=0.85,
        chunked_prefill=True,
        trust_remote_code=True,
        seed=0,
    )
    try:
        sampling = SamplingParams(temperature=0, max_tokens=args.max_new_tokens, seq_seed=0)
        for _ in range(args.repeat):
            outputs = llm.generate(prompts=[args.prompt], sampling_params=sampling, use_tqdm=False)
            print(outputs[0])
    finally:
        llm.close()


if __name__ == "__mp_main__":
    # Spawned CP workers inherit the policy and install it on engine import.
    register()
elif __name__ == "__main__":
    main()
