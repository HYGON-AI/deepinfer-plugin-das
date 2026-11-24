"""Generate a text completion with DeepSeek-V4.1-Flash-Channel-FP8 on CP8/EP8."""

import argparse
import json
import os
import sys
from dataclasses import replace
from pathlib import Path

from hcu_quant_plugin import register


def launch_workers(parser, args, config):
    address, sep, port = args.dist_init_addr.rpartition(":")
    if not sep or not address or ":" in address or not port.isdecimal() or not 50 < int(port) <= 65535:
        parser.error("--dist-init-addr must be an IPv4 address or hostname followed by a port in [51, 65535]")
    os.environ.update(config["x-two-node-env"])
    os.environ.update(config.get("x-node-env", {}).get(args.node_rank, {}))
    os.execv(sys.executable, [
        sys.executable, "-m", "torch.distributed.run", "--nnodes", "2", "--nproc-per-node", "4",
        "--node-rank", str(args.node_rank), "--master-addr", address, "--master-port", port,
        "--max-restarts", "0", str(Path(__file__).resolve()), "--distributed-worker", *sys.argv[1:],
    ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--prompt", action="append", help="Text prompt; repeat for sequential distinct requests")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--ignore-eos", action="store_true", help="Generate to the token limit")
    parser.add_argument("--report-dir", type=Path, default=Path("outputs/deepseek-v41-flash"))
    parser.add_argument("--preset", choices=("target", "dspark", "eplb"), default="target")
    parser.add_argument("--repeat", type=int, default=1, help="Sequential requests on the same engine")
    parser.add_argument("--node-rank", type=int, choices=(0, 1), help="Enable two-node launch on this node")
    parser.add_argument("--dist-init-addr", help="Rank 0 host and rendezvous port, required with --node-rank")
    parser.add_argument("--distributed-worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    if (args.node_rank is None) != (args.dist_init_addr is None):
        parser.error("--node-rank and --dist-init-addr must be set together")
    if args.distributed_worker and (args.node_rank is None or "RANK" not in os.environ):
        parser.error("Distributed workers must be started by the two-node launcher")

    import yaml

    with Path(os.environ["HCU_CONFIG"]).open(encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)
    if args.node_rank is not None and not args.distributed_worker:
        if "x-two-node-env" not in config:
            parser.error("The deployment YAML must include x-two-node-env for two-node launch")
        if config.get("hosts", {}).get("deepinfer", {}).get("physical_device_count") != 4:
            parser.error("Set hosts.deepinfer.physical_device_count to 4 in the two-node deployment YAML")
        launch_workers(parser, args, config)

    from hcu_quant_plugin.config import ChannelFP8Config

    os.environ.update(config["x-launch-env"])
    if args.preset != "target":
        os.environ.update(config["x-presets"][args.preset])
    policy = ChannelFP8Config.sglang_aligned(enable_dspark=os.environ["DEEPINFER_USE_NEXTN_DECODE"] == "5")
    if args.preset == "eplb":
        policy = replace(policy, eplb_stage_maps=True)
    args.report_dir.mkdir(parents=True, exist_ok=True)
    report_name = f"quant-rank{os.environ['RANK']}-{{pid}}.json" if args.distributed_worker else "quant-{pid}.json"
    os.environ.update(
        HCU_QUANT_CONTEXT=json.dumps(policy.to_dict()),
        HCU_QUANT_LOADER_SHA256="a79705921224c117255b6472c614fed280122d431a8b3d5cf349604f55009549",
        HCU_QUANT_REPORT=str(args.report_dir.resolve() / report_name),
    )
    register()
    from hcu_adapter.bridges.deepinfer import install_runtime

    if args.distributed_worker:
        from hcu_adapter.bridges.deepinfer import install_distributed_workers

        install_runtime(physical_device_count=4)
        install_distributed_workers()
    else:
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
        sampling = SamplingParams(temperature=0, max_tokens=args.max_new_tokens, seq_seed=0,
                                  ignore_eos=args.ignore_eos)
        prompts = args.prompt or ["The capital of France is"]
        for _ in range(args.repeat):
            for prompt in prompts:
                outputs = llm.generate(prompts=[prompt], sampling_params=sampling, use_tqdm=False)
                print(outputs[0], flush=True)
    finally:
        llm.close()


if __name__ == "__mp_main__":
    # Spawned CP workers inherit the policy and install it on engine import.
    register()
elif __name__ == "__main__":
    main()
