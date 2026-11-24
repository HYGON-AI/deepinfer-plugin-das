# 源码接入与启动顺序

本文用于在已有合格 HCU 环境中接入本插件。支持 `pip install -e . --no-deps` 或构建 wheel 安装插件本身；固定运行时依赖仍由部署环境提供，不自动从 PyPI 安装 DeepInfer/Torch/vendor。也可继续使用源码路径。DeepInfer 没有本插件所需的 SGLang entry point，设置 `SGLANG_PLUGINS` 不会启用本插件。

## 依赖与验证状态

| 项目 | 配套版本 / 状态 |
|---|---|
| DeepInfer | 774ce244b87cc0eb8d4b94ab9f5de2ab22049f01 |
| adapter | 单机沿用共享 adapter 接口。双机需包含 `install_distributed_workers()` 的 0.5.22 release adapter |
| Python / Torch | Python3.12、DTK HIP Torch2.11 环境 |
| DeepGEMM / LightOp / FlashMLA | c9ec7b8 / b2f8c9d / 1287a01 配套构建 |
| AITER mHC | 已验证 code-object-v5 构建 |
| 硬件 | 8卡 gfx938；native JIT 当前检查 gfx938 |
| 模型 | DeepSeek-V4.1-Flash-Channel-FP8 序列化 channel-FP8 |

版本号不代替模块路径和真实符号检查。仓库不包含 adapter、模型、Torch 或 vendor 二进制。外部源码、wheel 与缓存可放任意合法目录，不要求同级。

## 选择配套 adapter

当前接口基线为 [adapter-das-fork 的 23d18bb](https://github.com/maxiaobetter/adapter-das-fork/tree/23d18bb854d6a1c9f141a495ddfd935fb6650998)。插件通过 `hcu_adapter.bridges.deepinfer.install_runtime` 装配平台，通过 `hcu_adapter.infra.registry` 登记模型绑定。历史 adapter-v85 使用旧模块 `hcu_adapter.registry`，插件在旧布局上使用同一组 replace/overrides 接口。自有启动器里若也导入了旧 registry，切换到当前 adapter 时须同步更新。

11 月 2 日的 MegaMoE CP 验证使用 adapter-v85 和基于 `44c3dd2` 的 plugin 工作树。复现实验需要当时的文件快照和修复过 Graph 参数更新的 CP312 MegaMoE 库。版本边界见[变更记录](history/2026-11-23-shared-adapter.md)。

## 运行环境准备

在实际执行模型的 shell 设置 `PLUGIN`、`ADAPTER`、`OFFICIAL`、`ARTIFACTS` 为真实绝对路径；vendor 路径按冻结部署准备，优先级须避免镜像同名包混入。

```bash
: "${PLUGIN:?设置插件源码根目录}"
: "${ADAPTER:?设置配套 adapter 根目录}"
: "${OFFICIAL:?设置固定 DeepInfer 根目录}"
: "${ARTIFACTS:?设置可写报告目录}"
# HCU_CONFIG 中 hosts.deepinfer.artifacts 指向与当前 Python/HIP ABI 配套的 DeepInfer 扩展目录。
: "${HCU_CONFIG:?设置 adapter 配置文件的绝对路径}"
export HCU_CONFIG
export HCU_ADAPTER_HOST=deepinfer
export PYTHONPATH="$PLUGIN:$ADAPTER:$OFFICIAL${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$ARTIFACTS"
export HCU_QUANT_REPORT="$ARTIFACTS/quant-{pid}.json"
export HCU_ADAPTER_DUMP="$ARTIFACTS/providers-{pid}.json"
export HCU_QUANT_CONTEXT="$(python3 -c 'import json; from hcu_quant_plugin.config import ChannelFP8Config; print(json.dumps(ChannelFP8Config.sglang_aligned().to_dict()))')"
```

另外按 [配置说明](configuration.md) 设置已核验 loader 的 `HCU_QUANT_LOADER_SHA256`、adapter 原生路径开关、NEXTN0或DSpark NEXTN5、bounded replay 与 AITER 参数。合格 AITER 构建的目录不能用空的新缓存目录代替。不要重新安装共享依赖来掩盖源码/模块来源冲突。

## 双机 CP8/EP8

两台节点各暴露四张 gfx938 DCU。双机入口要求固定 DeepInfer 版本和 DTK2610 / CPython 3.12 的 DeepEP `g0aee8c` MNVL 构建。两台节点使用相同的模式、checkpoint、生成参数和适配库。

复制示例 YAML，将 `hosts.deepinfer.physical_device_count` 设为 `4`。按需在 `x-node-env` 的 `0`、`1` 项填入各节点的 `NCCL_SOCKET_IFNAME`、`GLOO_SOCKET_IFNAME` 和 `NCCL_IB_HCA`。这些环境变量也可由镜像配置。将 `HCU_CONFIG` 指向部署 YAML。为两个节点指定相同的 `--dist-init-addr`，两端使用不同的 `--node-rank`。主节点须同时开放会合端口和该端口减 50。只有主节点打印模型输出。

三个脚本接受可重复的 `--prompt`。要观察 EPLB 实际重排，可添加 `--max-new-tokens 400 --ignore-eos`，并检查主节点日志中的 `[EPLB] rearranged:`。

## 启动器装配片段

以下只是接入顺序，需并入配套 DeepInfer 离线多进程启动器，不是完整多卡启动程序：

```python
from hcu_quant_plugin import register
register()

# 每个 worker 设置好 CUDA/HIP 可见性后，在导入 engine 之前执行。
from hcu_adapter.bridges.deepinfer import install_runtime
install_runtime(physical_device_count=8, allow_cuda_graph=True,
                  tilelang_backend='triton', grouped_gemm_backend='triton')
from deepinfer.entrypoints.llm import LLM
```

CP spawn 子进程需要在入口顶层重新注册 plugin hook；adapter 的继承上下文应由既有安装链传递。实际 `LLM` 构造参数、CP/DP/EP、Graph batch、输入输出、模型目录以完整运行配方为准。包可 import 不代表模型已安装；权重读取后才完成 model prepare。

## 检查接入是否生效

核对同一进程的 interpreter、`deepinfer.__file__`、`hcu_quant_plugin.__file__`、adapter/vendor 路径。加载日志应有 `HCU_QUANT_INSTALLED`，报告应记录完成的 checkpoint_loading、实际 bound 模块及 backend。仅有环境变量或安装日志不足以说明 Graph replay 和精度通过。

报告所在目录须可写。adapter 启动快照早于 plugin 安装；plugin 报告的 `adapter_overrides` 记录报告生成时的覆盖，或在安装后读取 `hcu_adapter.infra.registry.dump()`。模型实例内状态仍以 plugin 报告为准。源码 pin 不匹配时先定位版本差异。停用与回退见 [排障](troubleshooting.md)。

`register()` 是轻量入口，读取并验证 `HCU_QUANT_CONTEXT` 后安装 worker import hook；原 `bootstrap.register_worker_hook()` 和 `integration.install()` 入口继续可用。新布局的 GPU 数值/Graph 验收尚未执行，不能继承旧路径成绩作为本次重构通过证明。

## 内部模型模块迁移

Attention/KV/DSpark/Engram 等执行策略现在位于 `hcu_quant_plugin.models.deepseek_v41.methods`。启动器继续使用上面的公开入口；自定义诊断若直接导入旧内部模块，需要按[迁移记录](history/2026-11-02-model-methods-layout.md)更新导入。直接 checkpoint 加载和格式解析入口保留原路径。
