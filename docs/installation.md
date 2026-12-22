# 源码接入与启动顺序

本文用于在已有合格 HCU 环境中接入本插件。支持 `pip install -e . --no-deps` 或构建 wheel 安装插件本身；固定运行时依赖仍由部署环境提供，不自动从 PyPI 安装 DeepInfer/Torch/vendor。也可继续使用源码路径。DeepInfer 没有本插件所需的 SGLang entry point，设置 `SGLANG_PLUGINS` 不会启用本插件。

## 运行环境

使用配套的 DeepInfer 运行镜像。Channel-FP8 使用 DeepSeek-V4.1-Flash-Channel-FP8 checkpoint；Channel-INT4 使用 DeepSeek-V4.1-Flash-1214-Channel-INT4-w4a8。镜像提供 adapter 和运行时依赖。双机部署需安装支持 DeepInfer 外部 worker 的 adapter。上游源码基线见[来源与许可](sources.md)。

当前功能实测使用 DeepInfer `a679bb8` 和 adapter `c12108f`，沿用配套的 HCU DeepEP 与为 `774ce244` 构建的原生扩展。`release/sglang_v0.5.22` 的合入提交 `c172805` 与实测 adapter 的源码一致。[DeepInfer 框架仓](https://github.com/HYGON-AI/deepinfer-das) · [adapter 适配](https://github.com/HYGON-AI/adapter-das/pull/171)

## 选择配套 adapter

插件通过 `hcu_adapter.bridges.deepinfer.install_runtime` 接入平台，通过 adapter 的 registry 登记模型绑定。旧版和当前接口的版本边界见[变更记录](history/2026-11-23-shared-adapter.md)。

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

另外按 [配置说明](configuration.md) 设置 adapter 原生路径开关、NEXTN0或DSpark NEXTN5、bounded replay 与 AITER 参数。合格 AITER 构建的目录不能用空的新缓存目录代替。不要重新安装共享依赖来掩盖源码/模块来源冲突。

## 双机启动

两端使用相同的模式、checkpoint 和生成参数。双机入口的运行时兼容要求见 [adapter 说明](https://github.com/HYGON-AI/adapter-das/blob/c17280552d8b096b73fcbfa5093e7e08adc18808/docs/frameworks/deepinfer.md#双机-cp8ep8engram8)。

复制示例 YAML，将 `hosts.deepinfer.physical_device_count` 设为 `4`。按需在 `x-node-env` 的 `0`、`1` 项填入各节点的 `NCCL_SOCKET_IFNAME`、`GLOO_SOCKET_IFNAME` 和 `NCCL_IB_HCA`。这些环境变量也可由镜像配置。将 `HCU_CONFIG` 指向部署 YAML。为两个节点指定相同的 `--dist-init-addr`，两端使用不同的 `--node-rank`。主节点须同时开放会合端口和该端口减 50。只有主节点打印模型输出。

```bash
HCU_CONFIG=/path/to/two-node.yaml ./deepinfer-deepseek-v4.1-flash-channel-fp8-cp8-ep8-base.sh \
  --model-path "$MODEL" --node-rank "$NODE_RANK" --dist-init-addr "$DIST_INIT_ADDR"
```

DSpark 和 EPLB 脚本接受相同的双机参数。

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

三个脚本都可以通过多个 `--prompt` 顺序处理请求。要观察 EPLB 专家重排，可添加 `--max-new-tokens 400 --ignore-eos`，并在主节点日志中查找 `[EPLB] rearranged:`。

报告所在目录须可写。adapter 启动快照早于 plugin 安装；plugin 报告的 `adapter_overrides` 记录报告生成时的覆盖，或在安装后读取 `hcu_adapter.infra.registry.dump()`。模型实例内状态仍以 plugin 报告为准。停用与回退见 [排障](troubleshooting.md)。

`register()` 是轻量入口，读取并验证 `HCU_QUANT_CONTEXT` 后安装 worker import hook；原 `bootstrap.register_worker_hook()` 和 `integration.install()` 入口继续可用。新布局的 GPU 数值/Graph 验收尚未执行，不能继承旧路径成绩作为本次重构通过证明。

## 内部模型模块迁移

Attention/KV/DSpark/Engram 等执行策略现在位于 `hcu_quant_plugin.models.deepseek_v41.methods`。启动器继续使用上面的公开入口；自定义诊断若直接导入旧内部模块，需要按[迁移记录](history/2026-11-02-model-methods-layout.md)更新导入。直接 checkpoint 加载和格式解析入口保留原路径。
