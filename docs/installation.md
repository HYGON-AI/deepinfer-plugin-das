# 源码接入与启动顺序

本文用于在已有合格 HCU 环境中接入本插件。支持 `pip install -e . --no-deps` 或构建 wheel 安装插件本身；固定运行时依赖仍由部署环境提供，不自动从 PyPI 安装 DeepInfer/Torch/vendor。也可继续使用源码路径。DeepInfer 没有本插件所需的 SGLang entry point，设置 `SGLANG_PLUGINS` 不会启用本插件。

## 依赖与验证状态

| 项目 | 配套版本 / 状态 |
|---|---|
| DeepInfer | 774ce244b87cc0eb8d4b94ab9f5de2ab22049f01 |
| adapter | `d1bbc3cc487fd549de6ae6842b696be45223a847`；当前源码的配套版本，本地 lint 通过，最终组合 GPU 回归待执行 |
| Python / Torch | Python3.12、DTK HIP Torch2.11 环境 |
| DeepGEMM / LightOp / FlashMLA | c9ec7b8 / b2f8c9d / 1287a01 配套构建 |
| AITER mHC | 已验证 code-object-v5 构建 |
| 硬件 | 8卡 gfx938；native JIT 当前检查 gfx938 |
| 模型 | DeepSeek-V4.1-Flash-Channel-FP8 序列化 channel-FP8 |

版本号不代替模块路径和真实符号检查。仓库不包含 adapter、模型、Torch 或 vendor 二进制。外部源码、wheel 与缓存可放任意合法目录，不要求同级。

## 当前共用 adapter 依赖

当前源码使用 adapter `d1bbc3cc487fd549de6ae6842b696be45223a847`，基于上游
`2f4df1a` 加目录规范化。它直接使用公共 registry、`index_ops_emu`、
`mla_attention_dtk` 等模块，不能搭配缺少这些接口的 `d636aab` 或旧 adapter。

冻结 v75 使用 adapter `341c60b` 与整理前的 plugin 快照：CP8EP8、DP8EP8 的普通配置及
变长 DSpark＋EPLB 四组均为 109/112，112 条最终答案与两份 SGLang 参考一致，
20 份实际重排映射与参考一致。接受率专项为 5691/8050（70.6957%），SGLang 为
70.6635%；专项仍有 24/128 条完整 token 序列分叉。v75 最终性能采集未完成。

当前源码又抽取了数值实现、补齐检查和文档，尚未做这次最终组合的 GPU 回归。
上述 v75 结果只属于冻结快照，不能自动晋级当前提交。迁移清单见
[本轮整理记录](history/2026-10-29-component-normalization.md)。

上一套已验收组合为 adapter `b603dbc` 与冻结的 plugin-v73，完成了 CP8EP8、DP8EP8 的112题及16次重复请求回归，覆盖普通配置和变长DSpark/EPLB组合；四组均为109/112，最终答案逐题与SGLang参考一致。重复请求的最终答案一致不代表完整token序列一致，剩余token分叉仍在归因。

同一v73组合已分别采集prefill和decode八卡CPU调用栈prof，并完成关闭变长验证/EPLB时的匹配负载性能对照；该性能结论不外推到开启两项功能的配置或当前整理后的组合。v73保留133个plugin文件、199个adapter文件的冻结快照和运行清单；当前本地源码已发生上述迁移。详细版本、负载、剩余差异及证据见[迁移与功能记录](history/2026-10-28-upstream-features.md)。旧独立adapter的顶层 `kernels`/`_adapters` 导入不再支持，不可混搭。

## 运行环境准备

在实际执行模型的 shell 设置 `PLUGIN`、`ADAPTER`、`OFFICIAL`、`ARTIFACTS` 为真实绝对路径；vendor 路径按冻结部署准备，优先级须避免镜像同名包混入。

```bash
: "${PLUGIN:?设置插件源码根目录}"
: "${ADAPTER:?设置配套 adapter 根目录}"
: "${OFFICIAL:?设置固定 DeepInfer 根目录}"
: "${ARTIFACTS:?设置可写报告目录}"
export HCU_ADAPTER_HOST=deepinfer
export PYTHONPATH="$PLUGIN:$ADAPTER:$OFFICIAL${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$ARTIFACTS"
export HCU_QUANT_REPORT="$ARTIFACTS/quant-{pid}.json"
export HCU_ADAPTER_DUMP="$ARTIFACTS/providers-{pid}.json"
export HCU_QUANT_CONTEXT="$(python3 -c 'import json; from hcu_quant_plugin.config import ChannelFP8Config; print(json.dumps(ChannelFP8Config.sglang_aligned().to_dict()))')"
```

另外按 [配置说明](configuration.md) 设置已核验 loader 的 `HCU_QUANT_LOADER_SHA256`、adapter 原生路径开关、NEXTN0或DSpark NEXTN5、bounded replay 与 AITER 参数。合格 AITER 构建的目录不能用空的新缓存目录代替。不要重新安装共享依赖来掩盖源码/模块来源冲突。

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

报告所在目录须可写。adapter 启动快照早于 plugin 安装；plugin 报告的 `adapter_overrides` 记录报告生成时的覆盖，或在安装后读取 `hcu_adapter.registry.dump()`。模型实例内状态仍以 plugin 报告为准。源码 pin 不匹配时先定位版本差异。停用与回退见 [排障](troubleshooting.md)。

`register()` 是轻量入口，读取并验证 `HCU_QUANT_CONTEXT` 后安装 worker import hook；原 `bootstrap.register_worker_hook()` 和 `integration.install()` 入口继续可用。新布局的 GPU 数值/Graph 验收尚未执行，不能继承旧路径成绩作为本次重构通过证明。

## 内部模型模块迁移

Attention/KV/DSpark/Engram 等执行策略现在位于 `hcu_quant_plugin.models.deepseek_v41.methods`。启动器继续使用上面的公开入口；自定义诊断若直接导入旧内部模块，需要按[迁移记录](history/2026-11-02-model-methods-layout.md)更新导入。直接 checkpoint 加载和格式解析入口保留原路径。

本分支包含 v83 性能候选，历史测量依赖该实验的 adapter/plugin 配套快照；此页旧 adapter 接口基线不代表复现 v83 的完整版本组合。部署新布局前须按性能记录中的运行清单核对配套源码。当前仅完成本地结构与打包检查，未重新执行 GPU 验收。
