# 源码接入与启动顺序

本文用于在已有合格 HCU 环境中接入本插件。当前没有 pyproject/wheel 或 SGLang 风格 entry point，使用源码路径和显式启动器；不要直接执行 `pip install -e .` 或设置 `SGLANG_PLUGINS` 期待生效。

## 依赖与历史基线

| 项目 | v47 已记录基线 |
|---|---|
| DeepInfer | 774ce244b87cc0eb8d4b94ab9f5de2ab22049f01 |
| adapter | native-extended-v15 冻结快照；不是任意最新 HEAD |
| Python / Torch | Python3.12、DTK HIP Torch2.11 环境 |
| DeepGEMM / LightOp / FlashMLA | c9ec7b8 / b2f8c9d / 1287a01 配套构建 |
| AITER mHC | 已验证 code-object-v5 构建 |
| 硬件 | 8卡 gfx938；native JIT 当前检查 gfx938 |
| 模型 | DeepSeek-V4.1-Flash-Channel-FP8 序列化 channel-FP8 |

版本号不代替模块路径和真实符号检查。仓库不包含 adapter、模型、Torch 或 vendor 二进制。外部源码、wheel 与缓存可放任意合法目录，不要求同级。

## 当前共用 adapter 依赖

当前分支需要包含 DeepInfer bridge、`hcu_adapter.kernels` 与 `hcu_adapter.ops.registry.replace` 的 adapter-das 配套版本。上表是历史实验基线；新目录组合尚待节点回归。旧独立 adapter 的顶层 `kernels`/`_adapters` 导入不再支持，不可混搭。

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

另外按 [配置说明](configuration.md) 设置已核验 loader 的 `HCU_QUANT_LOADER_SHA256`、adapter 原生路径开关、NEXTN0、bounded replay 与 AITER 参数。合格 AITER 构建的目录不能用空的新缓存目录代替。不要重新安装共享依赖来掩盖源码/模块来源冲突。

## 启动器装配片段

以下只是接入顺序，需并入配套 DeepInfer 离线多进程启动器，不是完整多卡启动程序：

```python
from hcu_quant_plugin.bootstrap import register_worker_hook
register_worker_hook()

# 每个 worker 设置好 CUDA/HIP 可见性后，在导入 engine 之前执行。
from hcu_adapter.bridges.deepinfer import install_runtime
install_runtime(physical_device_count=8, allow_cuda_graph=True,
                  tilelang_backend='triton', grouped_gemm_backend='triton')
from deepinfer.entrypoints.llm import LLM
```

CP spawn 子进程需要在入口顶层重新注册 plugin hook；adapter 的继承上下文应由既有安装链传递。实际 `LLM` 构造参数、CP/DP/EP、Graph batch、输入输出、模型目录以完整运行配方为准。包可 import 不代表模型已安装；权重读取后才完成 model prepare。

## 检查接入是否生效

核对同一进程的 interpreter、`deepinfer.__file__`、`hcu_quant_plugin.__file__`、adapter/vendor 路径。加载日志应有 `HCU_QUANT_INSTALLED`，报告应记录完成的 checkpoint_loading、实际 bound 模块及 backend。仅有环境变量或安装日志不足以说明 Graph replay 和精度通过。

报告所在目录须可写。adapter 启动快照早于 plugin 安装；plugin 报告的 `adapter_overrides` 记录报告生成时的覆盖，或在安装后读取 `hcu_adapter.ops.registry.dump()`。模型实例内状态仍以 plugin 报告为准。源码 pin 不匹配时先定位版本差异。停用与回退见 [排障](troubleshooting.md)。
