# 运行时架构与模块职责

本文解释当前 channel-FP8 插件如何装配到固定 DeepInfer/HCU adapter 上。文件放置和后续分层见[目录规范](directories.md)，接入步骤见[开发指南](plugins.md)。

## 当前目录

| 路径 | 职责 |
|---|---|
| `hcu_quant_plugin/bootstrap.py` | 读取 worker context，在 engine 导入链中延迟安装 |
| `config.py` | 不可变 `ChannelFP8Config`、合法组合与模型策略工厂 |
| `integration.py` | 安装与模型加载后准备、模块换绑、通信资源清理、报告 |
| `channel_config.py`、`direct_checkpoint.py` | channel-FP8 HF 配置与直接权重加载 |
| `attention.py`、`kv_cache.py`、`native_cache.py` | 模型边界、KV 布局与容量接线 |
| `bounded_replay.py` | 最后 KV 来源层后的 query 截断、CP 分布接线 |
| `mhc.py`、`shared_experts.py`、`normal_prefill.py` | 模型层策略与 vendor 接口装配 |
| `greedy_sampling.py`、`lm_head.py`、`q_lora_norm.py` | 已限定的采样与 dtype 边界 |
| `kernels/` | Triton/torch/vendor 张量实现与布局封装 |
| `kernels/sglang_native_src/` | 固定来源 JIT 代码及文件指纹 |
| `probe_channel_runtime.py` | 手动有限算子/Graph 探针；不等于整模型验证 |

## 装配过程

```mermaid
flowchart TD
    A[启动器设置设备范围与固定依赖] --> B[注册 plugin worker import hook]
    B --> C[adapter bootstrap 安装平台与 vendor 基线]
    C --> D[导入 DeepInfer engine]
    D --> E[plugin install 接入配置与直接加载]
    E --> F[权重直接加载与模型级 prepare]
    F --> G[建立通信资源及 JIT 预热]
    G --> H[Graph capture 与推理]
```

启动器负责在每个 worker 导入重依赖前设置设备可见性。plugin hook 保留 adapter 的 loader 链，先让 engine 原 loader 执行，再安装 plugin；不能随意交换顺序。CP 子进程依赖入口的顶层 hook 注册和继承的 adapter worker context。

加载时只进行 checkpoint 字节复制、EP 切片、投影拼接、布局置换与 vendor 打包，不对模型权重反量化后再量化。推理期激活量化、Indexer FP4 缓存是不同契约。

当前 native cache 使用逻辑 block256、SWA/C1 页256、C2 页128、Indexer 页64。V4.1 的最后 KV 来源层之后保留128 query tail；已验收配置启用 compact 与 round-robin CP。这些属于模型执行策略，不作为所有模型的通用默认。

## 共用 adapter 的接入边界

框架入口、metadata 与类识别留在 DeepInfer bridge 或模型集成层；可复用的张量算子由共用 adapter 的路由提供。模型独有布局、直接加载和 replay 策略可继续由插件组合。

当前仍有 `kernels/native_indexer.py`、`kernels/router_bridge.py` 等混合框架识别/绑定逻辑，尚未完成分离。plugin 的替换也尚未全部进入 adapter 的统一 registry。具体分层目标见[目录规范](directories.md)。
