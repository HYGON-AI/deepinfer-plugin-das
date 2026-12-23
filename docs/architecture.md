# 运行时架构与模块职责

本文解释当前 channel-FP8 插件如何装配到固定 DeepInfer/HCU adapter 上。文件放置和后续分层见[目录规范](directories.md)，接入步骤见[开发指南](plugins.md)。

## 当前目录

| 路径 | 职责 |
|---|---|
| `hcu_quant_plugin/bootstrap.py` | 读取 worker context，在 engine 导入链中延迟安装 |
| `config.py` | 不可变 `ChannelFP8Config`、合法组合与模型策略工厂 |
| `integration.py` | 公开 install 入口与失败锁存 |
| `models/deepseek_v41/hooks.py` | 模型绑定、安装状态、资源清理接线 |
| `models/deepseek_v41/model.py` | 加载后模型准备、权重策略与报告 |
| `layers/channel_fp8.py` | Linear/MoE/Wv 层的权重与执行方法 |
| `channel_config.py`、`direct_checkpoint.py` | channel-FP8 HF 配置与直接权重加载 |
| `channel_int4_config.py`、`int4_checkpoint.py`、`direct_int4_checkpoint.py` | Channel-INT4 HF 配置、coverage 与直接权重加载 |
| `int4_bootstrap.py`、`integrations/channel_int4.py` | Channel-INT4 worker hook 与安装 |
| `layers/channel_int4.py`、`kernels/channel_int4_emu.py` | INT8 Linear、packed INT4 专家与参考数值实现 |
| `models/deepseek_v41/methods/channel_int4.py` | INT4 注意力、MoE 与主机 Engram 策略 |
| `models/deepseek_v41/methods/attention.py`、`models/deepseek_v41/methods/kv_cache.py`、`models/deepseek_v41/methods/native_cache.py` | 模型边界、KV 布局与容量接线 |
| `models/deepseek_v41/methods/bounded_replay.py` | 最后 KV 来源层后的 query 截断、CP 分布接线 |
| `models/deepseek_v41/methods/mhc.py`、`models/deepseek_v41/methods/shared_experts.py`、`models/deepseek_v41/methods/normal_prefill.py` | 模型层策略与 vendor 接口装配 |
| `models/deepseek_v41/methods/dspark.py`、`integrations/dspark_graph.py` | DSpark原生缓存、Markov边界、greedy/generic draft Graph |
| `models/deepseek_v41/methods/greedy_sampling.py`、`models/deepseek_v41/methods/lm_head.py`、`models/deepseek_v41/methods/q_lora_norm.py` | 已限定的采样与 dtype 边界 |
| `integrations/megamoe.py` | 接入 DeepInfer 的通信分配、EPLB step 与 Graph 捕获，加载后绑定存储 |
| `models/deepseek_v41/methods/megamoe.py` | 从模型取得路由和元数据，执行 routed/shared expert 并合并输出 |
| `kernels/megamoe_dtk.py`、`kernels/megamoe_stats_triton.py` | vendor pack5、对称缓冲区与 FP8 调用，以及设备端路由计数 |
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

当前 native cache 使用逻辑 block256、SWA/C1 页256、C2 页128、Indexer 页64。V4.1 的 compact 模式在最后 KV 来源层之后保留 128 行 query。CP 按[布局压缩比](configuration.md)选择镜像分组或逐 token 轮转。这些属于模型执行策略，不作为所有模型的通用默认。

## 共用 adapter 的接入边界

框架入口、metadata 与类识别留在 DeepInfer bridge 或模型集成层；可复用的张量算子由共用 adapter 的路由提供。模型独有布局、直接加载和 replay 策略可继续由插件组合。

`integrations/native_indexer.py` 负责框架 metadata 转换，张量参数传给 `kernels/native_indexer.py`；路由层的模型识别位于 `integrations/router_bridge.py`。安装期模块/类替换通过 `integrations.bindings.bind` 调用共享 adapter 的 `registry.replace` 登记预期基线、namespace 和覆盖历史。

模型实例的权重、运行时资源与方法绑定继续由 prepare 管理。统一 registry 不代替模型状态报告；此次整理不改变已定义的模型策略，也不证明迁移后数值/性能已通过。迁移记录见 [history](history/2026-10-28-shared-adapter.md)。

DSpark配置使用三层draft、五个proposals、窗口128；bounded replay保留draft特征37/38/39，物理rollback环继续由上游管理。共享adapter迁移与DSpark整套CP/DP精度结果见[DSpark记录](history/2026-10-28-dspark.md)。

包根 `register()` 延迟调用原 worker 注册入口；`integration.install()` 延迟导入模型 hooks。hooks 继续通过共用 adapter registry 绑定；模型 prepare 仍在 checkpoint 完成后、Graph capture 前执行。模型执行策略由 `models/deepseek_v41/methods/` 提供，通用层方法位于 `layers/`，框架接线仍位于 `integrations/`。数值 kernel 及其原生源码路径保持不变。

本次分支同步了主工作区 v83 的 EPLB 映射批量搬运、动态长度特化治理和可选融合视觉 RoPE。它们与目录移动分开提交；原实验范围见[性能记录](history/2026-11-02-cp-vision-performance.md)，新布局的 GPU 回归仍为 pending。
