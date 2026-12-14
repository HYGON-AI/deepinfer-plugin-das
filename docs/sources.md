# 来源与版本记录

本文记录继承源码、参考方法和许可来源。

| 来源 | 版本 | 使用范围 |
|---|---|---|
| [DeepSeek-AI/DeepInfer](https://github.com/deepseek-ai/DeepInfer/tree/774ce244b87cc0eb8d4b94ab9f5de2ab22049f01) | 774ce244b87cc0eb8d4b94ab9f5de2ab22049f01 | HF 配置解析参考、加载接口和原生扩展构建基线 |
| [DeepSeek-AI/DeepInfer](https://github.com/deepseek-ai/DeepInfer/tree/a679bb86ce36e883a98a97733492b686e5b9a08e) | a679bb86ce36e883a98a97733492b686e5b9a08e | 当前实跑基线，覆盖 Base、DSpark、DSpark + EPLB 和 Vision |
| [HYGON-AI/sglang-das](https://github.com/HYGON-AI/sglang-das/tree/bdb08e8) | bdb08e8 | 原生JIT源码、Indexer量化及模型边界参照 |
| FlashInfer team（经由 `HYGON-AI/sglang-das` 继承） | bdb08e8（Apache-2.0） | `hcu_quant_plugin/kernels/sglang_native_src/include/sgl_kernel/speculative/sampling.cuh` 原样继承头文件 |
| [Sherlolo/hcu-sglang-plugin](https://github.com/Sherlolo/hcu-sglang-plugin/tree/7b1a7f5da393befe2d98718f4f57539a63e1a08f) | 7b1a7f5da393befe2d98718f4f57539a63e1a08f | 文档组织、职责/组合/配置/交付方法参考；文档按DeepInfer重写 |
| 配套 HCU DeepInfer adapter | v47 使用 native-extended-v15，MegaMoE CP 使用 adapter-v85；当前共享接口版本见[运行记录](history/2026-11-23-shared-adapter.md) | 平台与 vendor 基线 |

`kernels/sglang_native_src/source-manifest.json` 对34个继承文件逐项登记。其说明明确区分未改设备实现与 `rope_fp4` 的TVM-FFI主机封装适配。其中 `include/sgl_kernel/speculative/eagle.cuh`、`ngram.cuh`、`sampling.cuh` 为自 `HYGON-AI/sglang-das` `bdb08e8` 原样继承的第三方源码（Apache-2.0），完整保留 SGLang team 与 FlashInfer team 原始版权声明，未添加 HYGON 版权头。`kernels/sglang_indexer_quant.py` 保留Apache-2.0标识和来源说明；`channel_config.py` 基于固定DeepInfer解析器增加channel-FP8格式校验。

[历史运行时指纹清单](history/2026-10-28-source-manifest.json) 记录2026-10-28文档整理前87个代码/源码清单文件；本次Git初始化不修改这些文件。它不是未来强制所有实现永远不变的发布策略，也不替代runtime已有的源码pin。

本仓库自有新增代码采用 [Apache-2.0](../LICENSE) 许可证发布；[第三方声明](../THIRD_PARTY_NOTICES.md) 和 `licenses/` 保留继承源码的来源许可与声明。分发源码或 wheel 时须同时保留根目录 `LICENSE`、`THIRD_PARTY_NOTICES.md` 与 `licenses/`；本仓库不分发厂商二进制、模型权重或外部 adapter 源码。

## 参考规范的对应关系

采用参考版本 `7b1a7f5da393befe2d98718f4f57539a63e1a08f` 的协作、架构、治理、配置、能力开发、升级与验证原则。本仓对应入口见[文档中心](README.md)。

参考库是方法与工具仓，本仓是 DeepInfer 运行时仓，因此使用实际 worker hook 和源码路径接入，不复制 SGLang 插件发现 API、业务包禁止规则或工具/Skill 命令。参考的运行时目录是提案；本仓的当前目录、目标分层及未完成拆分在[目录规范](directories.md)分别说明。

参考库的测试建议按任务采用；本仓遵循用户约束，默认只执行项目 lint，不自行新增单测。命名和缩进等本仓补充规则见[代码约定](code-style.md)。这些文档规则不表示现有运行时代码已经逐项完成整改。


EPLB静态副本策略参照固定 `bdb08e8` 的 `srt/eplb/expert_location.py`（`compute_logical_to_rank_dispatch_physical_map`、nearest优先级及公平随机分配）和 `srt/arg_groups/parallel_hook.py`（DeepEP下默认static）。本仓以物理到逻辑布局重建升序副本候选，计算主模型与草稿各布局组的静态映射；未复制SGLang运行时配置或依赖其宿主对象。实现与原参考函数的对拍结果记录在阶段历史中。
