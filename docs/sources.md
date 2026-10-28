# 来源与版本记录

本文记录本次私有仓库整理的来源；固定指纹是历史证据，不代表以后任意 HEAD 的兼容性。

| 来源 | 版本 | 使用范围 |
|---|---|---|
| [DeepSeek-AI/deepinfer](https://github.com/deepseek-ai/deepinfer/tree/774ce244b87cc0eb8d4b94ab9f5de2ab22049f01) | 774ce244b87cc0eb8d4b94ab9f5de2ab22049f01 | HF配置解析参考、目标接口与加载契约 |
| [HYGON-AI/sglang-das](https://github.com/HYGON-AI/sglang-das/tree/bdb08e8) | bdb08e8 | 原生JIT源码、Indexer量化及模型边界参照 |
| [Sherlolo/hcu-sglang-plugin](https://github.com/Sherlolo/hcu-sglang-plugin/tree/7b1a7f5da393befe2d98718f4f57539a63e1a08f) | 7b1a7f5da393befe2d98718f4f57539a63e1a08f | 文档组织、职责/组合/配置/交付方法参考；文档按DeepInfer重写 |
| 配套 HCU DeepInfer adapter | native-extended-v15 运行快照 | 平台与vendor基线；外部依赖，不随本仓分发 |

`kernels/sglang_native_src/source-manifest.json` 对34个继承文件逐项登记。其说明明确区分未改设备实现与 `rope_fp4` 的TVM-FFI主机封装适配。`kernels/sglang_indexer_quant.py` 保留Apache-2.0标识和来源说明；`channel_config.py` 基于固定DeepInfer解析器增加channel-FP8格式校验。

[运行时指纹清单](source-manifest.json) 记录2026-10-28文档整理前87个代码/源码清单文件；本次Git初始化不修改这些文件。它不是未来强制所有实现永远不变的发布策略，也不替代runtime已有的源码pin。

[第三方声明](../THIRD_PARTY_NOTICES.md) 和 `licenses/` 保留来源许可。当前仓库按用户要求私有保存，未另行对自有新增代码作公开授权声明。改为公开或分发wheel前，须核对全部继承内容、来源notice和新增代码授权；本次没有发布wheel或模型权重。
