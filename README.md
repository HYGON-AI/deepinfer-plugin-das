# hcu-deepinfer-plugin

DeepInfer 在 HCU 上的 DeepSeek-V4.1 channel-FP8 模型插件。仓库包含实际运行时代码，Python 包名保持 `hcu_quant_plugin`；本地旧目录名 `hcu-deepinfer-quant-plugin` 不影响导入。

插件在固定 DeepInfer + HCU adapter + vendor 组合上提供 channel-FP8 直接加载、SGLang 对齐的模型执行路径、原生 KV 页与 bounded replay。HCU 平台兼容由独立 adapter 提供；本仓当前不是可单独 `pip install` 的完整推理环境，也没有 HTTP serving 入口。

## 使用入口

| 任务 | 文档 |
|---|---|
| 第一次阅读、查文档 | [文档目录](docs/README.md)、[阅读指南](docs/reading-guide.md) |
| 准备依赖并接入启动器 | [安装与启用](docs/installation.md) |
| 选择模型策略、查默认值 | [配置说明](docs/configuration.md) |
| 理解代码、增加能力 | [架构](docs/architecture.md)、[开发规范](docs/contributing.md) |
| 判断 adapter/plugin 归属 | [职责与组合契约](docs/governance.md) |
| 查结果、排障、升级或回退 | [验证记录](docs/validation.md)、[排障与回退](docs/troubleshooting.md) |
| 修改后提交 | [CI 与检查范围](docs/ci.md)、[AGENTS.md](AGENTS.md) |
| 查继承源码和许可 | [来源记录](docs/sources.md)、[第三方声明](THIRD_PARTY_NOTICES.md) |

## 已记录的验证范围

2026-10-27 冻结 v47：CP8EP8、DP8EP8 各 109/112 正确，与 SGLang 的 112 个提取答案均等价，16 次重复答案一致。完整 token 序列分别 71/112、75/112 一致。

独立 decode：DP8EP8、Graph batch6/global48、65536 输入→512 输出、NEXTN0，DeepInfer 38.494584 ms/步，SGLang bdb08e8 38.553804 ms/步；该负载基本追平。48 条性能输出逐 token 相同。上述是冻结运行记录，不是本次文档发布重新执行的 GPU 结果，完整限制见 [验证记录](docs/validation.md)。

当前原生缓存/bounded replay 组合限 NEXTN0；DSpark 在该组合下未验收且代码拒绝 NEXTN。v47 prefill 性能未重测。EPLB channel-FP8 权重迁移未验收。模型权重保持 FP8 原始字节直接加载；Indexer 的 FP4 表示是独立的索引量化策略，不表示模型权重被转换为 FP4。

## 文档参考

文档组织和组合治理参考 [Sherlolo/hcu-sglang-plugin](https://github.com/Sherlolo/hcu-sglang-plugin/tree/7b1a7f5da393befe2d98718f4f57539a63e1a08f)，并按本仓真实代码重新编写。参考仓库是方法库；本仓是运行时实现，不照搬其 SGLang entry point、Skill 工具或服务命令。历史实现说明保留在 [history.md](docs/history.md)。
