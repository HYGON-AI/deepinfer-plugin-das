# hcu-deepinfer-plugin

DeepInfer 在 HCU 上的 DeepSeek-V4.1 channel-FP8 模型插件。仓库包含实际运行时代码，Python 包名保持 `hcu_quant_plugin`；本地旧目录名 `hcu-deepinfer-quant-plugin` 不影响导入。

插件在固定 DeepInfer + HCU adapter + vendor 组合上提供 channel-FP8 直接加载、SGLang 对齐的模型执行路径、原生 KV 页与 bounded replay。HCU 平台兼容由独立 adapter 提供；本仓可通过 `pip install -e . --no-deps` 安装插件包；固定的 DeepInfer、adapter、Torch 和 vendor 依赖须另外准备，没有 HTTP serving 入口。

## 使用入口

| 任务 | 文档 |
|---|---|
| 第一次阅读、查文档 | [文档目录](docs/README.md)、[阅读指南](docs/reading-guide.md) |
| 准备依赖并接入启动器 | [安装与启用](docs/installation.md) |
| 选择模型策略、查默认值 | [配置说明](docs/configuration.md) |
| 理解代码、增加能力 | [架构](docs/architecture.md)、[能力开发](docs/plugins.md) |
| 查代码和目录约定 | [代码约定](docs/code-style.md)、[目录规范](docs/directories.md) |
| 升级与验证 | [升级指南](docs/upgrading.md)、[验证规范](docs/validation.md) |
| 判断 adapter/plugin 归属 | [职责与组合契约](docs/governance.md) |
| 排障、升级或回退 | [排障与回退](docs/troubleshooting.md)、[开发规范](docs/contributing.md) |
| 修改后提交 | [CI 与检查范围](docs/ci.md)、[AGENTS.md](AGENTS.md) |
| 查看适配过程与实验记录 | [历史目录](docs/history/README.md) |
| 查继承源码和许可 | [来源记录](docs/sources.md)、[第三方声明](THIRD_PARTY_NOTICES.md) |

## 结构参考

按 [maxiaobetter/sglang-plugin-das](https://github.com/maxiaobetter/sglang-plugin-das/tree/c1673ae347794e615d397d06e33debb97e241b75) 的轻量注册、模型 hooks/methods 和层实现分工组织。DeepInfer 使用显式 `hcu_quant_plugin.register()` 和既有 worker hook，不声明 SGLang entry point。详见[第一阶段](docs/history/2026-11-02-model-layer-layout.md)与[模型策略迁移](docs/history/2026-11-02-model-methods-layout.md)。
