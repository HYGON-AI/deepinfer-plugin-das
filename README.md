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

## 运行时代码入口

| 修改目标 | 从这里开始 |
|---|---|
| 为每个 worker 注册插件 | [公开入口](hcu_quant_plugin/__init__.py)、[engine 导入钩子](hcu_quant_plugin/bootstrap.py) |
| 选择 DeepEP 或 MegaMoE、配置 target/draft | [ChannelFP8Config](hcu_quant_plugin/config.py) |
| 跟踪模型加载及绑定 | [安装顺序](hcu_quant_plugin/models/deepseek_v41/hooks.py)、[共享 adapter 登记](hcu_quant_plugin/integrations/bindings.py) |
| 检查 MegaMoE 权重、通信与 EPLB | [框架接入](hcu_quant_plugin/integrations/megamoe.py)、[模型 forward](hcu_quant_plugin/models/deepseek_v41/methods/megamoe.py)、[DTK 调用](hcu_quant_plugin/kernels/megamoe_dtk.py) |

当前代码包含 11 月 2 日 CP 实跑工作树中的 FP8 MegaMoE/EPLB 路径，默认策略继续使用原有后端。当前共享 adapter 的整模型验收待执行。[版本与验证范围](docs/history/2026-11-23-shared-adapter.md)
