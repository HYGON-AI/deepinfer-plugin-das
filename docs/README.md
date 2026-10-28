# 文档目录与维护规范

本文为使用者和维护者提供当前运行时文档入口。

| 文档 | 用途 | 更新触发 |
|---|---|---|
| [reading-guide.md](reading-guide.md) | 按任务确定阅读顺序 | 新增工作流程 |
| [architecture.md](architecture.md) | 模块职责与装配过程 | 改入口、缓存或资源生命周期 |
| [governance.md](governance.md) | 双仓边界、目标所有权、状态定义 | 新能力或跨仓接口变化 |
| [installation.md](installation.md) | 依赖、源码接入和启动顺序 | 入口或运行基线变化 |
| [configuration.md](configuration.md) | 字段、默认值、组合限制、环境归属 | 配置变化 |
| [contributing.md](contributing.md) | 开发、升级、提交与交接流程 | 开发流程变化 |
| [validation.md](validation.md) | 历史验收、证据分发范围、当前未测项 | 新验证完成 |
| [troubleshooting.md](troubleshooting.md) | 失败定位和有效回退 | 新故障或回退方式 |
| [ci.md](ci.md) | 实际检查命令和覆盖边界 | CI 变化 |
| [sources.md](sources.md) | 来源版本、许可和快照语义 | 继承源码变化 |
| [delivery.md](delivery.md) | 本次仓库整理、检查与发布记录 | 交付状态变化 |
| [history.md](history.md) | 冻结 v47 原 README | 保留历史，不改写旧结论 |

文档说明用途、适用版本、输入、执行方式与结果边界。当前实现与规划分开，历史 GPU 结果注明日期和配置。新增页面同步本表和阅读指南；共享链接留在仓库内部，外部源码使用固定版本链接。本地目录不作为可克隆的证据链接。
