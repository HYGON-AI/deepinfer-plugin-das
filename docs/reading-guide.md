# 按任务阅读

| 任务 | 顺序 | 交付边界 |
|---|---|---|
| 使用已有插件 | README → installation → configuration | 确认固定依赖与声明支持范围 |
| 修改能力 | governance → directories → code-style → plugins → ci | 实现、绑定、配置、文档与适用验证 |
| 接入共用 adapter | governance → architecture → configuration | 明确每个目标的提供者和装配顺序 |
| 升级上游或算子库 | upgrading → sources → validation | 新版本重新验收，保留 last-good |
| 排查精度、Graph、性能 | troubleshooting → validation → 按需查 history | 首个异常、受控比较、精度回归 |
| 查看适配过程或旧实验 | [历史目录](history/README.md) | 按版本查看实现、结果与遗留项 |
| 提交或推送 | AGENTS.md → ci → contributing | 检查真实 diff、来源与未完成条件 |

上述文件链接见 [文档目录](README.md)。本仓未分发参考方法库的 Skill 或生成工具；使用本仓操作指南和实际入口。代码、接口和历史结果不一致时以核验后的事实修正文档，不为使文档成立而静默改变运行路径。
