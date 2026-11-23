# FP8 MegaMoE 的工作树来源与共享 adapter 接口

| 组件 | 版本与归属 |
|---|---|
| DeepInfer | `774ce244b87cc0eb8d4b94ab9f5de2ab22049f01`，保留 loader、MoE 与 DSpark 的源码检查 |
| 11 月 2 日 plugin | 本地 `feat/deepseek-v41-megamoe`，基于 [44c3dd2](https://github.com/maxiaobetter/hcu-deepinfer-plugin/commit/44c3dd2d534b06cb3bc94362c74d2e2c203600da)，另含当时未提交的模型方法、provider 与安装代码。归档的 `dsv41-fp8-megamoe-ifb/steady-plugin-manifest.json` 覆盖了该工作树的 197 个文件 |
| 实跑 adapter | `adapter-v85`，运行时挂载到 `/opt/hcu-adapter`，来自 `d1bbc3c` 开发线。原始文件指纹见同一归档的 `source-di.json` |
| 当前 adapter 接口 | [adapter-das-fork 23d18bb](https://github.com/maxiaobetter/adapter-das-fork/tree/23d18bb854d6a1c9f141a495ddfd935fb6650998)。模型绑定与报告统一经 `integrations.bindings.adapter_registry()` 访问对应布局的 registry |
| 组织参考 | [sglang-plugin-das-fork c11e2c9](https://github.com/maxiaobetter/sglang-plugin-das-fork/tree/c11e2c9ab0d11b5819dc42d1ee2e37d3c63c23eb)，采用按模型方法、宿主接入和计算实现分层的阅读入口 |

历史 CP8/EP8 图文诊断在修正 MegaMoE Graph 参数更新后为 28/28，target/draft 各重放 24 次。后续 CP 的 EPLB 开关对照记录了实际重排及正确输出。DP 最终对照待验证。两阶段的依赖和实现细节见 [11 月 2 日记录](2026-11-02-fp8-megamoe.md)。

本轮迁入上述 MegaMoE 工作树并适配 registry。当前组合的 prefill、decode、MTP 和变输入 Graph 重放均未验证，性能与端到端精度待按[验收顺序](../validation.md)复核。

## DeepGEMM + DeepEP 离线启动示例

示例版本 `1a13eaa` 的本地 L0、三个 shell 入口的 `bash -n` 和 `--help` 均已通过。当前组合在 CP8/EP8 上仍有三项待实测：Base 完成真实文本续写，DSpark 产生提议并由主模型验证，DSpark + EPLB 达到重排周期并记录实际重排日志。
