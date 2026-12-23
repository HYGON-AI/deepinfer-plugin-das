# 适配过程与历史记录

此目录保存适配过程、阶段实现和验证结果。记录中的版本、配置和结论只适用于对应阶段。当前使用方式见[操作手册与仓库规范](../README.md)。

| 记录 | 内容 |
|---|---|
| [2026-11-23 共享 adapter 接口](2026-11-23-shared-adapter.md) | MegaMoE 实跑来源、当前代码与验证范围 |
| [2026-11-02 FP8 MegaMoE](2026-11-02-fp8-megamoe.md) | pack5、Graph 参数修复和 CP 诊断 |
| [2026-11-01 动态专家计数](2026-11-01-dynamic-expert-count.md) | Normal prefill 接收长度特化的候选修复与验证范围 |
| [2026-10-28 DSpark](2026-10-28-dspark.md) | 缓存、bounded replay、greedy/generic Graph与完整精度/接受率/性能 |
| [v47 实现说明](v47-implementation-notes.md) | 保留原 README 中的阶段接入、候选路径和历史说明 |
| [2026-10-27 v47 验证](2026-10-27-v47-validation.md) | 固定 CP/DP 精度、decode 性能、已执行与未执行范围 |
| [2026-10-28 源码指纹快照](2026-10-28-source-manifest.json) | 文档整理前的运行时文件指纹；不作为未来版本的强制固定清单 |

新增记录使用 `日期-主题.md`，注明目标、代码与依赖版本、关键修改、执行方法、结果和遗留问题。已完成阶段保留原结论，后续修正在新记录中说明。原始大日志和 trace 不放入 Git；需引用时提供可访问的证据位置。

会影响当前安装、参数或开发流程的变更，同时更新对应手册或规范；过程细节留在本目录。

- [2026-10-28 共用 adapter 迁移](2026-10-28-shared-adapter.md)：目录和登记变更、来源、验证边界。

- [2026-10-28 输入上传与接受率](2026-10-28-input-acceptance.md)：融合metadata组合、pinned打包上传、接受率边界诊断。

- [新版 adapter、DSpark 变长与 EPLB](2026-10-28-upstream-features.md)

- [组件归档与本地结构验证（2026-10-29）](2026-10-29-component-normalization.md)

- [2026-11-01 Vision policy candidate](2026-11-01-vision-policy.md)

- [模型与层结构整理](2026-11-02-model-layer-layout.md)

- [CP EPLB 与视觉性能跟进](2026-11-02-cp-vision-performance.md)

- [模型执行策略迁移](2026-11-02-model-methods-layout.md)

- [2026-12-22 Channel-INT4 插件接入](2026-12-22-channel-int4.md)
