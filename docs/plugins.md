# 插件能力开发指南

本文用于修改当前 DeepInfer 插件；先确定[职责归属](governance.md)，再按[目录规范](directories.md)放置代码。

## 输入与设计

明确目标行为、模型、dtype/shape、prefill/decode、Graph、并行和量化范围；记录 upstream/plugin/adapter/vendor 版本与工作区状态。读取真实 caller、返回值、缓存和下一消费者，确认 norm、KV 写入与 collective 的所有者，避免重复执行。

优先使用固定 DeepInfer 版本已有的后端或安全接缝；不足时记录最小接口缺口及明确的 rebind 方案。SGLang 的 `HookRegistry`、AROUND/BEFORE/AFTER 和插件 entry point 不是当前 DeepInfer 的接口，不能照搬调用。

## 实现与接入

1. 按功能实现张量逻辑和 vendor 调用，框架对象转换与绑定独立组织。
2. 在 `ChannelFP8Config` 中声明需要的策略、默认值与合法组合，更新配置手册。
3. 沿现有 `register_worker_hook()` → loader → `integration.install()` → 模型 prepare 链接入，检查真实目标和完整参数。
4. 核对 adapter 已有包装、旧 import 别名和重复安装行为；保存有效基线，明确停用或不支持时的处理。
5. 确认资源在正确 worker、设备和阶段建立；模型准备、JIT/通信预热与 Graph capture 的顺序保持明确。

可选依赖缺失和不支持模式可以按已声明策略回退；真正的数值、缓存或 kernel 错误应保留错误。目标函数存在、安装日志打印和路径实际执行分别核对。

## 检查与交付

先执行[本地 lint](ci.md)。需要运行时验收时，按[验证规范](validation.md)检查入口、支持/回退、缓存状态、变输入 Graph 和目标模型组合；按任务选取范围，不默认新增单测或启动 GPU。

提交当前功能代码、配置与对应手册，阶段过程和结果写 `docs/history/`。未执行的验证明确记录，不沿用旧成绩代替新实现结果。升级任务另读[升级指南](upgrading.md)。
