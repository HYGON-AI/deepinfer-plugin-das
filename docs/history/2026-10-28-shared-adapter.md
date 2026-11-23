# 2026-10-28 共用 adapter 迁移候选

## 基线

plugin 基线为 `cc1cf62e58b2b2dac1ba2966fbab5a820373484e`，候选分支 `codex/shared-adapter-compliance`；配套 adapter-das 分支 `codex/merge-deepinfer`，基于 `093af71e93a0ced2ff39aed4e91cc78da91a6e54`。以 adapter-das 开发规约为主，hcu-sglang-plugin 仅作为文档组织方法补充。

原运行目录和冻结实验不修改。主对话另有 DSpark 工作树改动，本候选不包含这些增量；切换前需合并功能差异，不可覆盖主对话当前代码。

## 修改

- 公共数值依赖由顶层 `kernels` 改为 `hcu_adapter.kernels`；配套 adapter 使用统一配置、选择与 runtime registry。
- Indexer、top-k、路由、decode movement 安装接线移到 `integrations/`；native Indexer 的框架 metadata 转换移到集成层，计算函数改为显式张量参数。
- 模块/类覆盖统一通过 `integrations.bindings.bind` 调用 adapter `replace`；保留当前基线、namespace 和覆盖历史。模型实例内的权重与运行资源仍由模型报告记录。
- 报告增加 `adapter_overrides`；安装失败锁定当前 worker，防止重复接入半安装状态。KV 源码契约校验提前到对应绑定之前。
- 操作手册、目录和开发规约同步；本文件保留过程，历史 v47 验收记录及 34 个固定 native 源文件不改写。

## 验证边界

执行与 GitHub CI 相同的 `python3 ci/l0_gate.py` 和 `git diff --check`；L0 覆盖 Python AST、文档链接、JSON、固定 native 源文件及 kernel 分层检查。结果为 61 个 Python、23 个 Markdown、2 个 JSON、83 条文档链接及 34 个 native 源文件检查通过，零失败，空白检查通过。

未新增单测，未运行整模型、Graph 或性能测试。原历史验收不自动适用于新目录组合。配套迁移后的功能由主对话完成节点回归，再决定部署和主分支合并。

## 成对切换

按 [安装手册](../installation.md) 设置新 adapter/plugin 路径、`HCU_ADAPTER_HOST=deepinfer`，迁移旧 adapter 的 `runtime` 到 `hosts.deepinfer`。不要同时加载旧 adapter。回退时恢复两者原路径和配置并重启 worker。若主对话增加模块/类覆盖，应接入 `integrations.bindings.bind`，框架 metadata 不再放回 kernels。

## 后续组合验证

DSpark增量已合入v53；c2f659f加配置注册修复与此plugin通过CP8EP8、DP8EP8整套112题及16重复请求，随机采样回退也通过。首次配置注册失败与完整指标见[DSpark记录](2026-10-28-dspark.md)。以上保留初次迁移时的验证边界，后续结果以该记录为准。
