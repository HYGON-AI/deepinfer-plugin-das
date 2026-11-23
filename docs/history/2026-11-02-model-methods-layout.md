# 模型执行策略迁移（2026-11-02）

延续[模型与层结构整理](2026-11-02-model-layer-layout.md)，参考仓库仍固定在
`maxiaobetter/sglang-plugin-das` 的 `c1673ae347794e615d397d06e33debb97e241b75`。

## 两个独立变更

1. `9b04b36` 先同步主工作区 v83 性能候选：EPLB 映射批量搬运、KV/index 动态长度和融合视觉 RoPE。复制来源保留逐文件 SHA256 快照，安装函数与原工作区按规范化导入后的 AST 比较一致。原性能与数值记录见[性能跟进](2026-11-02-cp-vision-performance.md)。
2. 本次结构迁移以 `9b04b36` 为基线，只移动模型执行策略和调整导入、运行时模块查询及文档，不再修改数值 kernels、默认配置、source pin 或绑定顺序。

## 模块映射

以下 13 个模块从 `hcu_quant_plugin/<name>.py` 移入
`hcu_quant_plugin/models/deepseek_v41/methods/<name>.py`：

- `activation_inputs`、`attention`、`bounded_replay`
- `dspark`、`engram`、`greedy_sampling`
- `kv_cache`、`lm_head`、`mhc`、`native_cache`
- `normal_prefill`、`q_lora_norm`、`shared_experts`

hooks 和 model prepare 使用新路径；退出报告中的 `sys.modules` 计数查询同步更新。
各模块原有进程状态和延迟加载保持在单一实现中。内部旧导入路径不再提供，外部诊断
如直接引用这些模块须同步更新。

`register()`、`bootstrap.register_worker_hook()`、`integration.install()`、config、
`direct_checkpoint` 与 `channel_config` 保留原入口。直接加载模块继续保存真实实现，
不增加只转发名称的兼容文件。框架 metadata 接线仍在 integrations，张量实现仍在 kernels。

打包元数据采用 `project.license-files`，构建依赖最低为 setuptools 77，避免沿用已弃用的许可证字段。

## 本地验证与边界

- Python 3.12 执行 CI 原命令 `python3 ci/l0_gate.py`，检查 AST、层次、文档链接及 36 份原生源码指纹。
- 对 111 个既有 Python 模块比较规范化 AST，仅允许导入路径和运行时模块名改变；13 个迁移模块的执行语句保持一致。
- 检查包内导入解析、新旧文件集合、轻量注册幂等以及 wheel 内源码和资源完整性。
- 执行 `git diff --check`、暂存 diff 检查与最终 commit whitespace 检查。

没有新增单测，也没有启动 GPU。原 v83 测量属于旧布局冻结快照；目录迁移后的
模型、Graph、性能验收均为 pending，不将 AST 一致或 lint 通过等同于整模型通过。
