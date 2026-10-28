# 仓库工作约定

先读 `docs/README.md`、`docs/reading-guide.md`、`docs/governance.md`；改代码再读 `docs/code-style.md`、`docs/directories.md`、`docs/plugins.md`，升级读 `docs/upgrading.md`，验证范围读 `docs/validation.md`。

- 本仓包含运行时实现，包名为 `hcu_quant_plugin`。不修改 DeepInfer upstream、共享 adapter 或其他任务的冻结快照来迎合本仓检查。
- adapter 与 plugin 可以组合运行。新增行为先说明归属、目标函数、加载顺序、版本依赖和有效回退，不把最后一次赋值视为合法组合。
- 框架识别、别名绑定和生命周期处理属于集成层；张量计算放 kernels，新增公共算子接口保持 framework-free。已有混层待逐步整改，不以文档更新声称已解决。
- 操作手册、仓库规范与适配过程分开维护；阶段修改和实验结果放 `docs/history/`，影响使用的限制同步配置页。
- 配置字段集中在 `ChannelFP8Config`；新增入口、限制或默认值同步 `docs/configuration.md`。外部路径用显式变量，个人配置、日志、模型、trace、二进制产物不进 Git。
- 源码哈希 pin 仍是当前启动契约，修改它需要说明兼容依据；不得仅为了绕过错误自动接受未知源码。
- 每次修改按 `.github/workflows/lint.yml` 执行 `python3 ci/l0_gate.py`，随后 `git diff --check`。有暂存内容时同时检查 `git diff --cached --check`。改 Python 要过语法检查；L0 已包含 AST 检查。
- 不默认新增单测或启动完整 GPU 测试。按用户明确要求与变更风险确定额外验证，缺少验证时记录 pending；不把 lint 通过写成模型验收。
- 运行硬件任务须有任务范围内授权，核验资源归属，不停止其他任务，不更换共享算子库。
- 保留既有版权/许可声明；新增设计、来源和验证解释写文档或 manifest，不给运行时堆说明性注释。
- 提交前核对工作区和本次 diff，保留同事改动。推送、建仓、公开发布分别遵循用户授权；私有仓推送不意味着授权改为公开。

开发规约以 adapter-das 的 `skills/hcu-adapter-dev/SKILL.md`、`docs/governance.md` 为主；本文及 hcu-sglang-plugin 方法文档作补充。模型策略保留在 plugin，共用数值/能力路由归 adapter。模块/类替换使用 `integrations.bindings.bind`；禁止在 `kernels` 中导入宿主框架或定义安装入口。
