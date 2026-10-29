# CI 与本地检查

本文说明本仓已实现的检查及其边界。GitHub Actions 配方见 [.github/workflows/lint.yml](../.github/workflows/lint.yml)。

在仓库根运行：

```bash
python3 ci/l0_gate.py
git diff --check
git diff --cached --check
```

L0 仅用标准库，检查 Python AST、JSON 解析、Markdown 本仓相对文件链接、文档行尾空白以及 vendored native 源码清单的文件指纹；同时检查kernels不导入框架/安装绑定，以及Triton JIT实现使用 `_triton` 模块名称。不会 import Torch、plugin 或 adapter，不访问 GPU，不执行模型。

当前未启用 Ruff、Black 或 import 排序检查；代码约定靠评审执行，不能把本 L0 称为完整风格检查。

当前不检查 Markdown 标题锚点、Mermaid 渲染、全部敏感信息模式、算子登记完整性、数值、Graph 或性能。仓库推送前另检查暂存文件与可疑凭据。Python语法通过不等于运行接口兼容。

未配置 GPU runner，也没有自动发布 wheel/image。远端执行结果在 GitHub Actions 中查看。用户要求的额外验证按任务执行，不默认新增单测或启动完整测试套件。

运行时检查的层次见[验证规范](validation.md)。参考方法库的工具测试、网页构建和 Skill 校验只适用于其相应资源，本仓未分发这些资源，不照搬为不存在的 CI 命令。本仓按用户要求默认执行 lint，不新增单测。

L0 还检查 `kernels/` 不导入 DeepInfer/SGLang/vLLM 或 integration、无安装入口；其余检查保持既有命令。此次只跑 lint，Graph、精度及性能回归由配套节点验证记录承担。

L0 还核对 kernel 档位后缀、裸名门面/机制清单，并拒绝集成层或裸名入口中的矩阵乘、
`mm/einsum/cumsum/cummax/rsqrt/softmax/sigmoid/square/mean/sum` 数值调用。
这不是完整类型分析；新增计算形式仍需人工检查，不能通过改名为“门面”绕过分层。
