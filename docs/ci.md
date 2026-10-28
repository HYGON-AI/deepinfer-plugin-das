# CI 与本地检查

本文说明本仓已实现的检查及其边界。GitHub Actions 配方见 [.github/workflows/lint.yml](../.github/workflows/lint.yml)。

在仓库根运行：

```bash
python3 ci/l0_gate.py
git diff --check
git diff --cached --check
```

L0 仅用标准库，检查 Python AST、JSON 解析、Markdown 本仓相对文件链接、文档行尾空白以及 vendored native 源码清单的文件指纹。不会 import Torch、plugin 或 adapter，不访问 GPU，不执行模型。

当前不检查 Markdown 标题锚点、Mermaid 渲染、全部敏感信息模式、算子登记完整性、数值、Graph 或性能。仓库推送前另检查暂存文件与可疑凭据。Python语法通过不等于运行接口兼容。

未配置 GPU runner，也没有自动发布 wheel/image。GitHub workflow 文件存在不代表远端运行成功，真实状态记入交付记录。用户要求的额外验证按任务执行，不默认新增单测或启动完整测试套件。
