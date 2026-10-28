# 2026-10-28 仓库整理交付

本次范围：保留现有运行时，整理 README、职责/配置/安装/开发/验证/回退文档，补充来源许可、Git 忽略规则与 CPU lint workflow，推送用户授权的个人私有仓库。

运行时指纹基线见 [source-manifest.json](source-manifest.json)。87 个运行时及源码清单文件与整理前一致。未重新采集 GPU 结果，未切换节点部署，未修改冻结模型验收快照。历史验收范围见 [validation.md](validation.md)。

## 本地检查

- `python3 ci/l0_gate.py`：通过，包含 53 个 Python 文件语法、2 个 JSON、Markdown 文件链接与空白、34 个继承 native 文件指纹。
- `git diff --check`、`git diff --cached --check`：通过。
- 暂存清单已检查；模型权重、二进制库、trace、日志、个人环境配置未加入提交。
- 对常见 GitHub token、私钥头、AWS access key 模式做了扫描，未命中；不表示完成全面安全审计。
- 配套 adapter 的三处说明同步在本地；其 L0 为 0 个 hard failure、74 个 warning。本次不推送 adapter。

## 远端交付

已创建用户确认的[私有仓库](https://github.com/maxiaobetter/hcu-deepinfer-plugin)。首次推送尚未成功：SSH 22/443 连接均被关闭，HTTPS 授权缺少上传 workflow 所需的 `workflow` scope。等待用户完成授权后重试；远端 CI 尚未运行。CPU lint 通过不等于新增 GPU 验收。
