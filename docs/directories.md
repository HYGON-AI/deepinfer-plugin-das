# 目录与文件职责规范

本文规定文件归属，区分当前目录与后续拆分方向。运行时调用关系见[架构](architecture.md)。

## 当前目录

```text
hcu-deepinfer-plugin/
├── README.md                    使用入口
├── AGENTS.md                    Agent 工作约定
├── hcu_quant_plugin/            当前运行时包，保留现有导入名
│   ├── bootstrap.py             worker 导入接入
│   ├── config.py                插件策略与合法组合
│   ├── integration.py           安装聚合与模型准备
│   ├── *.py                     现有模型/功能模块
│   └── kernels/                 张量实现、vendor 封装及原生资源
├── probe_channel_runtime.py     现有手动探针
├── docs/                        操作手册、架构与仓库规范
│   └── history/                 适配过程、实验和版本记录
├── ci/                          CPU lint 实现
├── .github/workflows/           GitHub CI 配方
├── licenses/                    继承源码许可
└── artifacts/、outputs/         本地产物，Git 忽略
```

## 实现分层

| 职责 | 放置原则 |
|---|---|
| 启动入口 | 只负责装配和传播，保持轻量 |
| 注册与绑定 | 聚合目标、顺序、幂等或冲突处理，独立于计算代码 |
| 配置与能力 | 集中维护默认值、支持条件和依赖判断 |
| 功能实现 | 按功能组织，明确输入输出、状态和有效回退 |
| 模型专属行为 | 保持模型归属明确，不当作跨模型公共默认 |
| 框架/adapter 接缝 | 负责类、metadata、别名和生命周期转换 |
| 公共 kernels | 接收张量和明确参数，不负责识别框架模型类或替换框架函数 |

参考仓库提出的 `features/<feature>/hooks.py + implementation.py`、`models/<family>/`、`integrations/` 是运行时目录提案，不是要求机械复制的现成 API。本仓后续拆分可采用这些边界；当前未创建这些运行时目录，也未移动现有模块。

已知当前 `kernels/native_indexer.py`、`kernels/router_bridge.py` 等包含框架识别或安装逻辑，`integration.py` 集中多个职责。它们尚未完成上述分层。整改需同步旧导入、入口可达性、绑定顺序和调用方，不能仅移动文件后声明完成。

## 文件与产物

文件名应表达职责，禁止把试验轮次堆成多个生产实现；历史版本由 Git 和 `docs/history/` 保留。新增工具、模板或测试时按实际需要创建目录，不建立无用途的空目录。

源码包、许可证和必要原生资源进入 Git；模型、凭据、二进制、trace、原始日志、构建与缓存留在忽略目录。文档的外部输入用变量表示，链接保持可随仓库克隆使用。

当前没有 `pyproject.toml`、wheel 或正式插件发现入口。增加打包时需同步入口、依赖、资源声明、安装手册和适用检查；不可将源码路径接入描述为已支持标准安装。
