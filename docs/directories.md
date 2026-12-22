# 目录与文件职责规范

本文规定文件归属，区分当前目录与后续拆分方向。运行时调用关系见[架构](architecture.md)。

## 当前目录

```text
deepinfer-plugin-das/
├── README.md                    使用入口
├── AGENTS.md                    Agent 工作约定
├── hcu_quant_plugin/            当前运行时包，保留现有导入名
│   ├── bootstrap.py             worker 导入接入
│   ├── config.py                插件策略与合法组合
│   ├── integration.py           公开安装入口与失败状态
│   ├── models/deepseek_v41/      模型 hooks、加载后准备与报告
│   │   └── methods/             Attention/KV/DSpark/Engram 等模型策略
│   ├── layers/channel_fp8.py    Linear/MoE/Wv 权重与执行方法
│   ├── direct_checkpoint.py    直接加载入口与加载报告
│   ├── channel_config.py       channel-FP8 checkpoint 格式解析
│   ├── channel_int4_config.py  Channel-INT4 checkpoint 格式解析
│   ├── int4_checkpoint.py      Channel-INT4 coverage 与检查
│   ├── direct_int4_checkpoint.py Channel-INT4 直接加载
│   ├── int4_bootstrap.py       Channel-INT4 worker 导入接入
│   ├── integrations/           框架 metadata、安装接线与统一覆盖登记
│   └── kernels/                 张量实现、vendor 封装及原生资源
├── probe_channel_runtime.py     现有手动探针
├── docs/                        操作手册、架构与仓库规范
│   └── history/                 适配过程、实验和版本记录
├── tools/                       独立 MegaMoE wheel 构建与依赖检查
├── ci/                          CPU lint 实现
├── .github/workflows/           GitHub CI 配方
├── LICENSE                      本仓库 Apache-2.0 许可证
├── THIRD_PARTY_NOTICES.md       第三方源码声明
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

`integrations/` 已承接 Indexer、top-k、路由、decode movement 的框架安装与 metadata 转换；`kernels/` 不再导入 DeepInfer 或安装框架绑定。`models/deepseek_v41/methods/` 集中模型执行策略，包括 Attention、KV、bounded replay、DSpark、Engram、mHC 与采样；hooks 和 model prepare 显式调用这些策略。模块/类换绑通过 `integrations.bindings` 进入共用 adapter registry。模型实例状态仍由模型 prepare 和报告管理。

`direct_checkpoint.py` 与 `channel_config.py` 保留现有加载和格式解析路径，继续承接真实实现；这次重构不迁移外部加载诊断所用的入口。包根的 `register()`、bootstrap、config 和 integration 也是稳定接入边界。旧根目录模型策略模块已移除，内部调用与运行时计数查询使用新路径，没有双份实现或空兼容壳。

开发归属、配置、登记和快关以 adapter-das 为主；hcu-sglang-plugin 的文档方法作补充，不要求照搬其目录提案。

## 文件与产物

文件名应表达职责，禁止把试验轮次堆成多个生产实现；历史版本由 Git 和 `docs/history/` 保留。新增工具、模板或测试时按实际需要创建目录，不建立无用途的空目录。

源码包、许可证和必要原生资源进入 Git；模型、凭据、二进制、trace、原始日志、构建与缓存留在忽略目录。文档的外部输入用变量表示，链接保持可随仓库克隆使用。

`pyproject.toml` 定义插件包与 JIT 源码资源；安装不附带外部推理环境。`register()` 显式接入 DeepInfer worker 链，没有自动发现 entry point。

## 具体实现与组合入口

具体实现按共享 adapter 的档位规则命名：Triton kernel 使用 `_triton`，Torch 数值实现使用 `_emu`，C++ JIT 封装使用 `_cpp`。继承的 TileLang mHC split 实现使用 `_fork`，保留其来源说明。裸名模块只作为配置、状态、路由或多个实现的组合入口；其中的 Triton 计算已抽到同词根 `_triton` 模块，L0 检查禁止重新内嵌 JIT kernel。

Engram 的 buffer 属性读取由 `integrations/engram_fetch.py` 负责；张量/通信组合入口 `kernels/engram_fetch.py` 接收显式 storage、scale、配置、通信组及容量，具体 lookup 和 FP8 恢复分别在 `_triton` 实现中。加载报告登记集成入口，GPU prof 识别实际 kernel。修改内部模块路径后需重新核验真实导入、Graph 和模型结果。

## 裸名入口清单与数值边界

以下裸名文件有实际装配、选位或状态职责，由 L0 的显式清单管理；不表示可以把计算实现放回入口。

| 文件族 | 保留职责 | 具体计算位置 |
|---|---|---|
| `native_mhc` | 权重版本/缓存、主草稿选位、统计和多库组合 | `_emu`、mHC `_triton`/`_fork`、LightOp/AITER |
| `native_channel_fp8`、`native_grouped_fp8` | 输入契约、量化/GEMM/布局组合与计数 | `_triton`、`native_grouped_fp8_emu` 与 vendor |
| `sglang_attention` | RoPE 表生命周期、prefill/decode 选择和统计 | `_emu`、`_triton`、FlashMLA |
| `router_bridge` | 准备状态、路由回退和多 backend 组合 | `_emu`、`_triton`、LightOp |
| `indexer_logits`、`indexer_pages`、`native_indexer` | dtype策略、缓存/页表合同、vendor组合和计数 | `_triton`、`indexer_pages_emu`、LightOp |
| `decode_movement`、`dspark_greedy`、`engram_fetch` | 适用条件、回退、搬运/通信组合 | 同族 `_triton`/`_emu` |
| `normal_prefill`、`masked_decode` | 权重与通信缓冲生命周期、dispatch/GEMM/combine组合 | vendor、同族 `_triton` 与显式 `_emu` helper |
| `sglang_kv_cache`、`sglang_kv_transform`、`sglang_paged_cache` | cache布局合同、生命周期和多实现组合 | `_triton`、原生 attention |
| `sglang_mhc_boundary`、`topk_bridge` | 输入验证、vendor/Triton 选择及回退 | `_triton`、AITER/LightOp |
| `packed_upload`、`tensor_contract` | host缓冲打包/传输机制、张量版本守卫 | 不实现模型数值算法 |

`input_transfer_emu` 承接累积长度计算，集成层仅翻译框架对象并绑定入口。
L0 拒绝非档位模块中的矩阵乘及列出的归约/数值 API，检查裸名入口清单；
检查是静态近似，不能替代审查任意张量表达式或验证运行时行为。
