# 验证记录与能力范围

本文区分历史模型结果、本次仓库交付和未验证项。下列数字来自本地冻结 v47 验收记录，原始模型/trace 文件不随 Git 分发。

## 2026-10-27 v47 历史验证

模型为 DeepSeek-V4.1-Flash-Channel-FP8，DeepInfer 774ce24，plugin 快照 `plugin-model-v47-attempt53`，SGLang 对照 bdb08e8。镜像、vendor 与硬件约束见 [安装文档](installation.md)。

| 项目 | CP8EP8 / attempt53 | DP8EP8 / attempt54 |
|---|---:|---:|
| 唯一题正确数 | 109/112 | 109/112 |
| SGLang 正确数 | 109/112 | 109/112 |
| 提取答案等价 | 112/112 | 112/112 |
| 答案字符串完全一致 | 112/112 | 111/112 |
| 全 token 序列一致 | 71/112 | 75/112 |
| 重复答案一致 / 正确 | 16/16 / 15/16 | 16/16 / 15/16 |
| Graph replay | 1161 | 每 rank 590 |

题集包括数学、结构化处理和四档长度检索。相同题集、token 输入、解析器和评分器，不代表任意输入或所有 logits 一致。

## 独立 decode 性能

DP8EP8、低延迟 masked、Graph batch6/global48、65536输入→512输出、NEXTN0。三个无 profiler 的16步窗口各取八 rank 最大耗时，再取中位数；这是执行窗口，不是 HTTP 延迟。

| 对象 | 窗口 ms/步 | 中位 ms/步 |
|---|---|---:|
| DeepInfer v47 | 38.566494 / 38.494584 / 38.464894 | 38.494584 |
| SGLang | 38.424379 / 38.553804 / 38.555060 | 38.553804 |

该负载基本追平，不能根据约0.15%的差值宣称稳定领先。48条性能输出逐token一致。后段独立 profile 合并八卡 CPU/Python 栈；2个250ms窗口通过 Perfetto 类别计数校验，原始重叠 slice 诊断仍保留。

## 证据位置与当前限制

历史证据在配套 adapter 的 `docs/evidence/2026-10-27-performance-alignment/`：`decode-v47.md`、`decode-v44/combined-v47-accuracy-acceptance.json`、`decode-v44/decode-v47-results.json`。这些是外部档案的相对位置，不是本仓已分发资源。

本仓 [source-manifest.json](source-manifest.json) 记录2026-10-28文档整理前的运行时文件指纹，用于证明本次未修改运行时；它不是新模型验证。源码未来修改时保留该历史语义。

| 项目 | 状态 |
|---|---|
| 上述固定 CP/DP 精度和 decode 性能 | 历史 verified |
| v47 prefill 性能重测 | pending |
| native-cache/bounded replay + DSpark | 不支持当前组合，安装拒绝 NEXTN |
| channel-FP8 EPLB 权重迁移 | 未验收，rearrangement 禁止 |
| 完整统一 registry / 快关 / framework-free 拆分 | pending |
| wheel、服务部署、多机与其他模型 | 本次未验证 |
| 本次文档、仓库和 lint 交付 | 结果见 [交付记录](delivery.md) |
