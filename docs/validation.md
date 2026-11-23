# 验证规范

本文定义验证范围和结论；历史实验数字位于[历史目录](history/README.md)。日常提交默认执行[CI 对应 lint](ci.md)，不默认创建单测或启动完整 GPU 套件。

## 环境与组合

运行时验证记录代码 SHA/dirty、实际 import 来源、Python/Torch/DTK/vendor、设备、模型、输入与参数。官方基线、官方 + adapter、官方 + plugin、官方 + adapter + plugin 分别判断适用性；依赖 adapter 的能力不强制单独 plugin 运行。单仓结果不能替代部署组合结果。

## Adapter/plugin 验收顺序

1. **核对实际调用。** 原生与候选分别覆盖 prefill、decode、MTP、Graph 及所有服务请求的 rank。逐项记录 kernel 符号、模板参数、关键实参、每 rank 次数、首次 launch 的 grid/block 和 phase。确认权重、缓存、dtype、scale、累加与舍入契约。Graph 同址换入另一组输入再重放并核对输出。差异优先修正分发；有证据的性能项或非确定性行为登记到台账。
2. **对比性能。** 调用对齐后，以相同输入、并发和预热关闭 profiler 测 TTFT、吞吐和每 token 耗时，并核对 cached_tokens。
3. **对比端到端精度。** 固定真实请求、seed 与 greedy 配置，逐项对比 token、接受数和数据集得分。首 token 分叉时先核对 top-k 并列和 prefill argmax / draft+verify 路径。fake-prefill 样本限于调用分析。
4. **定位未解释的差异。** 调用差异无法归类或端到端精度失败时，用同一份真实输入逐元素对拍定位首个分叉。

台账逐项标明已对齐、存在差异或未验证，并附源代码、安装包路径与哈希/ABI、profile 和输入输出证据。日常代码整理运行仓库 L0；涉及 GPU 的各项结论保留到对应阶段实测。

## 排查与记录

先确认 token、位置和实际算子路径，再定位首个分叉。缓存命中、重算及不同并行形态分别比较；Graph 回放不运行 Python forward hook，探针应证明自身命中且未改变问题。

多 rank 卡住先查退出/OOM 的 rank，再查 collective、shape 与顺序。性能先核对资源占用、冷编译/预热、实际路径，再分析 CPU 调度、kernel、通信与同步。

历史记录包含日期、需求、版本、执行命令、断言、结果和未覆盖项。`passed` 表示本次执行并满足断言；`failed` 表示执行失败；`pending` 表示尚未执行或受阻；`not-applicable` 需要适用性理由。大日志与 trace 单独保存，仓库只保存摘要及证据位置。
