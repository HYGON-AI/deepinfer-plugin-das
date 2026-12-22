# 故障定位与回退

本文处理当前固定组合的启动、数值、Graph 与性能问题；不操作共享节点上的其他任务。

| 现象 | 首先核对 |
|---|---|
| 缺少 LightOp/FlashMLA 符号 | wheel来源、ABI、隔离路径优先级和依赖构建 |
| mHC 输出异常或 NaN | AITER code-object-v5 路径、首个异常边界、是否实际写出输出 |
| NEXTN / DSpark 安装拒绝 | native-flow 当前限 NEXTN0；不删除守卫强行运行 |
| 仅 Graph 出错 | capture batch、动态metadata更新、缓冲地址及变输入 replay |
| 精度变差 | 固定题集/输入/采样，定位首个不同阶段；答案等价和token相同分别记录 |
| 性能突然变慢 | GPU占用、预热、实际算子路径、额外copy、并行拓扑及依赖变化 |
| adapter dump 与 prof 不一致 | plugin 可能在基线登记后换绑；联合检查实际函数和plugin报告 |

## 停用与回退

`HCU_QUANT_CONTEXT` 为空会使 Channel-FP8 worker hook 不注册；`HCU_INT4_CONTEXT` 不为 `1` 时 Channel-INT4 hook 不注册。对已经安装的进程无效。当前 channel-FP8 和 Channel-INT4 模型都依赖插件直接加载，关闭插件并不保证同一模型能由 adapter 单独加载。两条量化路径不能装进同一个进程。

回退优先恢复一整套已验证的 upstream、adapter、plugin、vendor、配置和模型格式，再启动新进程。不要在原进程中还原单个函数或热切 Graph provider。旧函数应是安装时保存的有效 adapter 基线，不重新导入未经适配的官方函数。

当前 `HCU_DISABLE_OPS` 只覆盖 adapter 部分入口，没有统一控制全部 plugin 算子；不能将设置了未知名字视为完成隔离。需要具体路径的隔离实验时先确认实现确实消费该开关。

排障报告包含首次错误、固定版本、请求/shape/dtype、实际绑定、发生于加载/eager/capture/replay的阶段、变更与结果。原始日志保存在本任务 artifacts，提交前脱敏。
