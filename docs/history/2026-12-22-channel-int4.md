# 2026-12-22 Channel-INT4 插件接入

目标：在不修改 DeepInfer 源码的前提下，让 DeepSeek-V4.1-Flash Channel-INT4-w4a8 走独立插件加载和 eager 生成。

## 版本与范围

- DeepInfer DAS：`90cd4a6`，上游 `5393484`
- adapter-das：`8c8c8fa`
- 本仓基线：`9ebec31`
- 权重：`DeepSeek-V4.1-Flash-1214-Channel-INT4-w4a8`
- 硬件：BW100 / gfx936，8 卡，CP8/EP8/ENP8

checkpoint 是 compressed-tensors 混合量化。路由和 MTP 专家为 packed INT4 + BF16 `[N,1]` scale；注意力、共享专家、indexer 和 `engram.wkv` 为 INT8 + FP32 `[N,1]`；Engram 表仍是 FP8 e4m3 + UE8M0；`wo_a` 保持 BF16。

## 实现

INT4 路径与现有 Channel-FP8 插件互斥。`HCU_INT4_CONTEXT=1` 时注册 worker hook，安装配置解析、coverage、meta 改写、直接加载、INT8 Linear、packed INT4 MoE、BF16 Wv 和主机 Engram。数值实现放在 `kernels/channel_int4_emu.py`。

当前执行仍是 eager 参考路径：INT8/INT4 Linear 先按 token 做 INT8 激活，再反量化后做 FP32 GEMM；路由专家按 Python 循环逐专家计算。DSpark、CUDA Graph、Vision 和 adapter 已有的 W4A8 kernel 尚未接入。

BW100 单卡约 64 GiB。两张 Engram 表各约 94 GiB，ENP8 分片后仍需放主机。`max_model_len` 使用 32768，因为 candidate source layer 20 的 `candidate_topk_blocks=2048` 在 4096 长度下不够。`gpu_memory_utilization=0.95`，否则当前权重占用下 KV budget 为 0。

当前组合还依赖两处运行时兼容：adapter 仍读取已删除的 `KVCacheFormat.bf16_elements`；native FlashMLA 不接受 V4.1 的 528/288 字节 cache。gfx936 没有 LightOp paged FP4 metadata，示例 YAML 将 `HCU_LIGHTOP_OPS` 设为 0。

## 已执行验证

本仓示例入口在 8 卡上完成加载和生成。`--prompt '1+1=' --max-new-tokens 8` 输出为 `2` 换行后再写 `2+2=4`。L0 通过。

## 未执行

DSpark、Graph、Vision、长文本、精度对照、性能，以及把参考 GEMM 换成 adapter W4A8 kernel。
