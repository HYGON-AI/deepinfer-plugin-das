# 配置字段与归属

本文对应当前 `hcu_quant_plugin/config.py`。配置是进程级策略；修改后启动新进程。

## 推荐的已记录策略

```python
from hcu_quant_plugin.config import ChannelFP8Config
policy = ChannelFP8Config.sglang_aligned(enable_dspark=False).to_dict()
```

`ChannelFP8Config()` 的保守默认与 `sglang_aligned()` 不同；不能只传空 JSON 就认为启用了已验收的组合。

| 字段 | 构造器默认 | sglang_aligned(enable_dspark=False) |
|---|---|---|
| linear_backend / moe_backend | triton / triton | deepgemm / deepgemm |
| decode_backend | contiguous | masked_ll |
| prefill_backend | existing | sglang |
| decode_max_tokens | 32 | 48 |
| indexer_logits_dtype | fp32 | fp32 |
| attention_backend | existing | sglang_bf16 |
| dense_input_policy | existing | attention_bf16 |
| shared_input_policy | existing | sglang_bf16 |
| mhc_backend | existing | sglang |
| enable_dspark | False | False |
| draft_decode_backend | masked_ll | masked_ll（NEXTN0 不执行） |
| mhc_draft_backend | existing | existing |
| packed_decode_inputs | False | True |
| scale_routed_output | False | True |
| compressor_bf16_rounding | False | True |
| expert_dispatch_policy | deepinfer | sglang_static |
| vision_policy | existing | existing |
| eplb_stage_maps | False | False |
| megamoe_max_tokens | 8192 | 8192，仅在 MegaMoE 路径使用 |

配置解析拒绝未知字段；`decode_max_tokens` 为1–128整数。SGLang prefill 需要配套的 BF16 输入、shared expert 和 FP8 实现；DeepEP 配置使用 masked decode，MegaMoE 配置使用独立 target/draft decode；完整 SGLang mHC 需要 BF16 attention 输入和 SGLang prefill。精确条件以 `__post_init__` 为准。`decode_max_tokens=48` 不是 Graph batch6 的配置，也不替代上游 batch/并行参数。

## 参数所有者

| 参数 | 所有者与作用 |
|---|---|
| HCU_QUANT_CONTEXT | plugin；JSON 策略，供 Channel-FP8 worker import hook 读取 |
| HCU_INT4_CONTEXT | plugin；设为 `1` 时启用 Channel-INT4 worker hook，不能与 `HCU_QUANT_CONTEXT` 同时设置 |
| HCU_QUANT_REPORT | plugin；必须设置，建议含 `{pid}`，父目录预先创建 |
| HCU_CONFIG / HCU_WORKER_CONTEXT / HCU_ADAPTER_DUMP | adapter；安装选项、子进程上下文、基线绑定报告 |
| HCU_LIGHTOP_OPS / HCU_NATIVE_FLASHMLA | adapter；v47 组合使用1，必须在安装前配置；adapter 当前默认0 |
| DEEPINFER_USE_NEXTN_DECODE | upstream；target-only为0，v53 DSpark固定5 |
| DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE / KEEP_TOKENS | upstream；v47 使用 compact / 128 |
| DEEPINFER_PREFILL_STORE_EXTRA_STATE | upstream；v47 使用1 |
| AITER_JIT_DIR / AITER_CODE_OBJECT_VERSION | vendor；合格 mHC 构建路径与版本5 |

`HCU_*` 的共同前缀不意味着配置已汇入一个注册表。plugin 目前直接读取自己的环境参数，adapter 配置文件不解析 `ChannelFP8Config`。

## 支持范围

原生缓存和 bounded replay 支持 Base 与固定提议数的 DSpark。Base 使用 `DEEPINFER_USE_NEXTN_DECODE=0`，DSpark 的插件配置如下。

```python
policy = ChannelFP8Config.sglang_aligned(enable_dspark=True).to_dict()
```

该工厂启用 draft masked low-latency 与 SGLang draft mHC。固定提议数和 Graph 参数见[示例配置](../examples/deepinfer/deepseek-v4.1-flash-channel-fp8/cp8-ep8/hcu_adapter.yaml)。全 greedy 且无 force_topk 的请求使用 argmax 与相等验证。随机采样保留原采样实现及 Graph。


## 新增配置与状态生命周期

`packed_decode_inputs` 在模型构建前安装，将 ZOS decode 的 CPU 元数据按字节对齐装入一个 pinned 缓冲区，一次异步上传后用视图分发；GPU 上的长度修正和 Graph 输入缓冲区仍由原路径维护。设为 False 保留原逐张量上传。该开关不改变 token、缓存地址或采样策略；v56 已通过 CP/DP 整模型与独立性能回归，具体范围见历史记录。

新增参数注明所有者、类型、默认、取值范围、显式覆盖顺序、生效阶段、依赖和关闭行为。插件解析后的进程策略与资源、stream、buffer、每次请求/forward 的状态分开，不能用模块全局变量跨请求复用临时状态。

显式用户值不能被另一仓悄悄覆盖；冲突定位按原始值、解析值、最终值和实际路径检查。真实硬件、编译器与 vendor 能力独立核对，不能仅凭框架暴露的 CUDA 标识推断 HIP 环境能力。具体实现与范围见[开发指南](plugins.md)。

## 本地路径

使用 `PLUGIN`、`ADAPTER`、`OFFICIAL`、`MODEL`、`ARTIFACTS` 作为文档中的 shell 变量，填写运行环境内的真实位置。这些不是插件自动识别的新环境接口。个人路径可保存在 ignored `.env`，仅显式加载自己维护的可信文件。不得将模型、凭据或用户原始请求提交到仓库。

## adapter 配置迁移

使用 `HCU_ADAPTER_HOST=deepinfer`，平台语义使用公共 `HCU_PLATFORM_SEMANTICS=cuda`。原独立 adapter 的 `runtime` 配置移至 `hosts.deepinfer`。plugin 模型策略和变量名称不变；完整启动顺序见 [安装](installation.md)。

`scale_routed_output` 仅用于组合 SGLang MoE 策略。在模型准备时保存每层 routed scaling factor，gate 使用单位缩放；normal prefill 与 masked decode 都在 DeepEP combine 后应用缩放，有共享专家时通过 `shared.add_(routed, alpha=scale)` 完成。该顺序影响 BF16 舍入，不能用先缩放 gate 权重等价替换。构造器默认 False 保留原位置，sglang_aligned 工厂启用；target 与 DSpark draft 一同处理，模型准备之后不支持热切换。该顺序已纳入v65及v67组合回归，具体同前缀数值证据见历史记录。

`compressor_bf16_rounding`（默认false，组合策略启用）对齐固定HCU SGLang的C2投影：BF16输入/权重的GEMM先产生BF16结果，再暴露FP32张量供压缩使用。仅选中C2的current/shared-hidden投影；不修改路由器、mHC或其他FP32输出。加载后、Graph捕获前绑定，关闭时保留既有投影。对应参考为bdb08e8的`linear_bf16_fp32._linear_bf16_fp32_cublas`；其他参考后端需重新核验。已通过整模型回归。[验收记录](history/2026-10-28-input-acceptance.md)

`attention_backend=sglang_bf16` 的C1/C2 prefill按固定SGLang参考排列索引：压缩项有效扫描前缀在前，随后是有效滑窗项，尾部补-1至128对齐，并传递每个query的扫描长度。保留DeepInfer工作区物理地址，仅用单个Triton算子组合索引与长度；纯SWA及未启用的路径保留原实现。改变的是FlashMLA归约顺序，不能只比较选中位置的集合；该路径已纳入v65及v67整模型回归。

Native channel-FP8 GEMM 只接收 BF16/FP32 activation，拒绝 packed tuple；native backend 必须使用完整的 BF16 producer 组合，旧混合配置在构造时拒绝。Engram checkpoint 的 FP8/E8M0 存储保持原样，由 lookup 生产端融合查询 scale 读取和 BF16 恢复，再由 Linear 按 token 量化一次。融合恢复由plugin的 `indexed_fp8_restore_triton` 提供，不再依赖旧adapter的 `block32_dequant` 兼容实现。独立 FP32 与 Indexer/KV 格式不变。新候选的实际验收见 [阶段记录](history/2026-10-28-input-acceptance.md)。

SGLang BF16 attention 路径的主模型 SWA decode/verify 按最新 token 优先构建索引，并传实际有效长度；排序融合在索引转换内，不复制 KV。compressed extra 保持索引顺序，在同一转换 kernel 中输出有效扫描长度（空历史 clamp1），以匹配 SGLang 的调度与归约。该策略仅用于主模型，DSpark draft block-attention 保留独立索引契约。

## 新版 adapter 与功能支持

运行环境固定一份共享 adapter。版本、装配入口和历史快照见[安装说明](installation.md)。Engram FP8 权重恢复由本仓 `kernels/indexed_fp8_restore_triton.py` 提供。

DSpark 变长验证沿用上游置信度调度，EPLB 沿用上游负载统计和专家重排。plugin 在加载后及真实 shuffle 后刷新量化权重引用与静态副本映射，保持 Graph 使用的地址稳定。模型、配置、验证范围及原始结果见[迁移与功能验收记录](history/2026-10-28-upstream-features.md)。

### 启用变长 DSpark 与 EPLB

使用 `ChannelFP8Config.sglang_aligned(enable_dspark=True)`，在创建 worker 和捕获 Graph 前设置：

```bash
export DEEPINFER_USE_NEXTN_DECODE=5
export DEEPINFER_ENABLE_MTP_VARLEN=1
export DEEPINFER_EXPERT_REARRANGEMENT_STEP_INTERVAL=256
export DEEPINFER_EXPERT_COUNT_WINDOW_SIZE=64
export DEEPINFER_OVERRIDE_NUM_EXTRA_EXPERTS=8
export DEEPINFER_ENFORCE_EAGER=0
export DEEPINFER_DFLASH_ENFORCE_EAGER=0
```

这组参数启用变长验证和 EPLB，并保留主模型和草稿模型的 Graph。`sglang_aligned` 已选择 `sglang_static`，重排后刷新静态副本映射。

变长 DSpark 与 EPLB 已完成真实生成，覆盖混合长度验证、专家重排以及主模型和草稿模型的 Graph。完整 token 序列仍可能有差异，复测范围见[功能验收记录](history/2026-10-28-upstream-features.md)。

### C1/C2 缓存写入与 CP 布局

V4 KV 插件沿用 DeepInfer 的 C2 配对池化和状态环更新，C1 跳过池化。两条路径都将归一化输入转成 BF16，执行 RMSNorm、RoPE 和 FP4 往返转换，再由 LightOp 量化打包并写入原生页。C1 每页 256 个 token，C2 每页 128 个 token。[旧版融合路径的验收记录](history/2026-10-28-upstream-features.md)仅适用于当时的实现。

启用 CP 时，完整 prefill 的布局按最大压缩比选择。含 C2 时按两行一组走 adapter 的镜像分配，布局压缩比为 1 时按 token 轮转。YOCO compact 在边界按完整布局重分配，裁剪后按压缩比 1 轮转。加载报告的 `cp` 和 `compact_cp` 分别说明完整和裁剪后的布局，未启用 CP 时 `cp` 为 `disabled`。

`compressor_bf16_rounding` 同时保证 C2 的1024列投影独立于额外32列 index weights 计算，以对齐 SGLang 的实际 GEMM 形状；保持 DeepInfer 的 score/latent/index 顺序及 FP32 接口。该开关已有 `sglang_aligned` 默认，不新增环境变量。

### Greedy 采样融合

使用 `attention_backend=sglang_bf16` 的既有 greedy 采样策略时，greedy target/draft 采样优先使用三个 Triton kernel：分块归约、argmax/验证决策、完整 logprobs 直接写入。支持设备上的二维 FP32/BF16 logits、FP32 temperatures，以及行内连续、行间允许跨步的 FP32 输出；验证路径沿用既有 draft pool 与 read-row 契约。并列最大值取最小索引，保持完整词表 logprobs、选中草稿 logprob 和接受标志，不改 DSpark 拒绝规则。

不满足已声明张量元数据契约时保留原 Torch 实现；kernel 执行失败不会被静默吞掉。非 greedy 请求仍走原采样器及独立 generic draft Graph。该融合不新增环境变量或热切换入口，计算实现位于 framework-free 的 `kernels/dspark_greedy_triton.py`，路由位于 `kernels/dspark_greedy.py`，框架绑定沿用 `greedy_sampling.py`。

v73 的完整题集、变长验证、EPLB 和主/草稿 Graph 已复验。匹配的 bounded replay 关闭配置中，实际 DSpark 拒绝规则检查通过，但同前缀的 target 数值和完整生成 token 仍有差异；不能将接受率接近视为逐 token 一致。融合仍生成并保存完整词表 logprobs，不支持省略该存储的独立配置。详细数值、性能、历史失败与归因见[阶段记录](history/2026-10-28-upstream-features.md)。

### EPLB 副本选择

Normal prefill 的专家计数将实际接收长度作为运行时标量，不按该整数值生成
Triton 特化变体；调用和计数语义不变，也不增加配置项。该候选的整模型与性能
验收状态见[动态专家计数记录](history/2026-11-01-dynamic-expert-count.md)。

`expert_dispatch_policy` 默认为 `deepinfer`，保留上游按rank和token行选择副本；`sglang_aligned()` 选择 `sglang_static`，对齐固定SGLang参考在DeepEP＋EPLB下的 `static/nearest` 默认策略。逻辑top-k和权重不变；优先本GPU副本，其次能缩小候选集的同节点副本，其余源rank以seed42均衡分配到候选副本。该策略保留冗余副本，区别于诊断中固定首副本。

主模型和草稿按各自EPLB布局组构建映射，加载时准备，实际权重shuffle完成后原地刷新。映射和计数张量地址在Graph捕获后保持稳定，热路径仍使用既有融合路由kernel，不增加CPU同步。宿主连接位于 `integrations/expert_dispatch.py`，静态表计算位于 `kernels/expert_dispatch_emu.py`，通过统一绑定注册器包装实际shuffle。支持均匀、连续排列的固定节点拓扑；不实现SGLang弹性EP。配置必须与现有SGLang prefill及FP32 Indexer/router组合使用，缺少已准备的层映射时报错。

实测覆盖了专家重排后的主模型和草稿模型映射刷新，以及更换输入后的 Graph 重放。完整 token 序列仍可能有差异。[阶段记录](history/2026-10-28-upstream-features.md)

## EPLB mapping transfers

`eplb_stage_maps=True` opts into staging the complete old/new expert mappings
on CPU before the existing P2P weight shuffle. It replaces per-layer GPU-to-host
mapping reads without changing placement decisions, communication pairing,
weight storage or the post-shuffle static routing refresh. The default is false.
The shuffle source is pinned; unknown versions fail at installation. The IPC
shuffle path is unchanged. This operates inside the existing synchronous
rearrangement phase, outside Graph replay. See the
[performance follow-up](history/2026-11-02-cp-vision-performance.md) for validation
and timing scope.

The existing SGLang-aligned gather/KV/index filtering paths keep varying token
counts and valid-index limits as runtime scalars. Page geometry and strides
remain compile-time constants. This avoids a new Triton specialization for
each prefill length and does not add a configuration switch or change numerical
policy; the same performance record contains the byte and Graph checks.

## Vision numerical policy

`vision_policy="existing"` preserves the current DeepInfer vision path by default.
The explicit `"sglang_bf16"` candidate pins the DeepInfer ViT source and changes only
its private linear, norm, SwiGLU and rotary aliases, plus CPU construction of the
2D RoPE table and the first projector GEMM input layout. Text attention/norm/GEMM bindings are unchanged. Install after the
adapter and before constructing any vision model; switching policy requires a
new worker. For the paired candidate select adapter
`flash_attn.cute.interface._flash_attn_fwd=triton` separately. Image-text
generation and Graph replay with changed images passed. Broad VQA/OCR and
distributed encoder/P-D remain unqualified. Details are in the
[vision record](history/2026-11-01-vision-policy.md).
With varlen and frequent EPLB enabled together, semantic answers still pass,
but `Yes`/`yes` first-token differences remain; complete-token equality is not
qualified for that combination.
Expert placement can change BF16 partial-sum grouping before DeepEP combine.
The controlled first-layer diagnostic verifies identical logical weights and
expert GEMM outputs and exactly reconstructs the resulting layout-dependent
rounding. See the vision record for the measured scope; enabling EPLB does not
promise full-token identity with a different physical expert layout.
The controlled whole-forward intervention restores the complete baseline logits
by replacing only routed outputs. A separate all-layer audit verifies unchanged
logical expert weight/scale bytes and stable physical storage across actual
main/draft rearrangements. These diagnostics do not change the runtime policy
or establish an exclusive cause for every general-suite token difference.
Restore `existing` and the adapter `torch` provider for the baseline.

`vision_policy="sglang_bf16_fused"` retains the same numerical
policy and projector layout, and selects the plugin's fused Triton RoPE.
It uses separate FP32 products and sums, with contraction disabled, then writes
BF16 Q/K in place. Unsupported tensor layouts use the existing Torch rotary
implementation. This option is explicit; `existing` remains the default.
The implementation and measured scope are recorded in the
[performance follow-up](history/2026-11-02-cp-vision-performance.md).


## FP8 MegaMoE 与 EPLB

对齐工厂默认使用 DeepGEMM 和 DeepEP。11 月 2 日的 CP 配方显式选择独立 HCU MegaMoE，并同时启用 DSpark、视觉融合和 EPLB 映射暂存：

```python
from dataclasses import replace
from hcu_quant_plugin.config import ChannelFP8Config

policy = replace(
    ChannelFP8Config.sglang_aligned(enable_dspark=True, moe_backend="megamoe"),
    vision_policy="sglang_bf16_fused",
    eplb_stage_maps=True,
)
```

将 `policy.to_dict()` 序列化到 `HCU_QUANT_CONTEXT`。是否实际发生专家重排由 DeepInfer 的 `DEEPINFER_EXPERT_REARRANGEMENT_STEP_INTERVAL` 等字段控制。启用重排时按上面的 DSpark/EPLB 配置设置冗余专家和计数窗口。

- **计算与权重。** 主模型和草稿模型都使用 MegaMoE decode。路由专家使用 channel-FP8、按 token 量化和 pack5 权重，shared expert 单独计算，合并时应用 routed scale。EPLB 在实际权重和 scale 的存储上重排。
- **通信容量。** 单节点 EP8 使用 vendor `normal` 后端。`megamoe_max_tokens` 默认 8192，需覆盖每 rank 的 prefill 上限与 `decode_max_tokens`。decode 单独分配对称缓冲区，对齐工厂容量为 48，供预热、捕获和重放使用。`K3_USE_ASM_TAIL_REDUCE` 缺省为 0。
- **依赖。** 在目标 Python 3.12 环境运行 `python tools/megamoe_preflight.py --output preflight.json` 核对 native 模块和 provider 源码。K1/K3 必须提供 `graph_parameter_updates=True`，以便复用 scratch 时按层重放参数更新。缺失该能力时安装应报错。
- **回退。** 在新 worker 中选用原有 DeepEP 配置。当前组合的 CP/DP、Graph 重放、性能与精度待实测。[历史验证范围](history/2026-11-23-shared-adapter.md)
