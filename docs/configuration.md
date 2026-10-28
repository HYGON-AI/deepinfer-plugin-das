# 配置字段与归属

本文对应当前 `hcu_quant_plugin/config.py`。配置是进程级策略；修改后启动新进程。

## 推荐的已记录策略

```python
from hcu_quant_plugin.config import ChannelFP8Config
policy = ChannelFP8Config.sglang_aligned(enable_dspark=False).to_dict()
```

`ChannelFP8Config()` 的保守默认与 `sglang_aligned()` 不同；不能只传空 JSON 就认为启用了已验收的组合。

| 字段 | 构造器默认 | sglang_aligned(False) |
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

配置解析拒绝未知字段；`decode_max_tokens` 为1–128整数。SGLang prefill 需要 native FP8、masked decode、BF16 shared；完整 SGLang mHC 需要 BF16 attention 输入和 SGLang prefill。精确条件以 `__post_init__` 为准。`decode_max_tokens=48` 不是 Graph batch6 的配置，也不替代上游 batch/并行参数。

## 参数所有者

| 参数 | 所有者与作用 |
|---|---|
| HCU_QUANT_CONTEXT | plugin；JSON 策略，供 worker import hook 读取 |
| HCU_QUANT_REPORT | plugin；必须设置，建议含 `{pid}`，父目录预先创建 |
| HCU_QUANT_LOADER_SHA256 | plugin；必须匹配已核验的 loader 文件；不能自动给未知版本背书 |
| HCU_CONFIG / HCU_WORKER_CONTEXT / HCU_ADAPTER_DUMP | adapter；安装选项、子进程上下文、基线绑定报告 |
| HCU_LIGHTOP_OPS / HCU_NATIVE_FLASHMLA | adapter；v47 组合使用1，必须在安装前配置；adapter 当前默认0 |
| DEEPINFER_USE_NEXTN_DECODE | upstream；已验收组合为0 |
| DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE / KEEP_TOKENS | upstream；v47 使用 compact / 128 |
| DEEPINFER_PREFILL_STORE_EXTRA_STATE | upstream；v47 使用1 |
| AITER_JIT_DIR / AITER_CODE_OBJECT_VERSION | vendor；合格 mHC 构建路径与版本5 |

`HCU_*` 的共同前缀不意味着配置已汇入一个注册表。plugin 目前直接读取自己的环境参数，adapter 配置文件不解析 `ChannelFP8Config`。正确部署零手工开关是整合目标，当前仍需准备配套启动环境。

## 功能限制

`NEXTN0` 指 `DEEPINFER_USE_NEXTN_DECODE=0`：关闭 DSpark 推测解码，使用主模型常规逐 token 解码。当前 plugin 的 native-cache/bounded-replay 组合暂不支持 DSpark；这是该实现的限制，不能推广为 DeepInfer 或 SGLang 框架不支持。`bounded_replay.install()` 会拒绝非零 NEXTN，并在 compact 模式下将计算所用的 `max_backtracking_tokens` 设为 0（保留物理回滚环）。草稿、验证及接受/拒绝后的缓存状态组合还需适配和验收，不能仅删除守卫来启用。

`sglang_aligned(True)` 可构造配置，不代表其能通过安装。EPLB expert rearrangement 必须关闭。未覆盖的模型几何、权重格式、vendor ABI 或源码 pin 会报错，不应通过删守卫处理。

## 本地路径

使用 `PLUGIN`、`ADAPTER`、`OFFICIAL`、`MODEL`、`ARTIFACTS` 作为文档中的 shell 变量，填写运行环境内的真实位置。这些不是插件自动识别的新环境接口。个人路径可保存在 ignored `.env`，仅显式加载自己维护的可信文件。不得将模型、凭据或用户原始请求提交到仓库。
