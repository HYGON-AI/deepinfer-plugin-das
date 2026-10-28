# 历史实现与验证说明

以下保留冻结 v47 快照中原有 README，包含更早阶段的候选说明。当前使用方式以[仓库 README](../../README.md)和[安装手册](../installation.md)为准；这里的“当前”“待验证”均指原记录阶段。

---

# DeepInfer HCU channel-FP8 plugin

This independent plugin directly loads the serialized channel-FP8 checkpoint
used by the SGLang reference, for example
`/models/DeepSeek-V4.1-Flash-Channel-FP8`. Upstream DeepInfer and checkpoint files
are unchanged. HCU platform bridges remain in `hcu-deepinfer-adapter`.

## Current combined candidate

Use `ChannelFP8Config.sglang_aligned().to_dict()` as the worker context for
this one model plugin. This selects normal prefill, masked low-latency decode,
FP32 Indexer logits, BF16 attention boundaries, native SGLang SWA/compressed
KV writers and shared activation, and full target mHC boundaries. Passing
`enable_dspark=True` additionally selects the draft policy; draft acceptance
is separate from target acceptance.

The combined model is under validation. Earlier individual replay results and
v24/v25 scores below describe their frozen configurations, not this combined
version. Numerical acceptance comes before the separate prefill/decode
performance captures. Upstream DeepInfer remains unchanged.

Full mHC also requires the validated AITER runtime build. On the current
DTK2610/Python3.12 deployment, set `AITER_JIT_DIR` to the prepared code-object-v5
directory and `AITER_CODE_OBJECT_VERSION=5` before Python starts. The run manifest
pins that module's SHA256; plugin reports include the actual loaded module path
and hash. The known incompatible installed module is rejected at startup because
its post kernel leaves the output unwritten. Selecting the correct build does
not by itself qualify combined model accuracy.

## Loading contract

- The configuration must declare serialized per-channel FP8 with dynamic
  activations. Original block-FP8/MXFP4 checkpoints are rejected before loading.
- FP8 weight bytes and FP32 channel scales are copied directly. Wv retains its
  stored BF16 values; router/head and other stored BF16/FP32 parameters retain
  their dtypes. Engram uses the upstream row reader and ENP partitioning.
- Runtime preparation only concatenates projections, selects EP-local experts,
  permutes Q/Wv layouts and packs vendor expert layouts. It never dequantizes
  and requantizes checkpoint weights.
- The loader validates actual shard headers and resolves stale scale names in
  memory. It never rewrites the checkpoint index. Every ordinary/local-expert
  weight and scale copy is checked byte-for-byte during loading.
- Missing channel metadata raises an error. There is no legacy loading fallback,
  conversion module or `convert_linear`/`convert_moe` switch.

`hcu_quant_plugin.bootstrap.register_worker_hook()` must run before importing
the engine. `HCU_QUANT_CONTEXT` selects numerical backends and propagates them
to workers. `HCU_QUANT_LOADER_SHA256` pins the upstream loader;
`HCU_QUANT_REPORT` is a per-process report path containing `{pid}`. Repeated
installation rejects conflicting policies. The model path is supplied to
DeepInfer's LLM entry point.

Example context for the eight-card masked-decode/DSpark candidate:

```json
{
  "linear_backend": "deepgemm",
  "moe_backend": "deepgemm",
  "decode_backend": "masked_ll",
  "decode_max_tokens": 48,
  "enable_dspark": true,
  "indexer_logits_dtype": "fp32"
}
```

## Numerical backends and limits

Linear/MoE backends are explicitly selectable between `triton` and `deepgemm`.
Native grouped FP8 uses the pinned c9ec7b8 Pair32/WASP build. Vendor packing
occurs once at loading. EPLB rearrangement remains disabled until channel
weight/scale migration is qualified; loading refreshes EPLB storage references.
Unused PyTorch allocator blocks are released before external DeepEP allocation.

The masked path uses BF16 normalized activations, DeepEP per-token FP8 dispatch,
masked grouped GEMM, and a single routing-weight application at combine. The
DSpark candidate retains the upstream three-layer, five-proposal draft and
uses the shared target communication allocation. Configuration checks enforce
the pinned supported layouts.

Activation quantization during inference is separate from checkpoint loading.
The native backend retains its explicit BF16/per-token and block32-to-per-token
activation policies. This change removes weight conversion, not activation
quantization. Indexer logits/candidate maxima default to FP32; the upstream
Indexer Q/K and index-cache representation remain separate policies.

Local experimental mHC and raw-BF16 activation alignment options remain
candidates. Their presence does not establish whole-model accuracy. Source
hashes identify the numerical providers actually used in each frozen run.

`dense_input_policy=attention_bf16` (requires `linear_backend=deepgemm`)
disables the existing block32 activation producers at the attention input
norm, Q-A norm and Wv output. The three corresponding Dense Linear inputs
must be BF16; a runtime metadata assertion rejects a packed tuple or another
dtype. Per-module shape/count records include Python calls and Graph capture,
but do not count Graph replays. Shared and routed experts retain their
separate existing contracts. This policy does not remove the earlier
attention-context quantization in `attention_backend=existing`.

On 2026-10-27, the actual SGLang bdb08e8 `scaled_fp8_quant` HCU entry point
and the DeepInfer LightOp raw-BF16 provider produced identical FP8 bytes and
FP32 scales on 110 inputs (80 captured boundaries and 30 synthetic cases).
The old software raw path matched 32/110; the Triton control matched 46/110;
block32-to-token requantization matched 0/80 captured boundaries, with a worst
dequantized relative L2 difference of 0.04801. Triton is a control here, not
the deployed compressed-tensors Dense reference. Whole-model qualification
is separate from this finite quantization comparison.

## Validation and records

On 2026-10-26, the frozen direct-loading run completed eight-rank CP8/EP8
prefill and DP8/EP8 decode. Each rank verified 9,360 weight/scale copies, reported zero requantized
weights, and bound 305 runtime modules. The eight first-token outputs matched
the prior path on identical recorded inputs. This is a loading-path equivalence
check, not full-model accuracy acceptance. Both merged eight-card profiles
contain actual GPU kernels, CPU operations and Python call events.

Reports contain `checkpoint_loading`, `bound`, source hashes, layout metadata
and allocator measurements. The deleted conversion sources, prior README and
failed-run evidence are retained only as historical evidence in the adapter's
`docs/evidence/2026-10-24-prof-dspark/direct-channel-loading-20261026/` directory.
They are not part of the active plugin or imported by its runtime.

## New SGLang operator alignment (2026-10-26, candidate)

`mhc_backend=sglang` extends the explicit target `mega_mhc` provider with
AITER post, the pinned SGLang combine kernel, and LightOp BF16 RMSNorm,
in addition to compensated TF32/BF16x3 statistics and Sinkhorn. The default
remains `existing`; draft statistics and non-mega boundaries are outside this
binding. Upstream model code is unchanged.

Against SGLang `7b91060a` in the 1041-dpskv4 image, captured real inputs at
1, 6, 36 and 4096 rows, each replayed before and after input changes, produced
bitwise-identical residual, pre/post/comb coefficients and normalized BF16
output in both environments. Graph and eager outputs matched exactly. The
DeepInfer environment used its isolated AITER code-object-v5 build; an older
unsuitable AITER binary is not qualified by these results.

This qualifies the replayed target mHC boundary only. Remaining attention,
Indexer/layout and other operator differences require further integration;
new whole-model profiles and accuracy results have not been produced for
this candidate. Prefill CP8/EP8 normal and decode DP8/EP8 low-latency masked
with CUDA Graph will be captured separately, each combining all eight ranks
and retaining CPU/Python stacks. Whole-model accuracy follows those profiles.

## Shared-expert candidate (2026-10-27)

`shared_input_policy=sglang_bf16` requires native Dense FP8. It preserves the
original routed-expert input pair while attaching its existing BF16 sibling
for the shared gate/up Linear. Shared SwiGLU emits BF16, then the shared down
Linear uses LightOp per-token quantization. Routed transport/activation/weight
placement are unchanged. Only the qualified non-MegaMoE clamp=10 model path
is accepted. This is opt-in; model qualification is recorded independently.

Five M sizes (1, 6, 36, 256, 4096), K=2304 and two changed inputs each matched
SGLang's native shared BF16 activation, FP8 bytes and scales exactly, including
Graph replay. The current multi-launch provider is slower than the SGLang
fused implementation in these finite measurements; performance is pending.

## Combined integration (2026-10-27, v32 accuracy qualified)

All work remains in this single model plugin. `prefill_backend=sglang` binds
raw BF16 inputs to per-token FP8 normal dispatch, native scatter, Pair32
GEMM1, fused SwiGLU/FP8, GEMM2 and weighted gather, followed by normal combine.
It requires native FP8, BF16 shared inputs and masked decode. Combined
attention/KV/mHC integration passed the frozen 112-question suite plus 16
repeats on both CP8/EP8 and DP8/EP8 with Graph: 109/112 correct, matching the
SGLang reference on all 112 extracted answers. Complete generated token
sequences match on 72/112 and 74/112 respectively; this does not establish
full logit or arbitrary-workload equivalence. Historical snapshots are
evidence, not additional plugins or accepted releases.

The qualified v28 movement changes include owned Engram byte lookup/MAX
reduce-scatter, fused FP32 candidate-block maxima, fused SWA unpack/index
mask and paired selected-page packing. Against frozen v27, measured prefill
latency decreased 2.67% and decode step latency decreased 10.61% on the
recorded 32K prefill / 64K decode workloads, without the profiler enabled.

V32 uses a uniform native page64 sparse Indexer path, keeping candidate
block8/block16 granularity separate. Active request ranges bound cache
packing, request-relative lengths preserve padded-candidate semantics, and
row pairs stay within each request. There is no input-size switch back to
the old layout. Four replay cases, including cold scales and candidate
padding, matched FP32 logits bitwise and top-k512 exactly. CP8 attempt23 and
DP8 attempt24 passed full-model acceptance; separate final performance
captures are in progress. Cancelled v30 and failed v31 are not accepted.
