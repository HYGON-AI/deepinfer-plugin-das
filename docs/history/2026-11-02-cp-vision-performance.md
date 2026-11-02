# CP EPLB and vision performance follow-up

The baseline is the frozen adapter-v80/plugin-v80 combination on the existing
DeepSeek-V4.1 channel-FP8 environment. Evidence is under the task archive
`deepinfer-perf-20261102`; old v79/v80 results remain unchanged.

## Vision

The pinned SGLang vision implementation uses native Torch RMSNorm, explicit
FP32 rotary arithmetic and Torch SwiGLU, alongside its attention backend.
The plugin adds an explicit fused RoPE provider through the existing, source-pinned
vision policy installation. The framework-independent implementation is in
`kernels/vision_policy_triton.py`; `integrations/vision_policy.py` owns the alias
binding and rejects changing providers after installation. Adapter attention
selection remains separate.

The fusion preserves the two FP32 products before each sum/subtraction and
the final BF16 cast. It does not change GEMMs, attention, normalization, residual
addition or projector layout. A trial SwiGLU fusion had inconsistent marginal
benefit and was not selected for the runtime candidate.

Randomized within-process measurements used the same real weights, GPU patch
inputs, warmup and twelve samples per mode. All six single images and three
packed/order variants produced exactly the same features as the saved SGLang
reference. Single-image core latency fell 14.8%–22.5%; packed cases fell
14.2%–18.6%. A separate current SGLang run puts the fused core 12.4%–18.9%
below SGLang latency. The cross-runtime comparison is chronological, not a
randomized service-throughput experiment, and excludes CPU decode/resize/upload.

Evidence: `vision-performance-summary.json`, `di-vision/di-baseline-result.json`
and `sg-vision/sg-baseline-result.json`. The isolated plugin-v81 runtime provider
also passes all nine feature comparisons, three real packed-image changed-input
Graph captures, and separate Q-only/QK changed-input captures. The provider
source hash matches the local candidate; switching an installed policy is
rejected. See `di-vision-integrated/di-baseline-result.json`.

For the landscape profile, the kernel count drops from 1,595 to 987, while the
32 attention calls remain unchanged. Summed profiled GPU time drops from
32.885 to 25.334 ms. These one-forward traces explain the kernel-launch and
memory-traffic reduction; unprofiled samples remain the performance evidence.

## CP EPLB investigation

The old 12.5% figure compares DeepInfer CP EPLB-only against DeepInfer off.
It does not establish that SGLang EPLB is faster: the archived SGLang EPLB
attempts failed at initialization, before any timed generation. The retry uses
`deepep_mode='auto'`, whereas the pinned `_SinglePassGatherer.init_new` handles
`normal` and `low_latency` and raises `NotImplementedError` for that auto path.
A future SGLang performance pair must use the same supported communication
mode on both sides; the failed DP8 reference is not a CP performance result.

A fresh driver CPU profile separates dispatch/waits, dynamic kernel setup,
collection and expert-rearrangement costs. The existing P2P shuffle reads each
layer's GPU mapping with `tolist()`, introducing repeated synchronization.
A candidate stages both complete mappings to CPU before invoking the unchanged
shuffle implementation. It is exposed by the explicit `eplb_stage_maps` flag,
through `integrations/eplb_transfer.py` and `kernels/eplb_transfer_emu.py`.
The integration pins the shuffle source, retains the effective original
function and registers its package-level alias before model construction.
The existing post-shuffle static mapping refresh remains in place.

The same old/new mappings and real weights were shuffled in alternating order,
restoring the original placement between trials. Excluding the first sample
of each mode, median maximum-rank shuffle latency is 1.38284 → 1.13939 seconds
for the 40-layer main model (17.6% lower), and 44.629 → 40.947 ms for the
three-layer draft (8.2% lower). All eight ranks pass exact byte comparison of
the native and staged results, round-trip restoration and pointer stability.
Each full main/draft digest phase covers 569,971,326,976 bytes. Digests run
outside timing. See `eplb-shuffle-summary.json` and `cp-eplb-candidate/shuffle-*`.

The first four-round task diagnostic retains 109/112 original correct answers.
The integrated v81 off/on runs each use a complete 128-question warmup followed
by three formal rounds. The median is 45.266 seconds off versus 51.610 seconds
on (+14.0%), so staging alone does not resolve the end-to-end regression.
Off preserves all 128 reference answers and full token sequences in every
round. On scores 109/112, 108/112 and 109/112 in the formal rounds: one round
changes `gsm8k-test-584` from the correct 2.00 to 1.00. A separate 5 versus
5.00 difference remains correct. These outcomes are retained in
`v81-performance-audit.json`; this is not an all-answers-match qualification.

Driver-side Triton instrumentation finds new length specializations even after
the complete warmup. The v82 candidate keeps only row counts and mask limits
runtime-only in gather, valid-index filtering and main/indexer KV reads/writes.
Layout widths, strides, page geometry and arithmetic are unchanged. The shared
gather change belongs to the task's adapter worktree; model-specific KV changes
remain in this plugin. No new configuration or catalog promotion is introduced.

The six affected kernels pass 25 byte-exact comparisons against the frozen
implementations, including changed-input Graph replay, odd lengths and padded
gather rows. After warming one layout, 64 new gather lengths produce 64 JIT
misses in the original and zero in the candidate. This is a specialization
diagnostic, not a GPU-throughput speedup claim. See `dynamic-lengths/result.json`.
The v82 on run still has 7.038, 4.740 and 2.036 seconds of valid-index JIT setup
in its three formal rounds. Its `LIMIT` is a logical KV length that varies per
prefill, not fixed cache capacity. The queued v82 off run was deliberately
superseded before dispatch. V83 makes both `N` and `LIMIT` runtime-only and adds
explicit zero, one, odd and larger upper-bound comparisons. V82 remains a
diagnostic, not a completed paired qualification. The final v83 off/on result
follows below; all earlier diagnostic evidence is retained.

## Final v83 measurements

Both groups use the same adapter-v83/plugin-v83 sources and CPU observation
hooks, full128 warmup and three formal rounds, CP8/EP8 and fixed-five DSpark.
Variable verification is off. The off configuration has zero redundant experts
and rearrangement interval zero; on has eight redundant experts, interval 256
and a 64-step count window, matching the earlier feature comparison. Thus this
compares the full EPLB feature configuration, not only a timing hook at fixed
placement. Runs are chronological and adaptive output trajectories differ.

| EPLB | Formal round | Seconds | Original score | Exact extracted answers vs reference | Output tokens | Main/draft rearrangements | Rearrangement seconds |
|---|---|---|---|---|---|---|---|
| off | 1 | 44.280 | 109/112 | 128/128 | 7494 | 0 | 0.000 |
| off | 2 | 44.167 | 109/112 | 128/128 | 7494 | 0 | 0.000 |
| off | 3 | 44.157 | 109/112 | 128/128 | 7501 | 0 | 0.000 |
| on | 1 | 45.431 | 109/112 | 128/128 | 7350 | 4 | 2.260 |
| on | 2 | 42.929 | 109/112 | 128/128 | 7334 | 2 | 1.108 |
| on | 3 | 43.654 | 109/112 | 125/128 | 7404 | 2 | 1.089 |

Median latency is **44.167 s off versus
43.654 s on (-1.16%)**.
The earlier v81 pair was +14.01%. This is a result for this complete suite,
not a universal serving-throughput estimate or proof of zero EPLB cost.
The on group also generates about 1.2%–2.1% fewer tokens per formal round.
The roughly one-percent median lead is best read as near parity, not proof
that enabling EPLB accelerates an identical token trajectory. The previous
large regression is not reproduced in this run.
The six edited kernels have **0 off / 0 on** new driver JIT
specializations across the three formal rounds. Other kernel setup and actual
collection/rearrangement costs remain.

The final 30-case numerical diagnostic includes exact eager and changed-input
Graph comparisons and zero new gather/valid-index specializations when varying
64 lengths or upper bounds after layout warmup. All eight worker cache addresses
remain stable; the on group records actual calls through the staged P2P provider.
Source manifests from both runs match the candidate and local worktrees.
Full-token identity is not claimed. The audit reports whether original scores
regress separately from exact extracted-string differences (for example 5/5.00).
The on group's third formal round has two equivalent numeric formats and an
accepted alternative value in the schema-constrained `structured-7-repeat`.
These explain its 125/128 exact extracted-string matches; they are not full
answer or token equality. Off has 127/128 complete token sequences matching
the historical reference, with unchanged final answers.
Final original-score regression observed: **false**.

Evidence: `v83-performance-audit.json`, `cp-final-off/`, `cp-final-eplb/`,
`dynamic-lengths-v83/result.json` and `v83-runtime-manifest.json` in the task
archive. The unchanged fused vision kernel retains its separately completed
real-weight and Graph qualification above. Combined broad image-text workloads
with frequent EPLB are not newly qualified by these separate core/text runs.
