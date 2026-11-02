# 2026-11-01 Vision policy candidate

The explicit `vision_policy="sglang_bf16"` option reproduces the pinned SGLang
DeepSeek-V4.1 vision arithmetic on HCU. The default stays `existing`.
This is a model policy in the plugin; the framework-free noncausal varlen
attention provider belongs to the shared adapter.

## Binding contract

Install after the adapter and before model construction. `integrations.vision_policy`
checks complete ViT and projector source hashes, then registers replacements
through the adapter ownership API. The scope is the vision module's private
linear/norm/SwiGLU/rotary aliases and the two vision constructors. The first
projector linear keeps the original weight and bias parameters and state-dict
names. No text-layer symbol or checkpoint value changes. Restart with `existing`
to restore the original policy; select adapter attention `torch` for the baseline.

The policy uses Torch BF16 GEMMs, separately rounded BF16 SiLU and multiply,
BF16 residual materialization before FP32 RMSNorm, CPU FP32 2D RoPE tables,
separate FP32 rotary multiply/add, and the SGLang first-projector input strides.
These are numerical alignment choices, not evidence that every original
floating-point difference is a correctness bug.

## Component evidence

Frozen candidate: adapter-v80 plus plugin-v80, based on the qualified text
adapter-v78/plugin-v79. Six inputs cover four synthetic geometries and two
upstream photographs. All ten single-image, packed-image and reversed-order
variants have exactly equal final projected features versus actual pinned
SGLang classes. Repeats are exact. Two actual encoder Graph captures replay
changed pixel data exactly against eager output and produce changed features.

The first synthetic image improved from approximately 265.7 ms to 33.45 ms
including GPU RGB normalization/patchification. Matched core timings exclude
those input operations and CPU decode/resize/upload. The frozen standalone
boundary captures locate the final difference at projector GEMM input strides:
identical values but different layouts; matching the layout produces exact
features. Instrumented diagnostic timings are excluded from performance claims.

Evidence lives in the external task artifacts `v80-candidate-manifest.json`,
`v80-component-audit.json`, `aligned-first-block-comparison-corrected.json`,
`aligned-stages-comparison.json`, `aligned-projector-comparison.json` and
`v80-runtime-source-audit.json`. An early comparison script read the old boundary
file and is explicitly invalidated in `aligned-comparison-invalid.json`.

## Image-text smoke and scope

The DP8/EP8 paired suite completes two rounds of eight image questions and four
text controls, replicated eight times: DeepInfer and SGLang each score 192/192.
All twelve complete token sequences are identical across runtimes, ranks and
rounds; expanded prompt lengths match. The full-model reports confirm seven
owned vision bindings on each rank. All GPUs are released after completion.
The initial attempt failed at request encoding before generation and is retained;
formal image content blocks fixed the task script without changing the candidate.

Evidence: `v80-image-text-audit.json` and `v80-full-model-bindings-audit.json`.
This initial small suite did not establish broad OCR/VQA accuracy, CP image routing or
distributed encoder/P-D behavior. The candidate remains opt-in. No new unit tests were added; repository
L0/AST checks and `git diff --check` pass. No commit, push or PR was made.

## Extended image-text diagnostic

The same frozen candidate was then run on CP8/EP8: the initial twelve questions
pass 24/24 across two rounds with complete tokens and expanded lengths matching
the DP/SGLang smoke. The extended suite adds sixteen controlled questions over
receipt/table OCR, chart arithmetic, shape counting, Chinese text, rotation and
multi-image ordering. It is a reproducible diagnostic, not a broad VQA benchmark.
Answer allowlists were fixed before the extended results; final audit uses exact
normalized answers rather than the runner's substring score.

Across 28 questions and two rounds, DeepInfer DP8/EP8 and SGLang DP8/EP8 each
pass 448/448, including eight replicas; DeepInfer CP8/EP8 passes 56/56. Every
complete token sequence and expanded prompt length agrees across the three
paths. SGLang reports zero retractions. Input token IDs and source image hashes
agree between the DeepInfer layouts. Evidence: `v80-cp-smoke-audit.json` and
`v80-extended-image-text-audit.json` in `deepinfer-vision-alignment-20261101`.
CP image routing is qualified for these inputs; broad OCR/VQA, distributed
encoder/P-D and unsupported attention fallback variants remain unqualified.

## Visual input with varlen DSpark and EPLB

The same 28 questions were run with varlen enabled, eight extra experts and
EPLB interval/window both 16. This deliberately frequent rearrangement is a
diagnostic configuration, distinct from the text matrix's interval 256.
The first DP launch used window 64 with interval 16 and was correctly rejected
by the upstream constructor; the failed launch is preserved. Only the task
runner was corrected, with a CPU pre-launch constraint check.

DP passes 448/448 semantic answers and CP 56/56, with matching expanded lengths.
Each DP rank records six main/draft rearrangement calls, six static-map refreshes,
mixed query lengths and 49 main plus 49 draft generation-only Graph replays.
The CP driver records six rearrangements/refreshes and 50 replays of each kind.
Draft acceptance is 256/823 for DP and 32/102 for CP; these short-answer counts
are not comparable to the longer text acceptance suite.

Strict complete-token equality does not pass: DP matches 446/448 and CP 55/56.
All three differences are first-round `same_rotated` responses with lowercase
`yes` instead of `Yes` at the first output token; each then emits EOS and has
zero proposed draft tokens. These are semantically correct but remain explicit
token forks. Evidence: `v80-combined-image-text-audit.json`; the strict gate is
retained as failed rather than treating answer equivalence as token identity.

Five separate instrumented DP controls each complete 448/448 semantic answers.
Off and varlen-only retain 448/448 complete tokens and identical target logits
(`Yes=41.25`, `yes=41.0`). EPLB-only and the combination retain 444/448 complete
tokens; their target logits can reverse the ordering, consistent with emitted
tokens (including one tied maximum). Eight extra experts with rearrangement
disabled retain 448/448 complete tokens, but already change target logits across
ranks. Thus initial expert placement changes the numerical path even before
shuffle; rearrangement itself is not proven to explain all logit differences.
The first divergent operator and post-shuffle weight/map integrity still need
targeted evidence. These captures add synchronization and are excluded from
performance claims. See `v80-first-token-logit-controls.json`.

## First divergent boundary and reduction reconstruction

A subsequent fixed single-request diagnostic locates the first changed boundary
at layer 0 routed MoE output. All eight ranks have identical vision features,
layer input, logical expert IDs, route weights and shared-expert output before
that boundary. This holds when comparing zero and eight extra experts; physical
expert IDs differ by design. The baseline's 284 captured boundary digests also
agree across all ranks.

Detailed layer-0 captures compare zero-extra, eight-extra without shuffle and
eight-extra after two actual main-model shuffles (plus two draft shuffles).
All 384 logical experts' gate/down weights and scales have identical byte hashes,
including duplicate physical copies. Logical-to-physical assignments resolve to
the requested logical experts. For the post-shuffle comparison, all eight source
ranks and eight destinations are checked: the 28,631,040 down-GEMM elements per
source rank are exactly equal to baseline.

The first difference is the hierarchical reduction. Each destination accumulates
its assigned expert contributions with FP32 FMA, stores a BF16 partial sum, and
DeepEP combines those partials. Changing expert placement changes the grouping
before that BF16 rounding. CPU reconstruction of the FMA steps and the subsequent
partial-sum combine exactly reproduces every captured partial and final layer-0
output, before and after shuffle. Summing the same expert contributions with one
final BF16 rounding instead yields identical outputs across layouts. The pinned
SGLang normal path also stores BF16 gather output before DeepEP combine; it does
not promise layout-invariant rounding.

Evidence: `v80-boundary-digest-audit.json`, `v80-core-cpu-reconstruction-fma.json`,
`v80-core-eplb-all-ranks-reconstruction.json`, and `v80-sg-gather-contract.json` in
the task archive. This resolves the first differing operator in this controlled
case and verifies its layer-0 post-shuffle weight/map integrity. It does not prove
every later layer or every original end-to-end fork has only this cause. The
original token-identity failures remain recorded. No runtime policy or vendor
implementation was changed to force token equality.

## Whole-forward causal intervention

The single-request diagnosis was extended to all 40 routed layers. After four
actual main/draft rearrangement calls, the same physical mappings were held fixed
for native and intervention passes. Native logits differ on all eight ranks;
rank 5 emits `yes` with scores `Yes=42.5`, `yes=42.75`, versus baseline `Yes`
with scores `41.25` and `41.0`.

Replacing only each layer's routed output with its frozen baseline value restores
244 checked boundaries per rank: inputs, logical expert IDs, route weights,
returned routed values, shared output and full layer output. All 129,280 final
logits are bitwise equal to baseline on all eight ranks, and every output returns
to `[10240, 1]` (`Yes` and EOS). No logits or sampled tokens are overridden.
This establishes the routed branch as sufficient for the controlled final fork,
connecting the previously reconstructed first-boundary reduction difference to
the whole forward path. It is a diagnostic intervention, not a runtime fix or a
new default, and does not establish all-layer FMA reconstruction for every suite
request.

Evidence: `v80-chain-intervention-audit.json`. The first intervention attempt
failed at its explicit CPU-to-GPU diagnostic copy under the synchronization guard;
it is preserved in `di-v80-chain-intervene`. The retry uses the existing
`allow_cuda_sync` context only around that diagnostic copy and retains the
unchanged candidate. The successful run is `di-v80-chain-intervene-resume1`.

## All-layer expert integrity after rearrangement

The subsequent `di-v80-weight-integrity` run checks every registered EPLB weight
and scale in all 40 main-model layers and all three draft layers, on eight ranks.
Before and after four actual main/draft rearrangement calls per rank, all 62,976
logical tensors have identical byte hashes. Each phase covers 64,352 physical
tensors, including 1,376 duplicate copies, and hashes 569,971,326,976 bytes.
All replicas match their logical expert, and physical storage pointers remain
stable. The physical-to-logical maps change at 15,631 main-model slots and 407
draft slots; the audit checks their consistency across ranks and against every
recorded physical slot. All 224 image-text answers are semantically correct and
end with EOS. Evidence: `v80-full-expert-integrity-audit.json` in the task archive.

This extends weight integrity beyond the earlier layer-0 check. Together with
the whole-forward intervention, it closes the controlled vision diagnosis without
changing the runtime candidate. The original token-identity failures remain valid;
neither this result nor the intervention proves an exclusive cause for every
later fork in the general text suite. Broad OCR/VQA, distributed vision encoder
and P/D, and untested attention fallbacks remain outside the qualified scope.
