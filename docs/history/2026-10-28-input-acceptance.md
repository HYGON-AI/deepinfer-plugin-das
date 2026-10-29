# 2026-10-28 输入上传与 DSpark 接受率

本轮在shared-plugin v53上继续开发，数值算子使用冻结adapter-v54的五个融合metadata出口。v55增加packed_decode_inputs，v56组合使用修复块表长度特化的adapter。官方DeepInfer 774ce244、原生扩展、FlashMLA/DeepGEMM/LightOp/AITER构建保持原样。

## 实现

模型构建前，集成层通过统一bindings替换prepare_decode_inputs_zos及已导入的同对象别名；native CPU提取签名与返回结构保持不变。kernels.packed_upload接受CPU连续张量，8字节对齐打包到pinned缓冲区，一次异步上传，按原dtype/shape返回device视图。源pinned缓冲由Torch异步拷贝生命周期管理，所有GPU视图共同持有上传分配。已有GPU seqlens不重新上传；Graph输出存储不改变。

packed_decode_inputs是进程级bool，构造器默认False，sglang_aligned工厂启用；显式False保留原逐张量上传。配置及关闭方式见配置手册。

## 验证记录

10组异步生命周期探针（N=1/3/8/48/65，各fresh/overlap），每组连续12批不同值后统一同步，全部逐元素相等；覆盖混合dtype、None、空张量。

CP8EP8与DP8EP8完整112题各109正确；16重复答案一致；提取答案与两份SGLang参考等价。Graph与随机采样回退通过。DP128条输出118条与旧v53逐token相同，其余答案等价；保留原始变化，不声称逐token一致。后续v56性能与prof归因见下方复验记录。

## 接受率

原始验证分母包括尚无真实draft的首轮slot0及部分EOS收尾。逐轮按实际pool rows区分，原始计算量完整保留；不通过改计数伪造性能提升。

同前缀anchor121的第3个draft存在实际分叉：DI的4614/53分数为35.84375/35.78125。仅替换SGLang基础logits时，53胜出；进一步仅用SG同前缀target特征、保持DI draft计算，五个token恢复与SG一致。替换为诊断干预，绝不进入生产plugin；证明该样本分歧由target特征差异传入，不等同于已消除所有数值差异。

第一轮探针的SG Graph临时缓冲被复用、DI过早替换get_logits影响绑定；两轮均明确作废并保留。修正独立观察缓冲和绑定后重新采集。feature替换首轮在内存探测compact布局中触发诊断形状检查，第二次对非真实请求保留原路径后完成。

原始命令、逐题结果、逐轮统计、诊断张量及profile在工作区`prof/deepinfer-input-acceptance-20261028`。不把诊断同步开销当服务性能。不改native调度ABI，不声称首轮/收尾空验证已经消除。

## v56 精度门禁之后的性能复验

prefill CP8EP8 global8、32768输入/1输出，三次6.418530/6.430302/6.424631秒，中位6.424631秒（v53 6.427123；SG6.514072）。decode DP8EP8 global48、65536上下文/512输出预算，三段75.075847/73.919890/73.922192ms/iteration，中位73.922192ms（v53 74.931436；SG74.789800）。有效每输出token14.784438ms（v53 14.986287；SG14.957960）。相对原版decode中位降低1.35%；只有该固定负载的证据，不扩写到所有批次/长度。

第三段旧版JIT尖峰在v56消失。三段稳态接受率均80%。prefill8条、decode48条性能输出均与v53逐token相同；与SG的对应关系沿用已核验的固定输入/输出基线。每rank、每窗口原始值见performance-comparison.json。

v56八卡40个prepare_input区间全部4 kernels、1 H2D、0 D2D。完整CPU调用栈trace分prefill/decode保存；查看版另行验证。

## 查看产物与进一步定位

工作区任务目录的profiles-v56包含完整八卡prefill/decode合并gzip、116MB完整decode JSON，以及37MB的100ms prefill查看片段。后两者已通过Perfetto实际解析，八个device与CPU/Python调用栈齐全；解析器重叠事件计数1162/3已原样记录。

同输入第0层attention输出和FFN输入逐位一致，FFN输出首现小差异，后续在第36层FFN显著放大。抽查层mHC权重逐位一致；第36层写回残差符合其子层输入。共享/路由专家边界的诊断继续进行，暂不声称接受率问题全部解决。

## v57 路由缩放顺序修复

实际调用证据：共享专家每个边界、路由IDs均逐位一致，原DI gate权重为SG的1.5倍。SG当前HCU DeepEP在combine后通过shared.add_(routed,alpha=scale)缩放；DI旧路径提前缩放gate，造成BF16中间舍入差异。模型准备保存原因子并将gate factor置1，normal和masked都在combine后使用同样alpha-add；target和draft一起处理。新增配置及回退见配置手册，不变更upstream或任何vendor。

修复后第0层FFN450560个输出、topk权重/ID和routed输出与SG逐位一致，第1层attn/ffn输入也一致。原第36层巨大放大消失；88-token badcase八卡重复真实draft接受率77.33%→92.31%，SG93.85%，对应raw68.24%→80%。位置121的五个草稿恢复与SG相同。位置133仍存在target近并列分数引起的后续差异，不能声称所有token逐位一致；完整CP/DP回归和修复后性能待齐。

## v57 回归未通过

CP8EP8 为109/112；DP8EP8 为108/112，gsm8k-test-584 新增错误（每对价格应为2.00，输出1.00）。性能门禁阻止v57采集。单badcase实际草稿接受率提升不能代替完整精度验收。分层对照证明第0、1层及第2层attention输入逐元素一致，剩余首个分歧位于第2层attention内部，正在进一步抓取。v57仍为待修复候选。

### v58 C2 projection rounding

Paired same-input layer2 projections: SGLang HCU `linear_bf16_fp32` returns BF16-rounded GEMM values in an FP32 tensor, while DeepInfer retained unrounded FP32. Original90,107/90,112 elements differ. Replaying torch BF16 GEMM with the same checkpoint weights and DeepInfer merged projection shape yields **90,112/90,112 exact**. New opt-in model projection policy preserves this rounding for C2 current/shared-hidden projections before compression; upstream/vendor remain unchanged. Full regression and paired boundary validation queued; not qualified yet.

### v58 initialization failure /v59 retry

v58 failed with NameError before evaluation: the projection prepare call was mistakenly inserted into both model preparation and the decode MoE hot path. Removed the latter; preparation now occurs once before Graph capture. This is an integration edit bug, not a hardware/kernel failure. v58 records preserved; blocked own waiters stopped; v59 is a fresh frozen candidate and new run chain.

## v59 完整精度验收

- CP8EP8、DP8EP8均109/112；每条路径16道重复题提取答案一致，与固定SGLang参考的112道独立题答案等价。
- Graph实际回放：CP主模型/草稿各315次；DP各1576次。随机采样回退烟测通过。
- 输入准备优化仍沿用已验收adapter-v56与packed upload；v59暂未抓性能，避免把未测值记作新结果。
- badcase实际草稿接受率480/520=92.31%，原值77.33%，SG为488/520=93.85%；尚有anchor133一轮草稿差异。
- C2投影实际输出90,112元素与SG精确一致，主Q投影也一致。压缩norm只有1个元素差1.49e-8，index-K投影一致。正在用真实FlashMLA输入验证prefill索引顺序（SG压缩项在前，DI滑窗在前）的影响，尚不据静态源码直接判定根因。

## v60 prefill index ordering

真实FlashMLA边界：Q2,883,584元素、SWA45,056元素、压缩KV22,528元素和sink均精确一致；选中位置集合也一致。旧输出有706,051元素不同。只把索引排列/扫描长度改为SGLang形式，同一DeepInfer二进制输出2,883,584元素全部与SG一致；直接重放SG输入到DI二进制也一致。因而这里不是native库差异或KV内容误差。

Plugin新增单Triton算子，按每query压缩前缀→有效SWA→-1尾部组合indices和lengths；保留原KV工作区坐标，不复制浮点KV。模型集成绑定V4Attention._prefill_attention；纯SWA保留已验证旧路径，decode paged路径不变。对实际抓取数据，新算子的indices/lengths/native输出再次精确通过。v60冻结后开始完整回归，未以单层证明代替整模型验收。

### v60 complete accuracy gate

CP8EP8与DP8EP8均完成112独立题+16重复题：109/112正确，112/112独立提取答案与两套SG参考等价，16/16重复提取答案一致。主/草稿Graph分别CP322/322、DP1584/1584，随机采样fallback smoke通过。该门禁证明当前题集未退化，不代表所有logit或输出token逐位相同。独立prefill/decode性能采集已启动；随后全题逐轮接受率和全40层定向诊断串行运行。

### v60 separate performance captures complete

Full accuracy gate passed before collection. Prefill CP8EP8 8×32768→1:6.355601/6.349662/6.344843s, median6.349662s; v53=6.427123s, SG=6.514072s. Decode DP8EP8 global48,context65536,maxoutput512:74.919136/73.857750/73.912905ms per iteration, median73.912905ms; v53=74.931436ms, SG=74.789800ms. Three windows each; all8prefill+48decode output sequences are exactly identical to v53, all decode-window acceptance rates80%. Both eight-rank traces completed without process errors. Full trace merge/view export/Perfetto validation still in progress. These numbers only qualify the recorded fixed workload.

### v60 full128 acceptance attribution

Observed128requests,7339generatedtokens; raw5606/9170=61.1341%. Actualdraft5606/7915=70.8275%; bootstrap128rounds640proposals and terminal-padding123rounds615proposals identified from pool rows (not fixed subtraction). v55 actual5616/7900=71.0886%; SGLang reference5897/8385=70.3280%. Overall actual acceptance did not improve over v55, despite the targeted badcase improving77.33%→92.31%. Generated prefixes/lengths differ, so these aggregate rates are descriptive, not a paired proof of equivalence. Original raw counters remain available. All-layer same-prefix diagnostics follow to locate remaining differences; no claim of complete numerical alignment.

### v60 prepare-input profile and viewer validation

Eight ranks ×5steps=40spans:all4GPU kernels,1H2D,0D2D; v53=189kernels,8H2D,3D2D. CPUspan median1167.212us (v53=4225.720us), kernel-duration sum median29.6755us (v53=1040.129us). Kernel sums are not elapsed end-to-end time.

Local `profiles-v60/decode-8gpu-with-cpu.trace.json` is the full decode trace115642339bytes; `prefill-8gpu-with-cpu-100ms.trace.json` is a common-clock100ms excerpt38374776bytes. Both successfully imported with actual Perfetto TraceProcessor in1.56/1.24s, all8devices and Python/CPU categories present. Parser overlap counters1159/6 recorded in perfetto-parser-validation.json; no claim of zero parser diagnostics. Full merged gzip siblings preserve full traces.

### v60 all40-layer paired boundaries

Same88-token prompt/rank0:layers0–13 all compared attention/FFN norms and sublayer outputs bit-exact; layer14attention output also exact. First differing observed boundary is layer14FFN normalized input:3/450560elements,maxabs0.0001220703125. Layer15FFNnorm1element; layer16attnnorm11elements. Major sublayer divergence appears atlayer17attention, after earlier small norm differences; do not mislabel layer17 as initial cause. Engram intervention beforelayer14 means full mHC residual/coefficient capture around13–16 is required. Paired sg-hc14/di-hc14 probes queued; no production change based only on this observation.

### mHC full-state localization

Paired sg-hc14/di-hc14:layer13attention/FFN norm,residual,allparameters and pre/post/comb coefficients exact. First full-state difference atlayer14attention input residual:1element,maxabs0.00048828125; its norm still exact, but generated pre/post/comb differ4/4/14elements. layer14FFNnorm3differences follow this residual difference. All compared HC/norm weights exact. This localizes beforelayer14mHC, around Engram intervention; sg-engram14/di-engram14 capture gateinputs/KV/weights/output for same-input replay. No claim yet that gate itself is the cause.

### v61 block32-to-token quantization unification

Engram gate same-input replay:residual1,802,240elements and fusedweights20,480elements exact; KVprojection differs9/2,252,800elements, causing1gatedoutputdifference. FeedingSGKV toDIgate reproducesall1,802,240outputs exactly. Projection replay with capturedFP8embedding[88,6144] andcheckpointweight[25600,6144]:softwareblock32→token quantization differsfromBF16→LightOpin3FP8codes, all88scalesexact. Originalpath reproducesDI; restoringBF16thenLightOp yieldsall2,252,800projectionoutputs exactlySG. Initialreplay assertion incorrectlyexpectedtuple afterdiagnosticCPUserialization converts itto list; correctedonlyprobe, nofailednumericalresultcounted.

Addedshared one-kernel E4M3/packedUE8M0→BF16 restore and unified packedactivation token quantization through the same LightOp provider asrawBF16. No model-specifictoken/layerpatch, no vendor/upstream edit. FP32activationfallbackunchanged. v61candidate requires fullGraph/CP/DPaccuracy andnewprofiles; v60results do notqualifyv61.

### v61 directed and DP results

Restore probesM0/1/3/88 passed, including noncontiguousSF and3changed-inputGraphreplays for nonemptyshapes. Productionpacked path nowreproducesall2,252,800EngramKVprojectionelements exactlySG. Bytecomparison toTorchrestore+LightOpretains2signed-zerocode differences (numericallyzero); notclaimedallactivationbytesexact.

Same88-token prompt, all40prefillattention/FFNnormalizedboundaries and allcomparable sublayeroutputs nowexactSG. Previouslylayer14firstdivergenceandlateramplification disappeared. Same-prefixdecodeanchor133 stilldiffers; 56/64draftblocks equal, finalcandidateDI2143 vsSG28 andtargetDI33.5/33.5tie vsSG33.75/33.5. Thusprefillall-layeralignmentdoesnotqualifydecodealignment. Graphsafe all-layerdecodecapturesqueuedAFTERv61profiles/fullrounds.

FullDP128:109/112independentcorrect,16/16repeat extractedanswersconsistent,128/128extractedanswersequivalentSG,87/128fulltokensequencesexactSG. CPstillpending.

### v61 full CP/DP precision gate passed

CP8EP8 andDP8EP8 both109/112independentcorrect;112/112extractedanswersequivalenttoeachoftwoSGreferences;16/16repeatsextractedconsistent. Main/draftGraphcountsCP323/323,DP1584/1584;stochasticfallbacksmokepassed. Separatev61prefill/decodeprofilingstartedafterthisgate.

### v61 性能完成与 decode 诊断重试

精度门禁后，CP8EP8 prefill 三次 6.330784/6.321014/6.332665 秒，中位 6.330784 秒；DP8EP8 decode 三段 74.924935/73.922813/74.011806 ms/轮，中位 74.011806 ms。原 v53 分别为 6.427123 秒、74.931436 ms；SGLang 为 6.514072 秒、74.789800 ms。固定性能用例的 8 条 prefill、48 条 decode 输出逐 token 与 v53 相同，三段稳态接受率均 80%。详细原始值见 performance-comparison-v61.json。

SGLang Graph decode 边界采集完成。DeepInfer 第一次诊断失败：采样器输入是 Movable 容器，诊断脚本误传给 empty_like，属于采集脚本错误。新建 di-decode-boundaries2，按原采样器 selected_token_indices 从容器中只读提取张量，不提前 move，不改变模型数据。旧失败记录保留。生产 v61 完整精度和性能结果不受该诊断失败影响。

### v61 全量接受率、prof 查看与第二次诊断修正

128 请求共 7392 输出 token；原始计数 5641/9275=60.8194%，实际草稿 5641/8000=70.5125%。逐轮观察到 128 次启动占位（640 proposals）、127 次结束占位（635 proposals）；不是按请求固定扣除。SG 参考 5897/8385=70.3280%。总体比率仅描述各自生成路径，同前缀位置 133 的差异仍需单独解释。

profiles-v61 已完整下载。decode 完整查看版 115675577 bytes，prefill 100ms 查看版 37985829 bytes；Perfetto 解析 1.56/1.24 秒，8 个设备和 CPU/Python 类别齐全，overlap 诊断计数 1168/6 保留。8 卡 40 个 prepare_input 区间均 4 kernels、1 H2D、0 D2D，CPU 中位 1179.627 us，GPU kernel 时长和中位 29.596 us。

第二次 decode 诊断因启动阶段 head 输入为 1 行、验证阶段为 6 行，观察缓冲区形状不匹配而失败。新建 di-decode-boundaries3，仅观察 6 行验证块，与 SG 观察条件一致；两次失败日志保留。所有修改仅在诊断脚本，生产代码未因此改动。

### decode 首个边界与原生输入采集

`di-decode-boundaries3` 成功退出，8 个位置 91/97/103/109/115/121/127/133 与 SGLang 对照，严格先核对既有前缀，再只比较相同 query 前缀。前 7 个位置各 6 行，133 位置只比较前 5 行。所有位置 layer0 attention norm 完全相同，首个差异均在 layer0 attention output；位置 91 有 18281/30720 个不同，最大绝对差 0.015625；127 有 160 个不同，最大差 0.00390625；133 前 5 行有 2939/25600 个不同，最大差 0.015625。证据见 `decode-boundaries-comparison.json`。SWA 窗口接近 128 时差异显著缩小是定位线索，尚不是根因结论。

新增隔离诊断 `sg-decode-native` / `di-decode-native`，串行采集 layer0 原生 paged FlashMLA 的 Q、sink、索引、有效长度、选中 KV 的 584 字节记录及原生输出。Graph 内只做设备缓冲区观察复制，Graph 外保存；诊断时延不可用于性能结论。没有改动 production v61、upstream 或 vendor。

### v62 decode SWA 顺序修复候选

原生输入重放闭环：8 个 anchor 的 Q 与 sink 均相同；将 DI 的有效 SWA 索引从旧到新改为 SG 的新到旧，所有相同 query 前缀的 attention 输出逐元素一致（前 7 个 anchor 各 196608 元素，133 前 5 行 163840 元素）。原序补 topk_length 不改变输出，排除该字段是本例数值差异原因。两端捕获原生输出在 DI 容器独立重放均精确复现，说明所测差异不要求更换 FlashMLA 库。位置 91 的 88 条 prefill KV 记录编码及 scale 不同，但反量化全部相同，不将字节差异直接判为缓存错误。

候选只对 V4Attention 且 use_swa 的主模型 decode/verify 生效：融合有效前缀反转、物理索引转换和有效长度输出为一个 kernel，替换既有索引转换；不搬运 KV。原生 compressed-extra 索引及 DSpark draft block-attention 保持独立契约。通过现有 attention_backend=sglang_bf16 路径启用，无新用户开关；kwargs 接缝按模型类型显式传递，不通过形状猜测。冻结 plugin-v62 + adapter-v61，等待 Graph、整体 CP/DP 精度和性能验收；v61 成绩不外推。

### v62 模型定位结果与 layer2 后续采集

`di-v62-boundaries` 成功：位置 91–133 的同前缀比较中，layer0/1 原先的差异消失；首个分歧移至 layer2 attention output。该候选未据此晋级为整模型精确一致。新增 `sg-decode-native-layer2` 与 `di-v62-native-layer2` 串行采集，二者均成功，8 个 anchor 齐全。一次 CPU 分析在采集尚未写出 127 位置时提前读取，得到 FileNotFoundError；仅是分析启动顺序问题，未改模型，随后等待运行 complete 并重新分析。

已核对 91 位置：layer2 Q 相同，SWA 与 C2 压缩 KV 按逻辑顺序反量化后均相同；SWA 倒序现与 SG 一致，C2 两边均正序。DI 的 extra_topk_length 仍为 None，SG 为 [46,46,47,47,48,48]。继续重放，分开验证长度、扫描容量及两个缓存域的归约关系。

### Engram 激活生产端迁移的事实边界

侧对话传达 GEMM 边界去除旧 block32 兼容链的要求。实际剩余 Engram tuple 来源是 checkpoint 中 layers.1/14.engram.embed.weight 与 scale 的 FP8/E8M0 存储。upstream `_load_engram_tables` 直接保留 FP8 bytes，没有运行时从 BF16 再量化该表；SGLang `engram_gather` 同样将 FP8/E8M0 表恢复为 BF16，再交给 Linear。可将该恢复融合进 Engram lookup 生产端并在 Linear 拒绝 tuple，但不能删除必要的 checkpoint 解码，也不能声称能取回量化前原值。暂未在 v62 冻结运行中混入这项独立修改。

### v63 C2 有效长度重放与融合候选

`decode-layer2-replay.json`：位置 91/127/133 的两套真实输入在 DI 容器分别精确复现自身 native 输出。原 DI 与 SG 同前缀输出分别相差 11625/13207/13133 个元素；仅采用 SG 的有效长度后全部精确一致。交换缓存域、替换 Q/KV 或反转 C2 顺序均不能替代这一修复。SWA 已按 v62 修正；C2 有效条目保持原顺序。

将 v62 的索引融合扩展到 compressed extra：有效项计数与物理地址转换同 kernel 完成，并按 SG compressed metadata 的 clamp1 契约输出扫描长度。主模型 SWA 仍倒序，compressed extra 正序；没有新增 KV 拷贝。候选组合 plugin-v63 + adapter-v61，先验证 2048 宽压缩索引、空历史、Graph 变输入，再做同前缀全层及完整 CP/DP 回归。未沿用 v61 性能数据作为 v63 的结果。

### v63 同前缀全层 decode 闭环通过

`v63-decode-boundaries-comparison.json`：91/97/103/109/115/121/127/133 八个位置均有 6 个相同 query token；全部 40 层 attention/FFN norm、可比较 sublayer 输出以及最终 head 输入逐元素一致（每个位置 head 30720 元素）。133 位置不再出现旧候选导致的第 6 行输入不同。该结果证明本固定样本的主模型 decode 边界对齐，不能替代完整题集或性能结果。整体 CP/DP 回归已按串行资源检查排队。

### v64 激活生产端统一候选（未验收）

本地移除 native GEMM 的 tuple 自动恢复兼容分支：仅允许 BF16/FP32；Linear 报错附具体模型权重路径，grouped 与 normal prefill 报具体调用入口。配置拒绝 native GEMM 配合旧 activation producer 的混合组合，保留独立 FP32 计算契约及 Indexer/KV 格式。Engram 仍存储/传输 checkpoint 的原生 FP8 bytes，在 fetch 完成后用共享 indexed_fp8_restore 将查询 scale 读取与必要反量化融合为一个 kernel，直接返回 BF16；删掉 plugin 原来的 scale gather 临时张量及其独立 kernel。GEMM 不再依赖 block32_dequant，adapter 兼容 API 保留。

此候选需要重新验证 packed scale 表布局、无效/重复 query、Graph 变输入、Engram projection 数值以及主/草稿模型 CP/DP 整体回归。未更新节点 canonical symlink，没有修改上游或 vendor。

### v63 整体精度门禁及 v64/v65 前置检查

v63 的 CP8EP8 与 DP8EP8 均通过 112 独立题 +16 重复题门禁：109/112 正确，16/16 抽取答案一致，与两份 SG 参考的 112 独立答案全部等价，主/草稿 Graph 均实际 replay，随机采样回退检查通过。DP128 整段 token 同首份 SG 参考 106/128（v61 为87/128），不是全部 token 精确。固定问题样本96/96同前缀草稿块一致，8/8完整输出一致；全量接受率仍需新的逐轮记录。

v64 在模型启动前的 indexed restore 探针失败：扁平地址使用 int64 使列号与 exponent 也提升为 int64，UE8M0 的 FP32 bitcast 不接受 64→32。没有生成数值验收结果，没有运行后续模型/性能任务。保留失败 snapshot 和 v64-lookup-probe.log。v65 将列号明确为 int32，所有大表寻址保持 int64；重新冻结 adapter/plugin 与完整验证流水线，不覆盖 v64。

### v65 生产端检查与模型定位复验

`v65-lookup-probe.json` passed：真实 Engram [88,6144] 恢复为 BF16 与旧已验收恢复位级相同，2252800 个 projection 输出精确等于 SG；tuple GEMM 拒绝生效。tokens 0/1/3/88、非连续 scale 表、无效/重复 query、各 3 次 Graph 变输入重放通过。

v65 同前缀 8 个 decode 位置全 40 层及 head 仍精确 SG，96/96 草稿块与 SG 相同，8/8完整输出相同。GEMM 输入限制与 Engram 生产端变更未破坏已定位的精度闭环。DP128 已完成所有数学/结构化/四档检索/重复阶段，等待 CP 完成后由同一个门禁核验，再进行性能采集。

### v65 完整 CP/DP 精度门禁通过

冻结 v65 完成 112 道独立题 +16 道重复题：CP8EP8 和 DP8EP8 均 109/112 正确；独立题抽取答案与两份 SGLang 参考均 112/112 等价，重复题抽取答案均 16/16 一致，无 parse error 或输出截断。主/草稿 Graph 实际 replay：CP 323/323、DP 1608/1608；随机采样回退检查通过。门禁文件为 di-v65-profile/v65-accuracy-acceptance.json。

DP 全 128 请求与首份 SGLang 参考整段 token 完全相同 100/128；v63 为 106/128。全部 128 个抽取答案仍等价；同前缀固定样本 96/96 草稿块一致不代表全部题逐 token 一致。不能把此次数量变化直接归因于 Engram 融合：真实 Engram 恢复/projection 已精确重放，但全题生成前缀不同，仍需逐轮证据区分。性能采集仅在本轮精度门禁通过后启动。

### v65 同版性能采集完成

CP8EP8 prefill：全局 8 请求、输入 32768、输出 1，三次独立计时 6.326605/6.318490/6.322588 秒，中位 6.322588 秒；SG 6.514072 秒，约低 2.94%。DP8EP8 decode：全局 48、上下文 65536、最多 512 输出，三段各 16 轮独立计时 75.118663/74.154470/74.084318 ms/轮，中位 74.154470；SG 74.789800，约低 0.85%。小幅差距按本次测量报告，不外推稳定领先。8 条 prefill 和 48 条 decode 输出与旧已验收 v53 全部逐 token 相同，稳态性能窗口接受率均 80%。输入摘要与工作负载完全一致；完整数据见 performance-comparison-v65.json。

一次本地汇总在 decode driver 尚未 complete 时被断言阻止；拉取最终结果后重算成功，没有采用未完成数值。源码核验发现 2 处字节差异：adapter 仅验证状态说明更新，plugin router_bridge 仅末尾空行；逐项 diff/AST 核验运行逻辑相同，记录于 v65-code-audit.json。上游 HEAD 为 774ce244b87cc0eb8d4b94ab9f5de2ab22049f01，工作区 clean，canonical plugin 未变。

### v65 全题逐轮归因与 prepare_input 完成

128 请求逐轮观察完成，独立题仍 109/112。原始 accepted/proposed =5700/9305=61.2574%；按真实 draft pool 读取排除启动占位 128 轮/640 proposals、结束占位 123 轮/615 proposals 后，实际草稿 5700/8050=70.8075%。SG 参考 5897/8385=70.3280%。保留全部原始工作量，没有将占位开销优化掉，也不采用每个请求固定减10的估算。不同运行生成前缀/长度不同，总率只用于描述；根因修复的强证据仍是固定样本同前缀逐层及96个草稿块精确一致。

八卡40个 prepare_input 区间全部4 kernels、1 H2D、0 D2D；CPU span 中位1173.1535 us（1144.997–1310.605），GPU kernel时长和中位29.596 us。原v53为189 kernels、8 H2D、3 D2D，CPU4225.720 us，GPU时长和1040.129 us。GPU kernel时长和不等于端到端关键路径；整体性能使用独立计时。记录：acceptance-comparison-v65.json、di-v65-rounds/di-acceptance-attribution.json、prepare-comparison.json。

### v65 最终 trace 与本地验收

流水线 complete：全部 GPU 作业完成后8卡显存各2150400 bytes，已通知协作对话释放资源。prefill/decode 八卡合并 trace 与源时钟/CPU/Python 信息保留。完整压缩文件本地字节数与远端合并记录的 SHA256 一致。

Perfetto TraceProcessor 实测：decode 完整查看版115647812 bytes，1.57秒解析；prefill共同时间轴100ms查看版38480957 bytes，1.26秒解析。均含8个GPU、CPU op与Python调用信息。保留 slice_spill_overlapping_complete_event 诊断计数1151/6；解析通过不等于诊断计数为零。完整prefill压缩trace356081975 bytes仍保留，不用截取版替代全部数据。证据 profiles-v65/perfetto-parser-validation.json、download-profiles-v65.json。

最终CI对应lint通过：adapter l0_gate --strict扫描402py/51sh/493text、0 warn；plugin l0_gate扫描74py/25md/89links、0 failures；两仓库git diff --check通过，Python AST检查包含在gate内。未新建单测，未提交/推送，未切canonical plugin。
