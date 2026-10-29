# 新版 adapter 迁移、DSpark 变长与 EPLB

## 范围与基线

完整目标包括已有精度与性能回归、生产端 BF16、上游 adapter-das 组合、plugin 规约、DSpark 变长验证及 EPLB。v65 的历史验收不证明新版组合或新增功能通过；全题仍有 token 差异需同前缀核验。

新 adapter：本地 adapter-das-deepinfer-v1，b603dbc，基于 upstream f3bf30c。git fetch 后远端 HEAD 仍为 f3bf30c。已有四个拆分 PR 工作区未覆盖、不改其内容。DeepInfer 源码仍 774ce244b87cc0eb8d4b94ab9f5de2ab22049f01。

## 已做

- 核对新旧内核：绝大多数数学实现相同，差异为档位命名和兼容导入；旧 block32 GEMM 兼容无需迁入。
- 将 channel-FP8 Engram indexed restore 从旧 adapter 迁到 plugin，以 `_triton` 命名；仅改 helper 导入路径，无数学改动。
- 新 adapter L0 GREEN，32条既有裸环境变量警告；plugin L0 与 diff check 通过。
- 冻结 v66 启动 DP8EP8、CP8EP8 完整112+16题回归，尚未完成；不替换 canonical plugin。启动脚本两次因本地缺 encoding.py 在打包前终止，随后读取远端已有文件补齐，未启动重复GPU作业。
- 插件候选移除变长验证禁止，继续使用上游 confidence 调度、ZOS修正及原Graph；需要实际非均匀query长度和状态验证。
- EPLB引用准备迁至 integrations/eplb.py，允许在首次shuffle前刷新；权重与scale作为同一组迁移。draft物理专家路由由固定16/48改为按实际每卡容量映射，覆盖冗余专家的容量需求。尚未进行GPU验收。

## 尚未完成

新版组合完整精度、同前缀分叉核验；DSpark变长固定输入与Graph变状态对照；EPLB本地/跨卡/冗余专家权重与scale一致性及Graph后推理；最终版本分阶段prof；plugin具体实现命名和剩余混层清理。证据目录：prof/deepinfer-upstream-features-20261028。

## v66 新版 adapter 组合通过

v66 完成112独立+16重复题，CP8EP8/DP8EP8均109/112，112个抽取答案与两份SG参考全部等价，16个重复答案一致；CP主/草稿Graph319/319，DP1608/1608，随机采样回退通过。此次是b603dbc新adapter+Engram恢复归plugin后的实际结果。DP独立题整段token同首份SG88/112，不将最终答案一致扩大成全token一致。canonical仍未切换，未修改上游或vendor。

冻结plugin-v67，使用同一adapter-v66，启动变长DSpark CP/DP完整回归；通过后串行运行变长+EPLB CP/DP。EPLB间隔256、窗口64、冗余专家8；诊断记录每请求query长度、非均匀批次、物理映射变化、权重地址稳定性和logical_count一致性。该诊断包含CPU同步，不用于性能结论。当前GPU候选尚未验收。

## 变长 DSpark 与 EPLB 重跑

v67（新 adapter b603dbc）变长 DSpark 的 CP/DP 完整题集均109/112，独立题答案112/112与两份SGLang参考等价，重复16/16。CP主/草稿Graph346/346，DP1512/1512。实际验证长度1至6全部出现，DP混合长度批次148、CP210；不是仅打开环境变量。整段token仍有差异，CP对两参考67/76、DP72/78，尚不据此声称所有分叉消失。

EPLB首轮在诊断观测器的重排后CPU读取失败：上游 `allow_cuda_sync` 装饰器返回后恢复同步检查，观测器随后 `.cpu()` 触发 `called a synchronizing CUDA operation`。修复仅作用于独立诊断脚本：在读取重排后的映射前再次进入允许同步的范围，finally恢复原模式；没有关闭运行时精度或功能断言。失败快照与日志保留在di-v67-eplb-suite，重跑使用di-v67-eplb-retry-suite及同一plugin-v67。

八卡独立EPLB存储检查已完成：每卡16个组合，覆盖P2P和IPC、无冗余及8个冗余专家、卡内/跨卡/副本重分配/恢复；Pair32 FP8权重与FP32 scale逐字节一致，地址不变，Graph回放读取重排后的当前内容。此项证明存储/Graph地址契约，整模型重排后的精度仍以回归结果为准。

## plugin 目录规范整理候选

本地候选将19个具体实现模块补齐 `_emu`、`_triton`、`_cpp`、`_fork` 档位，并从14个组合模块抽出原有Triton kernel。改名前后74个Python文件在归一化导入后的AST一致，抽取前后函数AST逐项一致；未修改计算表达式。Engram buffer属性读取移到integrations入口，数值侧只接收显式参数。新增L0检查禁止裸名组合模块内嵌Triton JIT；语法和diff检查通过。此候选尚未进行模型和Graph回归，不把v67结果当作目录整理后的验收。

## v67 变长 + EPLB 完成

同一plugin-v67、adapter-v66组合，启用变长验证、EPLB间隔256/窗口64以及每组8个冗余专家，CP/DP完整112+16题均通过：109/112，独立题答案112/112对两份SG参考等价，16次重复答案一致，随机采样回退通过。CP主/草稿Graph341/341，DP1496/1496；实际验证长度1至6全部出现，CP混合长度批次200、DP151。观察到主模型384→392物理专家和草稿128→136物理专家两组映射变化；权重地址保持稳定、logical_count与物理映射一致。DP记录16条rank-local重排事件（含各rank重复观察同次全局重排），CP记录rank0四条；不将跨rank汇总的changed_slots解释成不重复的全局搬运次数。整段token与参考仍有差异，后续继续同前缀归因。

v68目录整理候选已进入DP回归后，静态复查发现通用native_grouped_gemm仍用旧tuple的a[0]检查shape/device，与新raw Tensor契约不符。默认normal/masked整模型路径未调用该通用入口，因此旧整模型通过不能覆盖它。已改成显式Tensor/dtype/shape/device检查，tuple直接拒绝。v68首次撤队尝试遇到启动竞态，保护断言触发并恢复supervisor；随后只停止本任务supervisor，保留已运行的DP子任务直至完成，不中断GPU worker。v68冻结目录保留，后续阶段转入包含此修复的v69，不用v68输出冒充最终候选。

## v69 当前候选与后续核验

v69已冻结目录整理及通用grouped GEMM入口修复。八卡手动入口核验通过：每卡88个运行时模块可导入，BF16/FP32两类输入与三组动态分组长度共48个检查组合；Graph变化输入/布局、非连续输出、空行和旧tuple拒绝均通过。与显式FP32量化矩阵乘参考对比，最大绝对误差0.0078111，最大相对L2误差0.0016995，预设门限未放宽。普通DP整模型子任务已完成，CP正在运行，完整精度门禁尚未汇总。

节点v69 pipeline PID4182085串行安排普通CP/DP、变长+EPLB CP/DP、完整题集逐轮接受率归因、独立prefill CP8EP8与decode DP8EP8八卡prof及合并查看版。测性能时移除同步诊断，EPLB与变长关闭，以保持原SGLang同负载比较条件；功能开启配置的性能不由此推断。

参考SGLang容器新增完整112+16题逐轮采集，supervisor PID415388等待DI pipeline成功后再运行；记录请求输入token摘要、相同生成前缀、绝对位置、draft提议和target top3。新比较脚本只在相同前缀/anchor上比较，draft分叉后的target行不当作可比输入。此项尚未运行，不能以历史8个请求的锚点检查替代全题分叉归因。

本地plugin L0：91个Python文件、26个Markdown、91个相对链接、34项native源码清单，0失败；diff与暂存diff检查通过。新adapter L0仍GREEN，32条既有warning，本轮未修改adapter代码或共享vendor。未创建单测、未提交或推送，canonical运行路径未切换。

## v69 普通与变长 EPLB 整模型回归完成

普通固定长度 DSpark 的 CP8EP8、DP8EP8 均109/112，独立题抽取答案112/112与两份SGLang参考等价，重复答案16/16。CP主/草稿Graph322/322，DP1600/1600。对首份参考的完整128请求token相同数为CP88、DP97；剩余分叉均在数学题，结构化和四档检索全部token一致。这只是分叉分布，不证明其原因或无害性。

原始BF16生产端覆盖每个报告rank的216个Linear位置，包括43组shared down、shared gate/up、q_b和out投影，以及40个q_a_kv_swa、3个q_a_kv和1个main_kv投影。实际native调用计数与raw量化、BF16输出计数相等。DP八rank共79104次、CP rank0共32124次Python侧调用，含warmup和Graph捕获，不把它们当作Graph回放的逐次执行统计。证据为v69-bf16-producer-coverage.json。

变长DSpark和EPLB同时开启的v69也完成CP/DP完整回归：均109/112，独立题答案112/112与两份参考等价，重复答案16/16；CP主/草稿Graph337/337，DP1632/1632。实际主模型384→392、草稿128→136的重排已发生，权重地址稳定、logical_count与映射一致；本轮整模型传输为通用P2P路径。八卡P2P和IPC存储契约的独立验证仍见前述v67记录。

v69 pipeline在上述精度/功能门禁通过后完成完整题集逐轮采集与DI接受率分析，已进入独立prefill/decode性能采集。SGLang完整同前缀对照尚待其排队作业完成；不宣称token分叉或拒绝原因已全部解决，也不以v65性能替代v69最终结果。

## v69 性能与逐轮验证计数

新版固定性能负载已完成：prefill CP8EP8的8×32768→1，三次未profile计时中位6.346463秒，SGLang参考6.514072秒；decode DP8EP8的48×65536、每窗口16轮，中位74.230370ms/轮、14.846074ms/有效token，参考74.789800ms/轮、14.957960ms/有效token。三段稳态草稿接受率均80%；8条prefill和48条decode输出与SG直接逐token比较全部相同，输入摘要一致。此次测量关闭EPLB和变长验证，性能结论限定该配置和负载，不将不到1%的decode差距外推为稳定领先。

八卡40个prepare_input区间均为4个kernel、1次H2D、0次D2D；CPU区间中位1180.244微秒，kernel时间之和中位29.596微秒。证据为v69-profile-comparison.json、v69-prepare-allranks.json及v69-prepare-summary.json。

完整128请求的原始草稿计数5694/9320，真实草稿轮次5694/8070（70.5576%）；启动padding占640提议、结束padding占610提议，原始工作量保留。1614个真实草稿轮次中，以实际sampled target IDs核对连续前缀接受长度，GPU计数全部一致。初次诊断误用topk(3)第一项，59个轮次因并列logits的排序产生假差异；无效诊断另存v69-verifier-consistency-topk-invalid.json，修正结果见v69-verifier-consistency.json，不把诊断错误归咎于模型验证器。

SGLang全题观测器在启动前删除了缺失的旧boundary_trace引用，并补记prompt token摘要。随后尝试将观测器topk第一项改成argmax时，启动保护发现SG任务已开始，拒绝修改运行中的脚本。现有SG输出需按真实接受/bonus或无歧义top3恢复选中token，并明确标记尚不能判定的并列项，不能继续用topk第一项解释精度分叉。DI pipeline已完成；SG全题同前缀对照仍在运行。性能trace已生成，下载及Perfetto解析验证尚待完成。

## v69完整SG对照及后续数值定位

SG全题采集完成，仍109/112；128请求答案全部与DI一致，完整token序列96/128一致。实际草稿总率SG5911/8365=70.6635%，DI5694/8070=70.5576%。721个同前缀同anchor轮次中635个draft块相同；主模型选词存在47行差异，另有16行属于SG拒绝后的并列logits、不能仅从top3确定选词。比较器改用DI实际采样ID、SG真实接受draft和bonus，以及无并列的唯一最大logit。SG supervisor的首次CPU比较因诊断版本修正的先后顺序失败，模型采集本身returncode0；修正后CPU重算成功，sg-full-v69-comparison-retry.json与旧失败记录一并保留。

32条输出分叉中，19条已观察到首次分叉位置的target选词差异，11条缺恰好同anchor记录，2条从第一个prefill token开始。这些未归因完成，不能称为全精度对齐。新增di-cold-prefix-v69、sg-cold-prefix-v69诊断：固定全部32条的共同前缀，每轮八卡相同输入、主模型生成1token，记录40层和head末个有效行。该诊断的单token结果不作题集评分或性能结论；DI supervisor PID862434，SG supervisor PID427063串行等待，未替换任何production源码。

两份查看版已通过Perfetto解析，含八卡、CPU及Python事件；完整原始gzip哈希与节点analysis一致。rank0前五次Graph的draft kernel数DI360/轮、SG205/轮，verify为2349/2358；draft额外argmax、log-softmax及转换/拷贝仍有优化空间。最终decode整轮延迟接近不意味着每个阶段或算子完全一样。原始差异记录与查看版路径见prof/deepinfer-upstream-features-20261028/RESULTS-v69.md。

## 参考 bounded replay 配置遗漏的修正

32条冷前缀诊断完成：19条末行40层/head与logits逐元素相同，27条下一token相同；13条数值不同样本全部超过128 token，其中10条首差在第22层attention输出、3条在第8/14层。shape记录显示DI从第21层起128行，SG仍完整行，确认旧SG精度参考没有启用decoder bounded replay而DI启用。必须重做同配置参考，不能将这部分差异直接归为plugin算子错误，也不能未经对照认定所有差异都由此解释。

额外核查SG性能resolved-server-info：prefill参考的decoder bounded replay=True，decode参考=False。因此先前decode74.230/74.790ms仅是对原参考的实测，完全同配置性能验收仍待补充；prefill对应配置已一致。新建di-cold-attn-v69和sg-cold-attn-v69，保持DI生产源码不变，SG明确启用该开关，复验32条并记录另外3条的第2/8/14层原生FlashMLA输入输出。旧结果完整保留。

本轮已生成v69-cold-prefix-comparison.json与v69-cold-prefix-token-comparison.json，证明32条中19条logits bitwise、27条下一token一致，八卡复制输入的输出各自一致。补充重复性检查：DI普通与逐轮诊断128/128 token完全相同；两次SG DSpark参考121/128相同，不能把跨运行差异一律当成DI错误，也不能据此忽略剩余DI/SG偏差。对应v69-generation-repeat-comparison.json。


### 受支持配置校验与诊断修正

SG bounded 对照 supervisor 438174 已终止；`sg-cold-attn-v69.log` 明确报错：`--enable-decoder-swa-bounded-replay cannot be combined with DP attention yet; disable one of them.` 失败发生于参数解析，native dump 为0，full-suite阶段未启动。此前“参考漏开开关，补开即可”的判断不成立；不能绕过校验来声称同配置支持。

新增隔离诊断：`sg-cold-native-v69` 保持DP8EP8、关闭bounded replay，记录3条样本×3层原生attention全Q/KV/输出；`di-cold-off-v69` 使用不变的plugin-v69/new adapter，仅将`DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE`设为`off`，重算32条相同前缀。串行调度及比较脚本为`run_supported_cold_v69.py`。原始失败目录保留，生产代码、canonical路径与vendor均未改。启动后还需读取真实进程和结果，不能将准备/排队视为通过。


### 固定前缀归因进展

`sg-cold-native-v69`成功完成32条×8副本，采集32份层边界和9份原生FlashMLA输入输出。`supported-cold-v69-pipeline-status.json`全部阶段完成；DI关闭bounded replay后，32条中29条全logits逐元素相同、30条下一个token相同，全部32条第21层shape相同，DI真实采样等于argmax。此前10条第22层首次差异已消失，说明它们由本次比较的裁剪配置差异造成，不能归因FlashMLA错误。

剩余3条的首次差异都在进入attention前的压缩KV；同层全部Q行和sink精确相同，每条被选中KV仅1元素不同：1029/layer8，压缩槽46/维146，DI -1.0 vs SG -0.6875；356/layer14，槽73/维257，0.203125 vs 0.3125；937/layer8，槽36/维441，0.171875 vs 0.25。前置layer2三例全部Q/KV/output精确相同。证据为`v69-native-supported-comparison.json`、`v69-first-native-kv-differences.json`、`v69-cold-off-comparison.json`。下一步捕获C2投影、pooling、norm与缓存写入，尚未认定是哪一步算错，也未改生产默认。


压缩阶段插桩首轮`sg-compress-v69`在模型注册阶段因观察器使用不存在的`LowRatioCompressor`类失败；实际类为`DeepseekV41Compressor`。保留失败结果，未将其当作模型失败或数值证据。修正仅位于新目录`sg-compress-v69-retry1`；SG supervisor449698已通过参数解析并确认进程运行，DI串行supervisor1065823等待其完成后执行`di-compress-v69`。后续比较需验证真实输出，不能据排队宣称完成。


### C2 实际融合边界定位

SG实际调用`c2_prefill_norm_rope_store`；高层`project/pool_pairs/finish`观察点未命中，不能据静态回退路径分析真实精度。`sg-compress-fused-v69`成功保存3例的融合输入和输出。DI插桩初次将356的占位行误记为prefill，比较器shape断言阻止了错误结论；新增明确行数筛选的`di-compress-prefill-v69`重采，`compress-prefill-v69-pipeline-status.json`所有阶段完成，supervisor1077711已终止。

`v69-compressor-fused-comparison.json`结果：

- 1029/layer8：KV与score投影各75776元素完全一致，norm权重512元素一致；C2归一化后37888元素中5个不同，max_abs0.00390625。压缩行46/维146的DI -0.86328125、SG -0.859375，对应最终KV -1.0 vs -0.6875。
- 937/layer8：KV与score投影各77824元素完全一致，norm权重一致；归一化后38912元素中2个不同，max_abs0.0009765625。行36/维441的0.21484375 vs0.2158203125，对应最终KV0.171875 vs0.25。
- 356/layer14：投影阶段已经不同，KV24/79360元素、score5/79360元素不同；归一化后7/39424元素不同。不能把这例全部归因于后续C2归一化。后续需核对实际投影输入、权重与GEMM路径。

报告中的CPU FP64结果使用SG捕获的投影值，仅为诊断参照；356的投影输入已不同，不能用该项单独判定DI pooling错误。前两例已经把首个可证明差异缩到C2融合pooling+norm组合；尚未拆分二者，也未证明跨工具链重编译同一C2内核即可完全复现SG。

已从实际bdb08e8运行路径保存`sg-c2-source/`（c2.cuh、low_ratio_compress.py、dsv41_sparse.py和来源清单）。C2源码与先前参考一致，内核采用双元素exp权重、BF16中间舍入、固定线程归约与融合缓存写入。下一步以真实捕获张量验证该原生路径在DI工具链的结果，接入plugin时保留框架metadata与kernel分层，同时继续定位356投影差异；修复后仍须完整CP8EP8/DP8EP8、DSpark变长/EPLB回归及分开prof。当前无生产代码修改、无新精度或性能通过结论。


### 原生 C2 可复现性验证

`probe_native_c2_v69.py`在DI实际Torch2.11/HIP7.2工具链中编译未经修改的SGLang bdb08e8 `c2.cuh`，使用plugin-v69既有公共头文件与独立TVM FFI wrapper。仅重放捕获张量，未加载整模型、未改共享库或生产plugin。probe PID1088728已终止，`c2-native-probe-v69/result.json` complete=true；编译成功，保留146条host模板warning原文。

- 使用SG实际投影输入：3例原生C2 prefill归一化输出和实际V4页格式缓存写入，分别37888/39424/38912元素全部逐元素匹配SG实测。
- 使用DI实际投影输入：1029和937的归一化与缓存也全部逐元素匹配SG；356仍有6个归一化元素和1个缓存元素不同（KV max_abs0.109375）。

这证明本次三例原生C2融合路径能在DI工具链复现SG，前两例的组合路径差异可由复用它消除；第三例需要先解决投影差异。此结果是实际捕获数据的算子级反事实重放，尚未接入生产，不能写成整模型修复已通过；也不覆盖CP、decode/verify、变长、EPLB和Graph动态状态。下一步把C2的配对、norm、量化与写缓存按现有plugin分层接入，处理prefill CP与decode Graph metadata/state契约，并追踪356投影输入与GEMM；随后完整回归及分别prof。

### C2 原生接入候选（v70，验证中）

在原有 `kv_cache.install()` 所有者内接入 C2，未增加第二个同名覆盖；C1 保留原路径。`integrations/c2_compress.py` 翻译 DeepInfer metadata，`kernels/c2_compress_cpp.py` 接收张量并验证 dtype/shape/stride。`c2_reference.cuh` 保留 bdb08e8 原始源码，`c2_owned.cuh` 复用其 pooling、BF16 舍入、RMSNorm、RoPE 和压缩 KV 量化计算，调整投影半区顺序、CP reverse 索引、状态环和 V4 物理页寻址。来源及哈希登记于 native manifest；共享 adapter 与 vendor 未修改。

候选预填充按 compact compressed rows 输出，并在计算后更新状态环；decode/verify 先提交窗口内投影，再计算完成的配对，保留 DeepInfer 回滚需要的全环状态。Python 契约检查 verification window 加前一个 token 能放入状态环，不在热路径读 GPU 标量。该实现尚未完成整模型和性能验收，不沿用 v69 数字宣称通过。

本地 Python 3.12 CI L0：93 Python、26 Markdown、91 链接、36 native sources，0 failures；`git diff --check` 通过。手动捕获回放、CP reverse、奇数前缀、跨块、带间隔 state/cache、变长 decode 和变输入 Graph 的节点诊断已准备，结果保存于任务证据 `c2-owned-probe-v70/`。不新增仓库单测，不切换正式 plugin 链接。

C2 候选已在实际 DI Torch 2.11/HIP 7.2、gfx938 上编译通过，`c2-owned-probe-v70/result.json` complete=true（15 条记录）：SG 捕获输入的三例 norm 全部逐元素匹配；DI 原投影输入的1029、937匹配，356仍保留已知6元素差异。另有6组 prefill 契约覆盖 CP reverse、奇数前缀、跨块、空序列、非连续投影与外层带间隔状态/cache，norm、583有效缓存字节及全状态环检查通过；3组变输入/变位置/变请求/变验证长度的 Graph 与 eager、SG 原生计算一致。仅证明这些算子契约，尚未证明整模型。

356 投影捕获进一步确认：SG `[155,5120]×[1024,5120]`，DI 合并为1056输出列。输入及重新排列后的1024行权重完全相同，原输出29元素不同（max_abs 0.015625）。`v70-projection-shape-replay.json` 在同一 DI 工具链重放：1056列完整 GEMM 精确复现DI；独立1024列（保留DI score/latent顺序）与SG输出完全一致；直接SG权重和重排权重也完全一致。由此将 C2 的1024列投影与附加32列 index weights 分开计算，输出仍按既有 DeepInfer ABI 合并为FP32。该修复在 plugin 数值实现内，集成层限定32/1024/1056列模型契约；未修改共享 GEMM 或 adapter。

v70 的完整运行时已冻结；清单逐文件与当前本地 runtime 一致，正式链接保持原位。节点精度队列从32个冷前缀开始，随后依次执行112+16题 DP/CP、变长验证+EPLB DP/CP以及完整逐轮拒绝记录，失败保留日志并停止后续。新版本未提交、未推送。prefill/decode 性能脚本已准备：CP bounded replay 开，DP bounded replay 关，与当前SG参考支持条件一致；尚未启动采集。

v70 的32个相同前缀冷重算已完成：32/32 logits逐元素一致、32/32下一token一致（v69同配置29/32和30/32），八个rank完成全部32阶段。该诊断为main-only、双方bounded replay关闭，不能代替完整DSpark题集。

完整DP题集开始后，静态复核发现CP包装层检查过严：`mirror_cp_reverse_index` 长度是有效总token数，而CP all-gather投影长度可能含padding；两者不必相等。原C2独立CP用例只覆盖等长反向排列，未覆盖此padding。已将本地检查调整为INT32连续有效索引且长度不超过gather投影范围；实际地址仍由原metadata决定。将留存v70快照和当前DP结果，后续冻结新版本并补padding验证，不在运行中改快照。

v70完整DP8EP8：109/112、16重复一致、128答案与SG完整参考一致，主/草稿Graph各1608次，随机采样回退通过、0解析错误/截断。整段token98/128；当前双方bounded设置不同，仍需同配置的全序列接受率归因。CP前计划停止，不将这次受控停止当作模型故障。

v71仅放宽CP有效索引长度与gather padding长度的合法关系，129个runtime文件重新冻结；`c2-owned-probe-v71/result.json` complete=true。补充CP场景有效10/10/13行分别映射到48/32/48行投影，padding用NaN填充以发现误读，norm/有效缓存字节/状态检查通过；其余既有契约也完成。v71的完整DP/CP、变长验证/EPLB和接受率诊断正在执行，精度通过后再采集最终prof。

v71完整DP/CP精度门已通过：两者均109/112、16重复答案一致、112独立题答案与两份SG参考一致；主/草稿Graph分别DP1600/1600、CP319/319，随机采样回退通过。整段token仍有差异（两参考：DP83/80、CP75/76，分母112），不宣称全序列逐token对齐。变长DSpark+EPLB、同配置的逐轮接受率与新prof尚未完成。当前本地runtime与v71冻结129文件完全一致，adapter b603dbc保持干净，Python3.12 CI L0/diff检查通过。

v71变长DSpark+EPLB完整回归随后完成：CP/DP均109/112、16重复一致、112独立答案与两份SG参考一致。实际非placeholder验证长度1至6均出现，DP混合批次152、CP204；主/草稿Graph分别DP1528/1528、CP347/347。观察到384→392及128→136物理专家映射、权重地址稳定、logical_count与映射一致；DP16条rank-local重排记录、CP4条，不能将跨rank重复观察解释为16次独立全局重排。此轮运输为P2P（intranode=False）；IPC字节级验证沿用未改动EPLB路径的v67契约证据。

v71 BF16入口实际覆盖：DP八个reporting rank和CP driver均观察216个Linear入口，七类覆盖与v69一致。所有记录的native Linear调用均为raw_quant且输出BF16（DP77472、CP32328次，含Python forward和Graph capture，不把计数当作Graph replay数量）。共享adapter仍为b603dbc，Engram读取端FP8恢复和原有GEMM拒绝packed-input契约未变。

v71完整逐轮诊断完成：1608个真实固定五草稿回合，5693/8040=70.80846%接受；实际target采样ID的首个不匹配位置全部等于GPU接受数，无机制不一致。若错误地使用top-k第一项替代实际采样ID，会制造55条平局假差异。与SG完整参考存在784个相同前缀/anchor回合，703轮草稿一致；完整输出99/128一致。该轮DI bounded开启、SG关闭，仍需后续同配置对照，不能宣称剩余分叉已消失。原始统计及bootstrap/terminal padding必须保留。

### v71 同配置接受率和独立性能

双方bounded关闭的全题对照已完成：DI 1643个真实回合5796/8215=70.55386%，SG 5911/8365=70.66348%；实际target ID与GPU接受数无机制不一致。完整输出109/128一致，954个同前缀回合中880轮草稿一致；35条target差异中13条在共同有效输出路径，22条在拒绝后或返回输出之外。最终答案一致，但剩余19个数学请求的逐token原因仍待定位。证据为`v71-off-full-prefix-comparison.json`、`v71-off-prefix-classification.json`及`di-v71-rounds-off/verifier-consistency.json`。

独立prefill CP8EP8为全局8×32768输入→1输出、chunk32768，双方bounded开启；三窗口中位数DI 6.246884秒、SG 6.514072秒，低4.10%。decode DP8EP8+Graph为全局48请求、65536上下文、最多512输出，双方bounded关闭；中位数DI 74.2752毫秒/轮、SG 74.7898毫秒/轮，差0.69%，视为基本持平。性能基线关闭变长验证和EPLB；两阶段分别8/8、48/48完整输出token与参考一致。来源`v71-profile-comparison.json`，时长使用无prof窗口，不以kernel时长和代替延迟。

八卡各5次prepare_input（共40次）全部为4kernel、1H2D、0D2D，CPU中位区间1171.787微秒、归属kernel时长和29.756微秒，与v69的算子/拷贝数量一致。rank0前五次Graph中draft仍为DI360/SG205kernel、verify为2337/2358，draft小算子差异仍存在；整体性能持平不等于所有算子完全相同。证据`v71-prepare-allranks.json`、`decode-five-graph-comparison-v71.json`。

prefill/decode八卡CPU栈分别采集、合并并保留完整压缩trace。七个下载产物与节点的大小/SHA256一致；Perfetto TraceProcessor可解析decode完整视图和prefill100ms共同时间片段的八GPU及CPU/Python栈，但分别记录1159/6条重叠完整事件错误。未删除事件来隐藏错误，也不据解析器可加载断言浏览器无异常；完整prefill压缩trace另存。见任务证据`profiles-v71/perfetto-parser-validation.json`、`v71-profile-transfer-check.json`。

### Graph 分桶诊断未改善

只在隔离harness把main token桶改成[1,2,4,6,12,24,36,48]，完整诊断接受率5722/8110=70.55487%，实际ID验证仍正确，但完整输出一致数由109/128降为100/128。因此未将该覆盖并入plugin。853个同前缀回合中776轮草稿相同，40条target差异中17条在有效输出路径、23条是未采用后缀；这不是已确认的唯一数值根因。原桶的19例首分叉共同前缀已组成双方冷重算诊断，每例八副本、main-only、bounded关闭，逐层边界与logits结果待回收。共享adapter和正式plugin链接保持不变。

19例冷重算随后完成：全部最终logits逐元素相同、下一个token一致，所观察的逐层边界无差异；双方每例八副本也全部一致。证据`v71-cold-off-comparison.json`、`v71-cold-off-replica-check.json`。该结果把剩余差异缩到原始批处理或历史路径，尚不能直接归因于某一种因素。后续选择首个输出token即分叉的380例，在原64请求批次、原输出上限和DSpark5下捕获prefill实际输入、批次长度和逐层边界；启动前资源检查遇到单卡新占用，尚未启动该项模型诊断，未停止外部任务或绕过空闲检查。

### 2026-10-29 原批次首输出分叉复现

外部调优结束后，资源检查通过，380例的原64数学批次在两边执行成功，均62/64正确，完整输出35/64一致。DI rank6实际prefill八请求868token，SG rank6两请求137token；目标本身62token完全相同，捕获位置通过实际输入和序列边界断言。目标最后一个query在第10层attention输出首次出现已观察差异（4088/5120元素，max_abs0.017578125），此前已观察边界一致，尚不代表其他query也一致。最终DI token45与10318 logits均32.5，SG为10318=32.5、45=31.75，DI实际argmax45符合当前logits，不能通过改变平局规则掩盖上游差异。

SG本轮批次的已观察边界/logits与冷单请求全部相同；DI批次相对冷单请求也在上述边界首次不同。该例发生在推测验证之前，下一步捕获目标全部query及前11层FlashMLA的Q/实际引用KV/sink/有效长度/输出，区分上游输入差异和attention实现的批次形状影响。证据为任务目录`v71-batch-prefill-comparison.json`、`v71-di-batch-vs-cold.json`、`v71-sg-batch-vs-cold.json`；生产plugin、adapter和vendor均未改动。

## 2026-10-29 全 query 捕获：首个差异前移至 FFN9

`v71-batch-native-boundaries.json` 与 `v71-batch-native-input-comparison.json` 已完成。主机队列592414的四个阶段均退出0，complete=true；重新检查该PID已不存在，八卡显存均约3.3MiB。原先只观察末query的第10层attention差异并非整个请求的最早差异。

目标全部62个query中，第0–8层已观察边界一致；第9层FFN输出只有8/317440元素不同，全部在query60，max_abs0.0009765625，relative_L2约2.5428e-5。第0–9层原生attention的Q、按逻辑选择的KV、sink和输出均逐元素一致；第10层Q与KV输入已经不同，不能把该层输出差异直接归因FlashMLA。

新隔离诊断`di-batch-ffn-v71/`与`sg-batch-ffn-v71/`继续保留原64请求、输出上限、DSpark5和冻结v71，记录FFN9输入、router logits、top-k ID/权重、shared gate/up及down输入输出、routed合并输出和最终FFN输出。所有目标行都保留，完整局部批次张量及batch定位另存，便于检验形状影响。它会引入CPU同步，仅作为精度定位；尚未据此修改生产runtime。清单为`v71-ffn-diagnostic-manifest.json`，资源队列身份为`v71-ffn-resource-queue-pid.json`，结果待`v71-batch-ffn-comparison.json`。

FFN捕获首轮因观察器假设每层只有一次router调用而终止：实际`router_bridge.gate`会分别计算文本与图像修正权重，再按mask选择。错误为`Repeated diagnostic boundary: router_logits`，不是模型数值异常；失败目录完整保留。新`di-batch-ffn-v71-retry1/`保存两次调用，SGLang同时保存Linear的关键字参数，避免把融合SwiGLU的gate/up输入误当作激活后down输入。新队列主机749653、`/tmp/codex-v71-ffn-retry1-8xv6v_0j`已核验存活，DI模型PID1875586正在运行。观察器不改路由结果、计算方法或生产源码；最终比较待`v71-batch-ffn-comparison-retry1.json`。

## 2026-10-29 FFN9 分支定位与路由 GEMM 形状重放

重试队列749653已经结束，DI、SG、比较全部退出0，进程不存在。`v71-batch-ffn-comparison-retry1.json`确认目标62行输入和共享专家gate/up、激活、down逐元素一致；选中专家ID一致。首个差异为router logits的query60/expert263：DI -0.007232666015625，SG -0.0072021484375，仅1/23808个FP32容器元素不同（数值为BF16舍入后转FP32）。归一化后的6个专家权重不同，max_abs约2.20537e-6；routed输出10元素不同，最终merge8元素不同，与上一轮全部query捕获一致。`v71-ffn-capture-check-di.json`确认本轮输入输出精确复现此前DI数据，输出scale1.5，CPU FP32合并参照也逐元素匹配实际结果。

进一步从同一checkpoint读取`layers.9.ffn.gate.weight`，BF16[384,5120]，两容器权重字节一致。`v71-router-gemm-replay-di.json`与`v71-router-gemm-replay-sg.json`共30+40组重放，每组两次完全一致。无论DI还是SG容器，无论默认mm、显式BF16输出mm、F.linear或SG真实`linear_bf16_fp32`入口：使用DI实际868行输入，都完整复现DI router logits；使用SG实际137行输入，都完整复现SG router logits。固定目标62行、仅补零扩大M后，M62/64/128/137/256得到SG那档值，M512/868/1024得到DI那档值。

因此该首差异已定位为同一BF16路由GEMM随batch形状改变的累积/舍入差异，并非只在DI实现出现。CPU FP64点积-0.007217395888801548距离相邻BF16中点约1.13e-8，说明该元素极接近舍入边界；此参照不代替实际SG语义。这里未证明所有19例都由同一因素导致，也不能据此宣布全部token一致。

新`di-batch-router-counterfactual-v71/`为明确的隔离反事实：仅把上述一个logit替换为已捕获SG值，两次文本/图像路由调用均记录干预。它用于验证该差异是否足以解释FFN输出和首token分叉，不能作为生产修复、完整精度或性能证据。作用域见`v71-router-counterfactual-scope.json`，队列身份见`v71-router-counterfactual-queue-pid.json`，结果待`v71-router-counterfactual-boundaries.json`。生产plugin、adapter、vendor保持不变。

### 单 logit 反事实结果

队列813743及其DI模型已正常结束，两个阶段退出0，队列complete=true且进程不存在。`v71-router-counterfactual-detail.json`确认只在两次文本/图像gate调用各替换同一个query60/expert263元素，未改其他路由logits。FFN9的8个输出差异随之全部消失；首token由45变为10318，与SG一致。这建立了该路由舍入差异到原首token分叉的因果证据，但它是诊断干预，不是生产修复。

`v71-router-counterfactual-boundaries.json`显示第0–22层所有已比较边界一致，新的首个差异为第23层FFN输出33个元素，max_abs0.00390625；FFN23输入仍精确相同。最终head和logits尚不相同，不能把首token恢复一致写成完整计算链对齐。下一步应检查FFN23内部实际路由/共享/路由专家边界，并对其他原始分叉请求继续归因；不将380例结论外推到全部19例。

本轮未修改生产plugin、adapter或vendor；新增内容为隔离诊断脚本及证据记录。双方的同输入、同shape路由算子重放已一致，不能仅凭异形状的原始结果认定DI算子实现错误，也不采用特定题目的值替换作为修复。

## 2026-10-29 全40层 FFN 捕获

新增`di-batch-allffn-v71/`与`sg-batch-allffn-v71/`，仍使用原64请求与冻结v71。DI保留且仅保留上一轮FFN9单logit诊断干预；SG不干预。双方所有40层记录实际BF16输入、实际加载的router权重、logits、专家ID/归一化权重、共享gate/up和down、routed与merge输出。输入、router权重及logits保留完整局部batch，其他分支仅无损保留目标62行，并显式记录裁剪范围；不能把裁剪后的shape当作原执行shape。

任务队列859550、目录`/tmp/codex-v71-allffn-ij6d22d7`已核验存活，DI已保存40层，SG按资源释放后串行执行。清单为`v71-allffn-diagnostic-manifest.json`，比较待`v71-allffn-comparison.json`。`v71-allffn-local-runtime-audit.json`重新核对本地plugin129文件与adapter199文件全部匹配实际运行manifest；本轮未改生产运行时。

### 全40层结果与实际批次变化

全层队列859550已完成，双方40层文件齐全，比较退出0。`v71-allffn-overview.json`确认40层实际加载的router权重全部逐元素一致。保留FFN9单点干预时，第0–23层FFN输入一致；第23层共享专家的gate/up、激活、down仍全一致，但router logits有3处不同：query6/expert244、query7/expert263、query44/expert67。专家ID和顺序仍一致，仅query44的6个归一化权重变化，routed输出42元素不同、merge33元素不同。其他两处logit未改变该行最终路由输出。

全层形状重算探针首轮在进入数值比较前因局部整数`begin`遮蔽记录函数而退出，失败记录保留。retry1修正该命名后，真实prefill仅426行，原观察器固定868行的断言阻止继续；没有以这两次失败作数值结论。retry2按实际token序列解析批次，并以sampler的selected_token_indices重新核对head行。

retry2在真实310行（112+61+62+75，4请求）的batch中完成。`v71-router-shape-counterfactual-retry2-boundaries.json`与`v71-router-shape-counterfactual-retry2-ffn.json`确认所有40层边界、FFN各分支、最终head输入均与SG137行/2请求参考一致；每层输入和权重断言通过。形状重算使用当前实际hidden和weight，其他行填零，SG保存的logits只作比较、不作赋值。本次40层重算与原router结果均相同，改变元素数全部为0，因此不能将它写成“通过形状干预消除了原868行运行的所有差异”。它证明的是本次自然310行batch下的内部数值一致。

最终logits仍有16/129280元素不同，max_abs0.00390625，首token一致；此时hidden已精确相同，DI LM head为4行、SG为2行。已准备`probe_lm_head_shape_v71.py`用相同hidden和完整checkpoint BF16 head权重交叉重放M=1/2/4/8，尚未将该16元素差异直接认定为已验证的GEMM形状原因。

`v71-remaining-fork-stage-inventory.json`记录原19例中1例首输出即分叉、18例在后续输出分叉。新`di-batch-all19-v71/`与`sg-batch-all19-v71/`在原64请求上捕获全部19例的初始prefill所有query、161个边界和logits，不做任何数值干预。DI已采齐19例并正常退出，SG正在对照；用于区分初始状态已有差异和后续decode/verify才出现差异，不能只根据输出分叉位置判定原因。队列身份`v71-all19-queue-pid.json`，清单`v71-all19-prefill-manifest.json`，结果待`v71-all19-prefill-boundaries.json`。

## 2026-10-29 LM head 交叉重放完成；19例 prefill 重试

`v71-lm-head-shape-replay-di.json`、`v71-lm-head-shape-replay-sg.json`及摘要确认两容器15组配置逐项一致，每组重复两次也完全相同。使用相同最终hidden与完整BF16 checkpoint `head.weight`，M=1/2准确复现SG的logits，M=4准确复现DI的logits，复现此前16/129280个元素、max_abs0.00390625的差异；所有配置argmax仍为10318。M=8产生另一组舍入结果。默认mm、显式BF16输出mm与F.linear在对应shape下结果一致。此证据仅说明该例末端差异由GEMM形状触发，不外推其他样本，不改变生产精度策略。

19例初始prefill的DI已完整保存，原SG观察器在Graph预热虚拟请求上读取空`extend_seq_lens_cpu`而退出。失败日志保留，不作为模型错误证据。`sg-batch-all19-v71-retry1/`增加真实extend长度非空判断，重用DI19份捕获，只重跑SG及比较。新资源队列PID1072442、目录`/tmp/codex-v71-all19-sg-retry1-ythtfwr6`；已核验队列和子进程存活，结果待`v71-all19-prefill-retry1-boundaries.json`。本轮生产plugin、adapter、vendor未变。

## 2026-10-29 原19例初始 prefill 分类完成

SG重试队列1072442的模型与比较均退出0，complete=true；队列及比较进程均已不存在。双方各保存19份全query/161边界捕获。`v71-all19-prefill-retry1-boundaries.json`和`v71-all19-prefill-classification.json`显示：14例首个已观察差异在FFN输出，3例内部边界与head输入一致而最终logits不同（552、693、1030），2例已观察边界连同logits完全一致（98、361）。首输出18/19一致；380仍为DI45、SG10318，复现先前FFN9分叉。初始prefill的这一分类不能直接归因原运行后续token分叉；观察器没有逐字节比较缓存，也没有直接配对FFN0/13/39输出。

后续`di-batch-ffn14-v71/`和`sg-batch-ffn14-v71/`集中捕获14例对应首差异FFN的实际输入、路由权重/logits、专家ID/归一化权重、共享专家及路由专家输出。保留原64请求与冻结v71，记录动态实际batch，不作数值替换。新捕获若输入已不同，必须先回查更早边界，不能沿用上一轮的首差异结论。清单`v71-ffn14-diagnostic-manifest.json`，队列1101091、目录`/tmp/codex-v71-ffn14-31yhuhok`，结果待`v71-ffn14-comparison.json`。

98例适合作为后续缓存/Graph定位入口：原同前缀anchor117的草稿五token相同，DI实际接受3、SG接受5，验证row3的DI token513/10531均31.625，SG为31.5/31.625，实际选择与各自logits一致。结合本轮初始prefill一致，下一步需捕获该验证轮实际状态和计算边界，尚不能归因缓存或拒绝规则。

### 14例 FFN 内部对照完成

队列1101091三个阶段全部退出0，complete=true，队列与比较PID均已不存在。`v71-ffn14-comparison.json`和`v71-ffn14-overview.json`确认：14例对应层的FFN输入、实际router权重、共享gate/up、down输入输出、专家ID和顺序均逐元素一致。11例router logits出现1–8个元素差异，分别传播到6个归一化专家权重及routed/merge输出；649、825、1148在本轮动态batch下对应FFN完全一致。不能将后一结果写成生产修复，因为运行时没有变化。

`v71-ffn14-di-capture-validation.json`对14例逐一核验FFN内部捕获与同次全层观察器的行位置、输入和输出完全吻合，检查张量均有限，文本/图像两次gate的logits一致。`v71-ffn14-full-boundaries.json`另行检查本次全部19例：首输出仍18/19一致，logits完全一致2/19。361、552本轮已出现更早内部差异，说明初始分类随实际batch变化，不能把上一轮“prefill一致”当作请求恒定属性。

进一步已准备`probe_ffn14_router_shapes_v71.py`：对14例实际BF16输入和权重，用两种mm入口、原完整batch或清零其他请求行、每种重复两次，分别在两容器执行。DI的112组配置全部准确复现各自原router结果，包括上述11例差异；SG交叉验证仍在执行，最终以双方结果文件为准。没有替换模型值或修改生产precision policy。

路由重放最终完成：`v71-ffn14-router-shapes-di.json`与`v71-ffn14-router-shapes-sg.json`均complete，两容器各112组配置、每组两次，全部逐项一致并准确复现实际router输出。固定目标输入与BF16权重，将无关请求行清零后仍复现对应batch大小的结果，因此本轮11例路由差异已得到形状因素的直接重放证据。摘要`v71-ffn14-router-shapes-summary.json`。这不证明原19例后续token分叉全部解决。

本轮完成后无模型队列遗留。第98例在两次初始prefill捕获中均为所有已观察边界和logits一致，原同前缀验证轮仍有接受3/5差异，作为下一步缓存验证路径定位入口；`v71-cached-verify-next-observation.json`记录观测契约，该新观察器尚未实现/运行。生产runtime保持v71。

## 2026-10-29 第98例实际缓存验证轮捕获

先前的FFN形状重放和完整回归不能替代缓存验证轮的逐层归因。`di-cached-verify98-v71/`与`sg-cached-verify98-v71/`继续使用原64题、DSpark5、boundedOFF及Graph，保留初始prefill边界观察，并额外保存98例前几个真实验证轮的实际head输入与logits、输入token/位置、batch形状、草稿及接受结果。

DI从实际`get_logits`调用读取输入输出；SG在目标模型Graph内clone最终head输入和token/position，在`DecodeCudaGraphRunner.execute`完成后按模型和实际Graph bucket取快照，并断言其输入token/position与本轮forward batch一致。该快照有额外诊断kernel和CPU同步，不能用于性能结论。比较必须匹配实际输出前缀和anchor，草稿分叉时仅比较共同因果query范围；不通过不产生模型精度结论。

17个文件已上传并校验，清单`v71-cached-verify98-manifest.json`；资源队列1182253、`/tmp/codex-v71-cached-verify98-pbb2qqy4`已核验存活，DI模型1977308正在运行。生产plugin、adapter、vendor未改。结果待`v71-cached-verify98-head-comparison.json`；此前`v71-cached-verify-next-observation.json`仅为设计记录，本次是首次实际执行该观察器。

首轮DI已完成并保存anchor116/117/121三轮，anchor117复现原验证row3的513/10531同为31.625、接受3。SG模型正常退出但验证捕获为0：其Req.origin_input_ids实际为array，观察器直接与list比较导致匹配失败；schedule_batch.py类型标注及tokenizer_manager.py构造调用确认这一点。此轮SG不提供缓存验证数值结论。

`sg-cached-verify98-v71-retry1/`改为list(r.origin_input_ids)后匹配，增加安装与目标请求命中日志，仅重跑SG；队列1232290、`/tmp/codex-v71-verify98-sg-retry1-y30hwzm6`，复用DI三份捕获。比较脚本另明确sampled_token_ids_gpu是每请求bonus，而非每query候选；用实际接受的草稿及bonus核验可观察选择，拒绝后的行仅记录argmax，不冒充实际采样。

SG retry1已命中98例，但真实replay后的token快照校验失败，任务按断言退出，未保存可比较的验证张量。源码显示DecodeCudaGraphRunner.capture()对每个batch大小还遍历attention_graph_variants.capture_labels；原观察器只按(model, token_count)存快照，后捕获的同大小变体会覆盖先前记录。

`sg-cached-verify98-v71-retry2/`改在capture_one_shape中记录完整ShapeKey（size、stream、LoRA、attention_variant），replay使用同一个完整key读取快照，仍严格核验token和position；若不符会另存期望与实际数据后失败，不放松检查。仅补跑SG，复用DI成功捕获；队列1261195、`/tmp/codex-v71-verify98-sg-retry2-al1qva0p`。这两次观察器故障均不作为模型精度问题或缓存损坏证据。

### 缓存验证 head 捕获成功，但本轮 prefill 已经不同

SG retry2与比较均退出0，队列1261195已结束。完整ShapeKey关联及实际token/position断言通过，双方各保存3轮。`v71-cached-verify98-head-comparison.json`按实际生成前缀配对anchor116/117；anchor121因已分叉不比较。

anchor117的输入为相同的442+五个草稿85/807/3132/10531/15537，双方head M=48，SG Graph key为size8、candidate_unfiltered。DI接受3、实际bonus513；SG接受5。此时hidden已有30130/30720元素不同，relative_L2约0.0930，故不能归为仅LM head同输入的舍入问题。anchor116是DI bootstrap，后5个占位token与SG真实草稿不同，只比较共同第一个query。

`v71-cached-verify98-prefill-comparison.json`同时发现本轮DI初始prefill为759行，SG为227行，首个已观察差异为FFN5输出31元素，最终head输入relative_L2约0.1548。因此不能把先前两轮该请求prefill一致当作本轮前提，也不能直接断言缓存实现出错。

`v71-verify98-head-replay-di.json`与SG对应文件已完成：将四份实际完整head hidden与checkpoint BF16 head重放，两个容器均完整逐位复现各自logits，每组重复两次一致，确认Graph快照确实对应所观察计算。

新`di-cached-verify98-prefill256-v71/`仅将本轮诊断max_num_batched_tokens从4096改为256，保留原64请求、最大8请求、DSpark5和Graph，复用SG retry2。最长prompt209token；实际是否分块、目标初始hidden是否一致仍须核验。该配置用于排除大prefill batch的干扰，不作为生产默认或性能优化。作用域见`v71-verify98-prefill256-scope.json`；队列1304662、`/tmp/codex-v71-verify98-prefill256-ol139kmn`，后续先比较prefill，再比较实际缓存验证轮。

### 第98例 prefill 预算对照完成：后续缓存验证逐位一致

队列1304662模型、prefill比较、head比较全部退出0，complete=true，队列及比较进程已不存在。`v71-cached-verify98-prefill256-prefill-comparison.json`显示实际DI prefill M=256、SG M=227，目标116个prompt token的全部已比较边界、最终head输入和129280维logits完全一致。本轮预算会导致其他请求分块，原all19观察器只捕获5个完整初始prompt，不把它冒称全19例逐层验收。

`v71-cached-verify98-prefill256-head-comparison.json`配对3个相同实际前缀：anchor116为DI bootstrap，只有第一个query相同，该query hidden/logits一致、双方接受0；anchor117的6个输入query完全相同，30720维hidden与775680维logits逐位一致，双方接受5，原先3/5差异消失；anchor123的6个query同样逐位一致，双方接受1。两边LM head M仍均为48，Graph启用。合计13个共同因果query没有hidden/logit差异。

归因摘要`v71-verify98-batching-attribution.json`：该例的接受长度差异随初始prefill数值差异消失，当前证据不支持把这些轮次归为拒收规则或decode缓存错误。该结果是受控诊断，未将prefill预算256改为生产默认，也不是性能优化；不能外推成所有19例已逐个完成归因或所有缓存字节相同。生产plugin/adapter仍是原v71固定组合。


## 2026-10-29 全64题批量形状对照与当前版本验收复核

`v71-prefill256-math64-comparison.json`汇总原64题、相同冻结runtime和同一SG retry2参考。默认4096预算完整token一致36/64，诊断256预算54/64；22题恢复一致，4题新出现分叉（38、152、177、1136），仍有10题不一致。三组均62/64正确，最终提取答案逐题相同。这是动态batch数值敏感性证据，不是新的生产默认、统一修复或性能结果；不能以净增加18题掩盖4个新增分叉。

`audit_v71_current_evidence.py`读取原始逐题结果、两份SG参考、功能观察记录和新采集的节点源码清单，生成`v71-current-requirement-audit.json`。核验结果：本地129个plugin文件、199个adapter文件与节点冻结组合一致，也与四组模型运行时记录的源码一致。该脚本重算已有评分记录，不是新模型运行或独立语义评分。

普通CP/DP及变长验证+EPLB的CP/DP四组均为109/112，112个最终答案与两份SG参考一致，输入长度29–23999，数学64题、结构化16题、四档检索各8题；无解析失败或输出截断，随机采样回退均通过。每组16次重复的最终答案全部一致，但完整token分别只有13、12、13、11次一致。此前“重复一致”仅指答案，不应扩写为生成序列确定性。

变长/EPLB原始观察覆盖实际query长度1–6，CP有204个混合长度batch、DP有152个；分别记录4、16条rank-local重排事件，不代表全局重排次数。主模型专家384→392、草稿128→136，权重地址保持稳定，逻辑计数与映射一致。本轮记录的transport为P2P；不能写成此次同时复验了IPC。

本次源码检查确认native channel/grouped GEMM拒绝旧packed activation输入；Engram在lookup端读取scale并恢复BF16，然后由Linear量化。整模型BF16入口覆盖见`v71-bf16-producer-coverage.json`，统计含Python forward和Graph capture，不把该计数当Graph replay次数。

剩余draft性能分析必须保留上游数据契约：`DFlash.forward`逐步写入`next_n_token_logprobs[:, step_i]`，随后存入MTP pool；`Sampler`读取token/top logprobs及部分统计。当前greedy路径仍输出完整logprobs，不能为减少copy直接删除log_softmax或返回占位值。下一步按实际调用栈区分可融合的温度变换、归约与跨步strided写入，并在保持这些消费者结果的前提下验证。

本次未修改运行时、未启动新GPU模型任务，节点检查无KFD进程。两仓L0通过；plugin为93个Python、26个Markdown、92条链接、36个native源文件，零失败；adapter为GREEN，保留32条已有bare-environ警告。安装手册已更新至v71证据范围。整体任务仍未标记完成：所有缓存decode分叉尚未逐例完成首差异归因，最终prof虽可加载并具有8卡与CPU栈，仍有overlapping-complete-event解析错误记录，不能声称解析零错误。


### 接受长度差异的实际决策复核

`audit_v71_rejection_decisions.py`从原始954轮同前缀/anchor配对记录复算：880轮草稿完全相同，其中872轮接受长度一致，8轮不同。8轮在首个接受长度不同的位置均存在实际target选择差异，且两边都严格符合“target所选token是否等于草稿token”的决定；SG使用实际accepted draft或bonus，不从top-k顺序推测。对应样本491、825、858、693、1030、98、1077、722，详见`v71-rejection-decision-audit.json`。

17个未知target选择全部是SG拒绝后的并列最大值；含未知行的同草稿轮次没有接受长度差异。这些未知后缀不是当前接受率问题的阻塞。该复核将后续工作集中到target数值差异来源，而非修改已符合规则的拒绝判定；它不替代8例数值来源的逐例定位，也不覆盖未配对、bootstrap和terminal轮次。


## 2026-10-29 八个接受长度差异样本的成批缓存验证捕获

在上一轮实际拒绝决策复核后，将8个target数值分叉样本491、825、858、693、1030、98、1077、722集中捕获，保留原64题负载、prefill预算4096、boundedOFF、DSpark5和主/草稿Graph。`di-cached-verify8-v71/`与`sg-cached-verify8-v71/`保存对应初始prefill全query边界，并在首轮及原分叉anchor前后6位置保存实际verify输入、Graph身份、head hidden/logits、草稿、接受长度和bonus。SG继续使用完整ShapeKey和实际输入/位置断言，不依据相同token数猜Graph快照。

22个文件上传后逐一校验，清单`v71-cached-verify8-manifest.json`；队列1406984，`/tmp/codex-v71-verify8-1pn5eeoc`。DI模型2016425已正常退出，8份初始prefill及37份verify捕获完成；SG阶段正在执行。最终结果以`v71-cached-verify8-prefill-comparison.json`、`v71-cached-verify8-head-comparison.json`为准；未配对的实际生成前缀不得用于数值比较。该观察有CPU同步及Graph内clone，不用于性能。冻结runtime未改。

另外，`audit_draft_trace_v71.py`从当前八卡decode prof的同device/stream `model.draft` GPU区间重新归类，结果`v71-draft-kernel-inventory.json`无多重区间归属。每卡5轮共1800个draft kernel；每轮5次argmax、5次log-softmax，两者kernel耗时之和跨卡中位数约0.713ms，draft全部kernel之和约6.712ms。此结果定位融合候选，不是端到端可获得加速或CPU/GPU重叠后的墙钟时间，也不能仅凭generic copy kernel名字断言其调用源。


### 八样本首轮捕获完成与实际采样复核

首轮队列1406984的DI、SG、prefill比较和verify比较全部退出0，队列及子进程均已不存在。双方各保存8份初始prefill，DI37份、SG36份verify，严格按生成前缀配对19轮；18份DI捕获未配对，不比较分叉后不同历史。7例初始prefill已在FFN输出出现首差异，825的已观察内部边界和head输入一致，仅prefill logits不同。825的5个配对verify轮次hidden/logits全部逐位一致，原anchor95的接受0/5本轮变为5/5，代码未变。

`v71-verify8-observed-selection-audit.json`核对SG实际已接受草稿和bonus共136个选择，全部等于完整logits的最小索引argmax，无非最大值选择，也无并列值选择规则差异。该检查不推测拒绝后的未观察选择。汇总见`v71-verify8-stage-attribution.json`。本轮64题DI/SG均62分、64个最终答案相同，完整token一致36题。

### 同次全40层FFN捕获与跨容器形状重放

为了避免实际batch变化使上次的首差异层失效，`di-verify8-allffn-v71/`与`sg-verify8-allffn-v71/`分别一次保存8例全部40层FFN输入、router权重/logits、共享专家及路由专家输出，共各320份。队列1467714（`/tmp/codex-v71-verify8-allffn-0q0vwa4b`）的两模型及三个比较阶段全部退出0，队列及子进程均已不存在。首差异从该次捕获中选取，包含原先全层观察器未直接配对的FFN0/13/39输出。

`v71-verify8-allffn-first-comparison.json`与`v71-verify8-allffn-attribution.json`确认：491/825/693/1030/1077/722六例首个FFN内部差异是router logits（分别1/3/2/4/8/4个元素）；当层输入、实际router权重、共享gate/up与down、专家ID均完全一致，随后6个专家权重发生差异并传播到routed/merge输出。98与858本轮40层FFN输入/输出均一致，双方各3个配对verify轮次hidden/logits也完全一致。不要把不同运行中825、98、858的一致状态当成恒定属性；各次实际batch均在捕获中记录。

`v71-verify8-allffn-router-shapes-di.json`及SG对应文件各执行64组配置，每组重复两次。相同实际目标输入与BF16权重，在两边原始M大小下重放；保留完整batch或清零其他请求行均准确复现实际router结果，两个容器全部配置逐项一致。因而上述六例router首差异得到GEMM形状因素的直接证据，不能通过改变拒绝规则或擅自提高计算精度来冒充SGLang对齐。

首轮825的prefill末端另用完整checkpoint BF16 `head.weight`重放：两容器各9组配置、每组两次，结果一致。M=4完整复现DI，M=2完整复现SG，重现18个logit差异；目标hidden和权重固定，其他行清零。摘要`v71-verify8-replay-summary.json`。这些均为数值归因，不是性能测量或新生产策略。

全40层捕获本轮64题DI/SG也均62分，64个最终答案相同，完整token一致39题；配对verify20轮。生产plugin/adapter仍未修改，现有完整112+16及功能、性能记录仍对应同一代码。后续性能工作集中到保留完整logprobs和实际argmax契约的融合，不以缩小prefill预算、改router dtype或改变拒绝判定来提高表面一致率。尚未将整个任务标记完成。


## 2026-10-29 v72 融合 greedy 采样与整模型回归准备

v72 保留 v71 的 C2、BF16 producer、Engram lookup 恢复及 adapter b603dbc，仅将 greedy 采样的温度变换、分块统计、argmax/验证决策和完整 logprobs 跨步输出合为三个 Triton kernel。新建 `kernels/dspark_greedy.py` 和 `kernels/dspark_greedy_triton.py`，由现有 `greedy_sampling.py` 调用；原 `_emu` 保留作明确不支持契约的回退。非 greedy 路径不变，不删除 MTP pool 和后续 sampler 所需 logprobs，也不以改变拒绝规则获得接受率。框架绑定、加载顺序、source pin 和 vendor 版本不变。

冻结快照 `plugin-v72` 共131个运行时文件，manifest 与本地候选一致；未替换 canonical plugin。`v72-greedy-fusion-probe.json` 为独立硬件诊断，19组数值输入及6组变化输入 Graph 比较通过，覆盖真实缓存 verify logits、并列值、非有限值、空行、BF16、显式/隐式 read rows、无效草稿 token 以及跨步输出。实际 greedy 温度下所测 logits/logprobs 与参照逐位一致；温度1的额外诊断最大绝对差约1.91e-6，不能概括为所有浮点输出逐位一致。

隔离、预热并 capture 的采样耗时中位数：M=6、V=129280 时 Torch 0.168371ms，融合0.017568ms；M=48时 Torch 0.277055ms，融合0.113312ms。各为3组、每组50次 replay，此数字不是整模型延迟或端到端加速。

整模型计划使用独立 `di-v72-suite` 与 `di-v72-eplb-suite`：完整112+16题，CP8EP8/DP8EP8，目标/草稿 Graph，另复验变长验证与 EPLB。验收需保留109/112门槛、112个最终答案与两份SG参考等价、16次重复答案一致、无解析失败/截断、随机采样回退，并新增融合采样实际调用证据。通过后执行 boundedOFF 的同配置逐轮比较，最后分别抓 CP8EP8 prefill 和 DP8EP8 decode 八卡 CPU 栈 prof。35个脚本/固定输入的清单为 `v72-validation-input-manifest.json`；最终状态以 `v72-validation-pipeline-status.json` 及每阶段原始结果为准，排队不等于通过。


### v72 DP8EP8 首组整模型回归完成

`v72-dp-first-summary.json` 从8个rank的原始结果重算：完整112独立题109分，16次重复答案相同，重复完整token13/16；112个最终答案与SG DSpark及target两份参考全部相同，完整token分别90/112、78/112。无解析失败、无token cap，随机采样回退通过。主/草稿Graph各1608次回放；8个rank的融合调用计数均大于0、Torch元数据回退均0，这些计数是Python调用/capture而非Graph replay次数。plugin131与adapter199个冻结文件重新逐一匹配本地。CP8EP8及后续功能、接受率、性能尚未完成，不能将此组通过作为全部验收。


### v72 普通 CP/DP 验收通过，功能组合继续执行

`di-v72-profile/v72-accuracy-acceptance.json` 已由队列实际执行并通过。CP8EP8同为109/112，112个最终答案与两参考一致，16次重复答案一致；完整token分别75/112、76/112，重复完整token15/16。CP主/草稿Graph各322次，采样融合调用460、Torch元数据回退0。DP结果见上节。两组均包含完整长短题集及随机采样回退；尚不能声称全token一致或新版端到端提速。队列2045404已进入变长DSpark＋EPLB的DP回归，后续CP、逐轮接受率及prof仍待完成。

### v72 变长/EPLB 出现重复答案差异

两组功能模型任务均正常退出，但严格精度 gate 失败。CP8EP8为109/112、16次重复答案一致；DP8EP8为110/112，其中 structured-7 首次输出33（标准答案），重复输出41（两份SG参考均41）。首输出token为1671与3286，均接EOS，无解析或截断问题。不能因得分提高而忽略差异。`v72-feature-regression-failure.json`登记失败，原队列在功能accuracy gate终止，未启动新性能prof。

功能结构检查单独通过：实际query长度1至6，DP/CP混合长度批次144/209，rank-local重排16/4条，主/草稿物理专家392/136，地址稳定且逻辑计数匹配映射。这说明功能实际执行，不代表精度验收通过。四组BF16生产端实测均覆盖216个guarded Linear/rank，native调用全部为raw quant和BF16输出，见`v72-bf16-producer-coverage.json`。

隔离诊断目录为`di-v72-structured-eplb-diagnostic`和`di-v71-structured-eplb-diagnostic`。保留完整112+16负载和变长/EPLB配置，对该题及重复请求保存实际prefill40层边界、FFN路由和专家输出、head hidden/logits，并在同一logits上比较融合与原Torch采样。诊断包含同步，不用于性能；没有改kernel或放宽gate。队列2256468等待原队列2045404终止并检查八卡空闲后串行执行。具体原因待捕获结果，不先验归因为融合、EPLB或动态batch。

### 两版本诊断完成，分叉未复现

队列2256468的v72/v71两次完整诊断均正常退出，均109/112、16次重复答案一致；目标题首次与重复均41，未复现未插桩回归中的33/41。实际两次prefill采样在M=2和M=1时，完整logprobs及IDs均逐位等于原Torch实现。见`v72-structured-diagnostic-summary.json`。不能用这两次诊断的通过覆盖原失败。

`v72-structured-prefill-comparison.json`显示，两版本各自首次/重复的第一处已观察差异都在进入FFN0前：733/148480个hidden元素不同，max_abs=0.0078125；实际prefill矩阵M=58与29。跨版本同一次请求的FFN0输入、router logits、逻辑top-k IDs及权重、共享专家各边界完全相同，但routed输出不同。记录中的`route_ids`是EPLB重映射后的物理ID，不能把它们的差异直接当成逻辑专家选择错误。

下一轮`di-v72-structured-attention-diagnostic`保留同一完整负载，补存attention0的Q/KV投影、norm、RoPE、FlashMLA输入输出、Wv/O投影和实际position，并在40层FFN记录物理到逻辑专家映射。冻结runtime不改，12个诊断输入由manifest记录，manager2362364；它只在上一队列终止且八卡两次空闲检查后启动。实际首差异、专家重映射或合并数值原因仍需这些数据验证，性能仍未启动。

### attention 边界与两工具链 Wv 重放

manager2362364已完成并退出0。`v72-structured-attention-comparison.json`中，Q-A/KV投影最先出现3个BF16元素差异，但经过Q-B量化投影后Q完全相同，RoPE后Q与FlashMLA输出也完全相同；这一早期差异没有传播到attention输出。真正向后传播的是Wv：输入context、权重、position相同，M=58/29时输出61/237568元素不同，max_abs=0.001953125，经O投影变为733/148480元素差异。不能只拿第一个局部不等元素当成最终输出差异原因。

80组（两次请求乘40层）实际EPLB物理ID还原后均等于router逻辑ID。该证据证明观察到的映射一致，不替代移动后全部专家权重和scale的内容验证，也不证明routed输出差异仅是combine舍入。

`v72-structured-wv-replay.json`与`v72-structured-wv-replay-sg.json`分别在DI HIP7.2和SG HIP6.3工具链上重放相同保存张量：full58、清零其他行的58、仅目标29，每项重复两次。两个工具链结果完全相同；前两种逐位复现首次Wv，29行逐位复现重复Wv，完整重现61个差异。该项运行的是相同BF16 Wv数学路径，不是新一轮SGLang整模型或EPLB验收。未修改dtype、拒绝规则、prefill预算或生产代码。

原未插桩功能回归的33/41答案变化仍未复现；后续需核验相同router逻辑选择下routed专家输出的差异，不能用上述Wv证据宣称原失败已全部解决。严格gate保持失败，最终新prof未启动。

### 实际 EPLB 权重内容与固定输入重放

`v72-storage-diagnostic-status.json` 的 manager2413449 已正常退出0。对主模型384逻辑/392物理专家、草稿128逻辑/136物理专家，各取其第一层，在实际P2P重排前后逐个检查全部权重和scale字节；八卡共16份检查全部通过，所有逻辑专家及冗余副本内容一致。此结论只覆盖所选两层，不外推到全部43层。

在主模型重排前后，让八卡各自输入同一份已保存的29行BF16激活、逻辑top-k及权重，仅依新映射选择首个物理副本。八卡均出现49488/148480个routed输出元素不同，max_abs=0.015625；使用独立负载计数，不改变实际EPLB计数。权重内容检查通过而固定输入输出仍不同，说明还需分离专家计算和分组归并，不能仅凭映射正确宣称数值一致。证据为`v72-storage-diagnostic-summary.json`和各rank的storage JSON、routed replay PT。

该插桩完整题集仍为109/112，16次重复抽取答案一致（完整文本11/16一致），目标题41/41；未复现原33/41，不能覆盖原失败。下一轮`di-v72-eplb-contribution-diagnostic`、manager2462348在确认前一进程终止和八卡空闲后启动，增加实际每专家输出、加权gather及DeepEP combine边界的捕获。没有改生产runtime、权重或算子库，不作为性能验收。

### EPLB routed 差异定位到 BF16 分组归并，SG 库复放一致

manager2462348完成并退出0。`v72-contribution-comparison.json`比较29行×6个逻辑专家的实际独立输出：174对共890880个BF16元素全部逐位一致，174个路由权重也一致；每阶段额外1218个重复token/专家对逐位一致。按固定逻辑顺序以FP64一次求和，重排前后结果相同，而实际routed结果50437/148480元素不同，max_abs=0.015625。对实际捕获的八卡BF16 partial再求和，可逐位复现重排前、重排后的DeepEP combine结果。因此这一受控输入的差异定位到专家按卡分组、先形成BF16 partial再跨卡归并；不是这批输入的专家权重、scale、逻辑路由或独立专家GEMM结果损坏。FP64仅用于CPU分析，没有改变生产dtype。

参考SGLang `ep_moe/layer.py` 的groupgemm FP8 contiguous路径同样创建BF16 gather输出，再交给normal DeepEP combine。进一步在实际参考容器HIP6.3.26113、Torch2.11中，以其LightOp库对16组实际gather输入各重复两次：全部逐位等于DI捕获结果，见`v72-sg-gather-replay.json`。复放压紧有效down行并重建output_index，保留逻辑ID、权重、dtype和输出shape；它证明此gather数学路径与参考库一致，不是SGLang整模型、EPLB或跨卡DeepEP回归。第一次启动在库导入后的资源检查处检测到KFD owner而退出，未进入复放；retry1将检查放到库导入前，确认八卡空闲、无KFD owner后完成，未停止其他进程。

新一轮完整插桩诊断109/112、16次重复抽取答案一致、完整token11/16相同，structured-7仍41/41，见`v72-contribution-full-suite-summary.json`。原未插桩33/41未复现，也未捕获原失败logits；以上证明限定在固定routed输入，不能直接写成原答案分叉已修复。下一步需减少插桩并在原负载下保留实际分叉logits及批次/EPLB状态，核对临界token分数；最终接受率与prefill/decode prof仍未启动，严格精度门槛不变。

### 两轮低扰动完整复验及实际 logits

`v72-minimal-logits-status.json`的manager2513982完成两轮独立加载，均退出0。仅rank7在目标prefill的`process_sampling`返回后clone目标logits、token、输入/选中行和EPLB映射，阶段全部结束后才拷到CPU；没有逐层CPU同步，保留原功能观察器。两轮均109/112，112个抽取答案与两份原SG参考一致，16次重复抽取答案一致；完整重复token分别9/16、10/16。原始严格检查按相同条件重新执行，`di-v72-eplb-rechecks/v72-eplb-recheck{1,2}-accuracy-acceptance.json`均通过，其中CP沿用本候选已通过的原CP结果，DP为各自新跑结果。历史失败文件和总队列失败状态未覆盖。

structured-7仍均41/41。第一轮首次/重复的logit(41)-logit(33)为1.5/3.5，第二轮为2.25/3.25；不是并列值。每轮内部40层的15680个EPLB映射元素完全相同，跨轮有14227个映射元素不同。首次prefill有两个head行（58输入token），重复请求一个head行（29输入token）；各轮前后head logits最大绝对差约3.06/3.09。由此明确：这两轮首次/重复的差异不是两次请求之间发生EPLB重排，不能把跨轮物理布局变化的证据错误套用到同轮重复请求。`v72-minimal-logits-summary.json`保留完整分数、top8、batch、映射及logits比较。原33/41仍未复现，未宣称历史事件已修复。

补充的`sg-eplb-v72-reference`在参数校验处失败，尚未加载模型：固定分支明确不允许DP attention与bounded replay同时启用。后续`sg-eplb-v72-reference-retry1`保留DP8EP8、DSpark5、8冗余专家和Graph，按参考分支约束关闭bounded replay、使用static verify，EPLB每64个scheduler迭代检查一次，目标是实际覆盖参考重排。该计数不等于DI的256步，不能当作逐步完全相同的调度。与DI相同的112+16题集、token输入和评分器保持不变；SG源码和算子库未修改。它是精度/功能诊断，不是性能比较。

### 参考组合限制、逐轮接受率与新版独立 prof

SG retry1仍在初始化阶段退出：`eplb/expert_distribution.py::_SinglePassGatherer.init_new`的`stat`分支只处理DeepEP `normal`或`low_latency`，`auto`进入`NotImplementedError`。本轮需要prefill normal/decode low-latency自动切换，不修改参考源码、不改成另一套计算路径来声称对齐；这是指定快照下该组合的限制，不是“SGLang整体不支持EPLB”。两次失败的原始日志和参数均保存在对应目录，未产生参考模型输出。

`v72-acceptance-continuation-status.json` manager2604754已完成四个阶段并退出0：完整boundedOFF题集、verifier一致性、同前缀对照、拒绝决策核验。题集109/112、16次重复抽取答案一致、112个答案与相同boundedOFF SG参考一致，无解析/截断错误。该逐轮诊断不重新跑随机采样回退，回退由之前的完整基础/功能复验覆盖。

`v72-acceptance-comparison.json`由实际记录重算：DI5685/8090=70.2719%，SG5911/8365=70.6635%，差-0.3915个百分点。DI检查1618个有效固定五草稿轮，实际target token与接受长度规则零矛盾；用top3并列顺序代替真实选择会产生52个假不匹配。128请求中98个完整token一致；743轮具有相同前缀及anchor，其中666轮草稿相同、657轮接受长度相同，9轮不同均由实际target选择不同解释。15个SG未知target行都在已拒绝位置之后，没有将top-k顺序猜成真实选择。证据为`verifier-consistency.json`、`v72-off-full-prefix-comparison.json`和`v72-rejection-decision-audit.json`。这些数据不宣称所有token分叉消失，也不替代未匹配轮次的验证。

重新核验基础CP/DP、功能CP/DP和对应实际源码的`v72-rechecked-requirement-audit.json`通过，明确功能DP使用最新recheck2，历史失败仍保留。最新DP变长查询1至6、156个混合长度批次、16条rank-local实际重排，main/draft Graph各1520次；当前本地plugin131文件和新adapter199文件与这些运行记录一致。

在上述当前精度及逐轮决策条件通过后，manager2645058启动`v72-profile-continuation-status.json`，分别采集prefill CP8EP8（bounded replay开启）与decode DP8EP8（关闭，与SG支持组合一致），保持静态五草稿、无EPLB的既定公平性能配置；每项保留无prof测量和独立八卡CPU栈prof。历史33/41未宣称修复。性能数值和trace验证须等本队列完成，不能将启动写成通过。

### v72 性能、实际融合命中与本地 trace 完成

manager2645058四阶段均完成并退出0。`v72-profile-comparison.json`：prefill独立3次中位6.248264s，SG参考6.514072s（-4.0805%）；decode三组16轮窗口中位73.349115ms/轮，SG74.789800ms/轮（-1.9263%）。prefill8条、decode48条完整输出与参考全部逐token一致，八卡采集分别只含8个prefill步骤或5个decode步骤、无placeholder，均带CPU栈。SG性能是既有同输入参考，本轮未重新测量；本项关闭EPLB和变长验证，不外推功能组合的性能。

八卡40个prepare_input区间均为4kernel、1H2D、0D2D，CPU中位1205.6075μs，GPU kernel sum中位29.7555μs。`v72-draft-kernel-inventory.json`确认每卡五轮draft的kernel1800→1700，每轮少20个；partials/finalize/write_logprobs各25次，旧Torch argmax/log-softmax为0。新采样三个kernel的累计时长约0.50～0.51ms/五轮，旧argmax＋log-softmax约3.56～3.59ms/五轮；旧值仅为这两类kernel，不代表旧sampler所有操作总时长，也不是墙钟加速。

`profiles-v72/`七个产物已取回本地，全部大小/SHA256与节点相符。decode完整JSON117476686字节，prefill100ms视图35725819字节，prefill完整合并gzip350529340字节，decode完整gzip9909666字节；原始逐rank trace仍在节点。Perfetto解析decode1.525s、prefill片段1.223s，识别八卡与CPU/Python栈；仍报告slice_spill_overlapping_complete_event计数1152/7，未写成零错误。汇总入口为`RESULTS-v72.md`。历史33/41事件未复现，保留未闭合说明；没有因当前性能通过而删除历史失败记录。

## v72 Perfetto 事件与调用关联完整性复核

对本地交付的 decode 完整 trace 和 prefill 100ms 视图进行只读比较。原始 JSON 与 Perfetto 解析后的完整事件分别为 324278、104673 个；类别/名称计数一致，162290/85665 个 Python 事件的身份及父调用 ID 完全保留，111312/2064 个 kernel 的 correlation、device、stream 信息完全保留，Python 父调用引用没有缺失。decode 1152 条及 prefill 7 条重叠事件告警仍保留；嵌套显示可能增加轨道，不据此声称零解析告警或浏览器 UI 已验证。没有删除事件或调整时间戳。任务产物：`profiles-v72/perfetto-event-integrity.json`、`profiles-v72/complete-event-overlap-diagnosis.json`。

## v72 全43层 EPLB 字节核验与完整回归

使用冻结 plugin-v72 与 adapter-v66（b603dbc），DP8EP8、变长 DSpark、主/草稿 Graph、EPLB 间隔256/窗口64/每组8个冗余专家运行原始112＋16题集。核验主40层及草稿3层的四组专家权重和scale，每次实际P2P重排前后按逻辑专家匹配全部字节哈希；15744个逻辑专家层条目、16088个物理专家层条目一致，冗余副本一致，八卡存储地址稳定。主物理槽位改变15651个、草稿408个，16份rank本地重排记录均完成；累计校验1139942653952字节。原始前后记录在独立汇总脚本中再次按逻辑身份比较，不只采信布尔结果。

完整回归109/112、16次重复答案一致、112个答案与两份SG参考一致，解析或截断失败0；重复完整token序列10/16相同，query长度覆盖1～6，混合长度144批，主/草稿Graph各1552次，随机采样回退通过。structured-7首次/重复均41，41相对33的logit间隔分别1.75/0.75。首次捕获的40层映射与重排前一致，重复捕获与重排后一致；本次覆盖跨重排的重复请求，与前两轮映射不变的观察分开记录。两个head logits最大绝对差2.4453125，未导致输出分叉；同时存在批次形状差异，不单独归因于重排。

原历史33/41事件仍未复现及归因，不能标成已修复。字节读取与哈希含同步，只用于正确性，沿用独立无诊断性能结果。任务目录产物：`v72-all-weight-audit-summary.json`、`di-v72-all-weight-audit/all-weights-384-0-full.json`、`di-v72-all-weight-audit/all-weights-128-0-full.json`。55个产物共24595456字节已取回并逐文件核对；候选运行时代码与canonical plugin均未改动。

## v72 固定映射下捕获同批33/41分叉

新增诊断在原112＋16题集后保留实际EPLB布局，只在该诊断进程的后续对照阶段把两个balancer的重排间隔暂设为0，结束后恢复256；不修改plugin、adapter或上游源码。每rank分别提交1/2/4/8个相同题目或带邻题的请求，两种顺序各执行一遍。128个提交批次实际包含169次prefill，41批拆分，真实head行数覆盖1～8。每次prefill的输入、metadata、LM head输入、logits和采样结果都保存在原始包中，先保存后校验。

前两次插桩尝试分别因Sampler输入为Movable、误假设一次提交只有一次prefill而停止，未修改运行时来绕过问题。失败状态及报告单独保留：`v72-fixed-map-shapes-first-attempt-failure.json`、`v72-fixed-map-shapes-retry1-failure.json`。修正后的retry2正常完成，产生本节证据。

该轮原题集110/112，重复答案16/16一致，随机采样回退通过，解析/截断失败0；structured-7首次/重复均为正确答案33，而SG参考为41，所以参考答案一致性为111/112，原严格门槛未通过。不能因为总分增加就把此轮标成对齐通过。既有109/112通过记录仍按各自运行保留。

固定映射对照有304行目标题，17行选择33、287行选择41。同一实际批次里21对相同prompt出现不同token。具体样本为rank7、copies-m2-repeat0：两行各含相同29个token，q/k长度均29，实际head M=2；第一行33/41 logits为36.25/36.25，选最小token ID1671，即33；第二行为34.75/37.0，选择3286，即41。两行head输入5081/5120个元素不同，最大绝对差0.273193359375；logits最大差5.125。差异已存在于采样之前，但最早产生差异的层/算子尚未确定。

41组实际prefill拆分相同的重复对照，head输入、logits及采样全部逐位一致。64组重复提交中63组输出相同；唯一不同为rank7的8份相同题：第一次拆为6＋2，输出为33、41、41、41、41、41、33、41；第二次按8执行，输出为33、41、41、41、41、41、41、41。第七份题的同一prompt从子批次首行变为整批第七行，head输入最大差0.18603515625、logits最大差4.0。prefill分区相同不能独立证明所有穿插decode输入也相同；该项用于记录条件，不外推完整调度状态一致。

所有对照中映射保持不变；八卡主/草稿两组physical_to_logical、logical_to_physical及logical_count完全相同。SG指定容器在原参考环境下实际使用torch.argmax greedy分支，171次调用、483行真实DI logits复放全部与DI选中token一致，包括tie选择。仅复放greedy决策，不包含SG整模型EPLB、logit processors或跨TP同步。相关证据：`v72-fixed-map-shapes-retry2-summary.json`、`v72-fixed-shapes-reproduced-fork.json`、`v72-fixed-shapes-global-map-check.json`、`v72-fixed-shapes-sg-greedy-replay.json`、`v72-fixed-shapes-review.json`。

185个产物共271596052字节已取回本地并核对，运行结束后八卡空闲。下一步按此次捕获的布局定位前向计算的首个分歧，检查行位置相关副本选择与归约；尚未将其直接定为唯一根因，没有重新采集性能或宣布完成目标。


### v72 捕获布局逐层重放与副本选择对照

使用原冻结v72、新adapter-v66，通过上游实际权重shuffle恢复40层主模型和3层草稿捕获布局。主模型15632、草稿405个物理槽位发生改变；八卡映射校验与权重地址检查通过。两份29-token相同输入、只生成一个token，实际M2，无有效decode轮。两轮八卡每次记录600个命名边界；每卡690个张量叶子重复逐位一致，rank7最终hidden/logits/token与前一轮M2坏例逐位相同。

首次数值差异是第0层routed输出；输入token/位置/ngram、attention、mHC、逻辑路由及权重一致，共享专家输出一致。174个路由选择中22个物理ID不同，rank7 routed输出最大绝对差0.00390625，后续再次出现33/41。原选择→固定首副本→恢复原选择对照中，固定阶段八卡40层已捕获边界和logits全部逐位一致、均输出41/41；恢复阶段张量回到原值并再次33/41。布局和真实权重没有随干预改变；仅诊断过程替换物理副本选择，未修改运行时代码或canonical路径。

结果证明本例存在副本选择相关的因果链，尚需在本次精确输入上拆分专家GEMM、局部gather与跨卡combine。固定首副本会减少冗余专家利用，不作为生产方案，也不能等同于SG static策略。最新完整回归严格门槛仍未通过；本轮不是完整题集或性能复验。首次诊断缺InferenceMode、第二次诊断假设单次router调用两项插桩失败均保留，修正后才采集本节证据。

任务证据：`v72-captured-layout-boundaries-summary.json`、`v72-captured-boundaries-review.json`、`v72-replica-control-summary.json`、`v72-replica-control-review.json`；原始八卡张量保存在各独立任务目录，未进入仓库。


### v73 static/nearest 副本分配候选

v72确切坏例的逐专家记录已核验174个逻辑token/专家对、2784次实际专家输出全部逐位一致。按dispatch来源重建的BF16部分和与八卡combine输出逐位一致；参考SG镜像LightOp对原packed形状和索引的gather重放全部一致。差异来源是副本分配改变每卡部分和及其BF16舍入。该结论不替代所有target token分叉的定位，也不放宽完整精度门槛。

参考分支在DeepEP＋EPLB下默认static/nearest，而当前plugin继承DeepInfer逐token行的动态副本选择。v73候选在plugin新增显式策略，sglang_aligned默认启用static/nearest；主/草稿分组建表，真实shuffle后原地刷新，保留Graph地址。未更换adapter、vendor或canonical插件。代码接入后的验证结果如下，完整模型回归尚未完成。


### v73 参考表、Graph 和原坏例复验

对固定参考 `expert_location.py` 中六个实际函数体执行对拍：主模型40层、草稿3层，初始和实际捕获布局，8个rank及1/2/4节点的均匀拓扑，共12组静态表全部逐位一致。多节点部分仅为CPU分配表语义验证，不是多节点GPU验收。证据为 `v73-static-dispatch-reference.json`。

实际融合路由kernel的12组Graph探针覆盖主/草稿容量、rank0/7、1/7/58行，单张Graph原地切换输入和布局，共48次replay与预期一致、地址稳定。证据为 `v73-static-graph.json`，不将独立探针当成整模型Graph验收。

`di-v73-static-layout` 通过真实上游shuffle恢复原坏例布局，八卡两组映射均等于SG参考，地址稳定且每次更新计数增加1。两份29-token输入、每份仅生成一个token，重复两轮；分析按实际metadata排除placeholder有效性歧义，保留所有原始调用。16组检查中，相同输入和两次重复的全部已捕获40层边界、head及logits一致，均选择token3286（41），原33/41分叉消失。该题数学期望仍为33；此结果证明同输入不一致已修复，不把参考模型的错误答案当作任务正确。记录为 `v73-static-layout-analysis.json`，`full_precision_qualified=false`。

完整四组回归由manager2923406启动，依次为DP8EP8基线、CP8EP8基线、DP8EP8变长＋EPLB、CP8EP8变长＋EPLB。每组保留112道题、16次重复、29至23999-token输入及随机采样回退检查。功能组还保存真实重排后的静态表、验证原地更新和逻辑身份；后续以SG原函数复核。各阶段的逐题结果、主/草稿Graph、query长度和实际rearrangement记录分别验收，manager成功退出本身不代表精度通过。未修改canonical路径或冻结候选。


### v73 四组完整模型与重排静态表回归

manager2923406的四个阶段均正常结束，严格逐题门槛全部通过：DP8EP8和CP8EP8基线、两种并行下变长验证＋EPLB，每组109/112，16次重复抽取答案一致，112个原题答案与DSpark和target-only两份SG参考一致，无解析错误或截断；随机采样回退通过。记录为 `v73-matrix-audit.json`，不能把完整答案一致外推为token全部一致。

DP功能组实际query长度1～6、149个混合长度批次、主/草稿Graph各1448次，八卡共16次本地重排事件。CP功能组query长度1～6、205个混合长度批次、driver报告主/草稿Graph各334次、4次本地重排事件。每次真实shuffle后静态表更新、逻辑专家身份、表地址和权重地址检查通过；在指定SG容器执行原始静态映射函数，全部20份重排后表逐位一致，见 `v73-rebalanced-reference.json`。该CPU复核不等于SG整模型EPLB组合验收。

四组均实际命中每报告rank的216个BF16生产端Linear，native channel GEMM调用均由原始激活进入量化并输出BF16，旧packed兼容入口没有启用；这些计数覆盖Python forward与Graph capture，Graph replay另计。运行时133个plugin文件、199个新adapter文件与本地候选一致。原始逐题、来源、Graph和功能记录留在任务目录。

与SG DSpark参考的128个完整token序列一致数依次为99（DP基线）、88（CP基线）、82（DP功能）、79（CP功能）；重复完整token序列一致数为12/16、15/16、9/16、12/16。因此剩余token分叉没有宣称消失。后续manager3094739已启动双方bounded replay关闭、固定五草稿的完整同前缀逐轮比较，分离草稿变化、target选择与拒绝规则；该同步诊断不用于性能。最终v73 prefill/decode性能及新prof尚未运行。


### v73 匹配 boundedOFF 接受率与新版性能采集

manager3094739的完整112＋16逐轮诊断及三个分析阶段均正常结束。该轮仍109/112、重复答案16/16一致、112个原题答案与对应SG参考一致，无解析错误、截断或运行时源码差异。1629个有效固定五草稿轮接受5759/8145（70.70595%），参考SG实际1673轮为5911/8365（70.66348%），差+0.04248个百分点。此配置双方关闭EPLB和bounded replay，不能将相对旧一轮汇总数的变化归因于static修复；生成路径、批次和轮数并不相同。

1629轮均符合实际target token匹配规则，拒绝决策检查0不一致。875轮具有相同前缀和anchor，其中801轮草稿完全相同，790轮接受长度相同；另外11轮在首个拒绝差异处均对应实际target选择不同。SG拒绝之后17个tie行维持unknown，不用top-k排序伪造实际选择。128条完整输出中102条逐token一致，26条仍有分叉；该证据解释决策边界，不宣称每个上游数值来源都已解决。见 `v73-bounded-off-acceptance-summary.json`、`v73-off-full-prefix-comparison.json`、`v73-rejection-decision-audit.json`。

全部四组回归、重排表复核、boundedOFF整模型及拒绝规则门槛通过后，manager3137903启动新版分阶段prof/性能任务。沿用与SG相同的基线负载：CP8EP8 prefill为8×32768输入、输出1；DP8EP8 decode为48请求、65536上下文、输出512。性能配置关闭变长验证与EPLB；prefill bounded replay开启、decode关闭，与参考支持组合一致。每阶段先预热，再保留三个无profiler计时窗口及单独八卡CPU/Python栈trace。新结果尚未产生，不沿用v72数值宣称v73性能通过。

原坏例48个产物457830087字节、四组回归163个产物22995107字节、接受率57个产物8936960字节已取回本地并逐文件核对。四组归档首次从宿主读取root创建的provider文件遇权限错误，改为通过既有任务容器只读tar后成功，未更改文件权限或内容。完整token分叉的数值归因与新prof验收仍是未完成项。


### v73 新prof完成与全部26个共同前缀重算

三个独立无profiler窗口的中位值：CP8EP8 prefill 6.239596秒，对已有匹配SG参考6.514072秒，低4.21%；DP8EP8 decode 73.271876毫秒/轮，对74.789800毫秒/轮，低2.03%。负载分别8×32768/输出1、48请求×65536上下文/输出512，完整输出8/8、48/48与SG一致。SG未在本轮重新计时；变长/EPLB关闭，prefill bounded开、decode关。该结果不晋级其他功能组合。

40个prepare_input段每段4个kernel、1次H2D、0次D2D，CPU中位1189.247微秒，kernel累计中位29.836微秒；保留此前数量下降，v73无进一步计数下降。五轮draft每卡1700个kernel，对旧v71的1800；融合采样三个阶段各25次。原始trace、分析和复制校验位于任务目录profiles-v73，完整压缩trace保留；另提供decode完整视图和prefill100ms窗口。

Perfetto解析保留324266/102015个完整事件、Python ID/parent和kernel关联/device/stream，识别八卡及CPU栈；仍有1156/3条overlapping-complete-event spill记录，未声称零错误或浏览器UI验证完成。窗口保留事件原始时间和外层调用栈。

26个首次分叉共同前缀，主模型NEXTN0、8副本逐阶段重算，双方rank0已比较中间边界、head及全部logits逐位一致；双方各208个实际输出token与捕获一致。原始103文件125154235字节已拷回并校验。该对照同时移除了原批次和已有decode历史，因此不单独归因缓存或批次，也不抹去原完整输出的26个分叉。11个同草稿拒绝差异均有一边top1并列，另一边候选差为1～2个BF16 ULP；该事实不能替代首个数值算子的定位。

继续用原64个数学输入、主模型only、输出1复核首token即分叉的380例。记录分别为v73-profile-comparison.json、v73-prepare-summary.json、v73-draft-kernel-inventory.json、v73-cold-off-comparison.json、v73-cold-replica-audit.json、v73-residual-choice-analysis.json。生产源码、冻结候选和canonical路径未变；首token批次对照结果待产生。


### 原64题首token批次对照完成

DI与SG任务均正常结束。关闭DSpark、仅主模型prefill、每请求输出1 token，64题中62个首token一致。380例复现原DI token45 / SG token10318；1136例两边首token仍不同，但方向与原完整生成交换，不能称其原轨迹已复现。SG所有请求cached_tokens=0，不涉及已生成token的缓存历史。

380例：DI实际同rank批次为8请求/868输入token，SG本轮为2请求/137输入token，冷重算为1请求/62输入token。SG批次与冷重算的全部已捕获末行边界及logits逐位一致；DI末行第一个捕获差异为第10层attention输出，4088/5120元素不同，最大绝对差0.017578125，最终logits最大差2.0。它证明无decode历史也能产生该例分叉，尚未定位整个prompt最早差异，因为此前只捕获末行；不能直接把该层attention核定为根因。

正在补充di-prefix-span-v73：同进程先8份冷前缀，再原64题批次，记录目标全部62个输入token在161个边界的切片，查更早token是否先发生分歧再经attention传播。此诊断不修改生产值，不替代缓存verify差异的后续核验。

53个批次诊断产物共9630926字节已取回并逐文件核对。比较脚本首次使用错误的旧结果文件名，修正为唯一rank结果路径后分析成功；没有因此重跑GPU。证据为v73-batch-first-comparison.json、v73-batch-first-local-copy-manifest.json。


### 全62-token边界与既有router证据对应完成

首轮di-prefix-span-v73因观察器假设固定868行而停止：第二阶段实际调度426行，原始失败记录保留。retry1根据实际input_ids和selected_token_indices定位目标区间及head行，不干预调度；先原64题批次、后8份冷前缀。该次完整运行退出0，所有161个边界均保存目标全部62行（head仅目标1行）。

最早观察差异位于第9层FFN输出，即DI第10层attn入口hidden：零起始第60个输入token有8个BF16元素不同，max_abs=0.0009765625。末行到第10层attention才不同；原先只看末行会把已传播的差异当作起点。实际批次868行/目标173:235，冷输入62行/目标0:62；批次首token45、冷token10318。新批次的全部末行边界及logits与本轮独立batch-first捕获逐位一致，全部161个完整前缀边界及logits与v71实际868行捕获逐位一致。

进一步直接核对新FFN9输入/输出与旧router专用捕获：新batch和cold输入一致，分别等于旧DI/SG真实router输入；新两侧FFN9输出分别等于旧DI/SG输出，旧两侧router权重一致。已存档的两容器受控形状重放对该输入均通过：M868和M137、保留/清零其他行、两种mm入口、各重复两次均复现各自实际router输出（仅1个router logit不同）。这把新版380例连接到已有batch-shape BF16 router舍入证据；没有把旧实验写成本轮重新执行，也不外推其他缓存verify分叉或修改生产dtype/拒绝规则。

证据：v73-prefix-span-retry1-comparison.json、v73-prefix-router-evidence-link.json；包括失败和成功阶段的86个原始文件共315421256字节均已取回并逐文件核对。下一步聚焦其余同前缀cached verify差异，保留11处实际target选择差异记录；任务整体尚未完成。生产plugin/adapter与canonical路径未修改。


### v73 后段缓存差异定位到主模型 attention

本轮11样例补采与受控重放已完成。8例首处router差异在相同输入/权重下，用各自实际矩阵尺寸在DI/SG容器各64组配置、两次重复均逐位复现；2例prefill head差异也在两容器各12组配置、两次重复全部复现。仅支持这些已捕获prefill差异的形状归因，不外推后段缓存数值。证据为 `v73-verify11-replay-summary.json`。

随后对825、1030保留原64题负载，捕获实际主模型Graph的160个层边界及router输入/logits。两边任务退出0，DI74、SG73个捕获，按相同生成前缀和相同causal query部分严格配得68组，6个DI捕获没有对应，未强行比较。825先有16组边界完全一致，anchor155的DI Graph为30行；anchor157转24行时，第2层attention输出首次不同，SG为36行。1030先有19组边界一致，anchor193为DI30/SG36行；anchor199转DI24行后，也首次在第2层attention输出不同。两例该处最大绝对差均0.015625。记录为 `v73-verify2-graph-layer-comparison.json`、`v73-verify2-graph-first-summary.json`。

这定位了差异边界，尚不能证明Graph缓存有错误或证明唯一原因是GEMM尺寸。补充任务di/sg-attention2-graph-v73在相同负载记录第0/2层Q投影、实际FlashMLA输入/输出、被引用cache页、Wv和输出投影，继续区分计算形状与缓存内容。观察器只在任务目录，不改生产值或已冻结源码，结果不作性能测量。

安装页已将当前验收组合更新至plugin-v73＋adapter b603dbc；配置页增加变长DSpark、EPLB实际启用参数。节点旧默认入口未切换。Python3.12 `ci/l0_gate.py`检查97个Python、26个Markdown、94个链接、36个native来源，0失败；暂存/未暂存diff检查通过。没有新增单测、提交或推送。


### Attention shape replay and canonical-layout candidate (2026-10-29)

The initial SG attention2 observer missed the root flash_mla export and failed; retry1 fixed that observer and completed. For case825 anchor157, actual DI/SG Q agreed bitwise and the first difference was layer2 FlashMLA output. With identical captured DI Q, KV and valid lengths, M24 reproduced actual DI output; M30/36/48 reproduced actual SG output on the four common causal query rows. Two repetitions agreed; layer0 agreed at all sizes. See v73-attention-shape-cross-di.json. This proves size-dependent native attention numerics for this boundary, not every cached fork.

SG cache pages read after sampler/finalization were invalid for offline replay; these snapshots do not show model cache corruption or model NaNs. The controlled result uses DI pages validated by exact actual-output replay. The completed attention3 diagnostic changed scheduling, matched12 same-prefix pairs, and first differed at layer6 for825/layer21 for1030. It did not reproduce the original layer2/20 boundary. The subsequent pipeline replay stopped at its boundary precondition and produced no successful result.

Upstream main2f4df1a includes DeepInfer PRs5-8. Final layout candidated636aab builds on it, deletes old forwarding modules and requires12 paired plugin import/guard migrations. This layout commit is not merged upstream; numerical fusion06b45f0 is excluded. Frozen plugin-v74 has133 runtimefiles, adapter-v74 has193; all uploaded bytes verified. Original112 cases+16 repeats and scorer bytes are unchanged, diagnostic imports migrated. Four serial model/feature regressions started; v73 evidence does not qualify v74.
