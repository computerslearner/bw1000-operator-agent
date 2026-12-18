# Codex 项目交接档案：毕业设计（BW1000 算子优化与 Agent）

阶段 H（2026-12-18）已完成服务问题隔离，未发送新的真实 repair 请求，也未启动 GPU/完整实验。只读诊断确认健康与生成配置共用 `http://62.234.219.72:8003/v1/chat/completions`，retry-01 的 LayerNorm/MatMul 历史请求均为 `model_result_unknown`/`HTTPError`，归类 `model_service_failure`；缺失的 HTTP 状态、响应哈希、错误体和请求 token 保持未知。服务器无卡 mock 已在独立 `controller-v2-model-service/mock-01/src` 源包中绑定 retry-01 的 `controller_v2`/性能修复依赖，H2 v2 的 7 个 fixture 全部 `synthetic_fixture=true`、`model_requests=0`、`device_runs=0`：LayerNorm/MatMul 合法候选进入 binding/compile/correctness/pair，但 fixture 反馈 `0.952×`，`performance_gate=false`、`performance_promoted=false`；HTTP 500→`model_service_failure`，错误 schema→`generation_schema_failure`，threads-only/semantic-change/duplicate schedule→`model_rejected`。`analysis.verify_h2_mock` 断言通过。H4 `retry-02-gate` 明确 `model_health_pass=true`、`generation_schema_pass=true`、`endpoint_available=false`、`real_repair_allowed=false`、新增真实请求数0；不要重发旧500，不要把 synthetic/health 200 当真实性能。H2 代码提交 `6f04dda`，H 文档/索引提交 `a3a272f`，分支 `codex/raw-g0-agent-study` 已推送。

第二阶段控制器补齐已在提交 `cca7f51` 完成：严格 lineage 与 Proposal/semantic/execution 绑定、硬件证据来源契约、`bind_candidate` 编译前入口、G0→Feedback→F→Repair 父版保护、独立失败分类、分段成本和 fail-closed 早停；48 项相关回归全绿，模型请求/设备运行均为0。离线证据入口为 `流程/实施证据/多算子优化平台/engineering_workflow/operator_skills/all_v2/controller-v2-engineering-closure/stage2-offline.json`。服务端生成端点仍有历史 HTTP 500，因此第三阶段真实 probe 和完整实验均未准入。

服务不可用时的可恢复工程已补齐：`agent/repair_runner.py` 的 pending/unknown/HTTP500 状态不可自动重发，`generation_recovery_gate` 要求独立完整 `generation_response_v1` 回执后才允许真实 repair；`agent/hardware_evidence.py` 绑定 BW1000 `run_id`、PCI、镜像、shape、dtype、layout、grid/block/tile、每线程工作量、动态 LDS 和资源来源，预测不能标测量；`agent/mechanism_catalog.py` 按登记形状和证据 hash 提供只读机制目录，ReduceSum 无反馈时保持 G0。`recovery-cost-report.json` 分开 formal/historical/synthetic/real_device，`recovery-dry-run.json` 已输出 blocked 原因。当前仍 `model_requests=0`（本阶段）、`device_runs=0`、`real_repair_allowed=false`；没有完整 generation 回执前禁止编译、上卡或重发。

阶段 0 只读检查已完成并封存于 `controller-v2-engineering-closure/stage0-check.json`：8 张卡 live/registered PCI 映射一致，86/b8/bf/9e 空闲，镜像 digest 存在；generation URL GET 返回 405/Allow: POST，未产生 generation_response_v1，新请求数0，旧两个 HTTPError 仍不可重发。当前执行口径为 single-researcher engineering evaluation；`formal_performance_eligible=false` 只记录没有外部盲评集，不阻塞工程测试，也不能写成导师独立复核。阶段 1 离线回归已通过，但阶段 2 未准入。

随后仅派发一次 LayerNorm generation probe（新 request_id、parent=F），证据在 `controller-v2-engineering-probe-01/layernorm/`。服务返回 HTTP 500，分类 `model_service_failure`，request/error-body hash 和状态已保留；没有 response/model/usage，不重试，不派发 MatMul，不编译、不上卡。`controller-v2-engineering-probe-01/summary.json` 明确本轮 model_requests=1、GPU=0、候选=0，F 保留，阶段 3/4 停止。

只读服务日志显示 qwen-vLLM/xgrammar 在 structured-output grammar 编译阶段报 `minItems is greater than the number of prefixItems`，不是代理或模型进程退出。新增 `agent/schema_compat.py` 对数组 schema 做递归 fail-closed 检查和最小 typed-items 变换；`controller-v2-model-service/diagnostics-01/schema-fix-01/schema-fix-evidence.json` 记录旧/新 hash、字段路径和未发送标记。controller-menu 无模型候选路线已按用户要求停止，不计入优化收益。

schema 修复后的唯一 LayerNorm probe 返回 HTTP 200 和完整 response hash/model/usage，但 Proposal 仍被嵌套契约拒绝：`edits=[{}]`，`resource_prediction` 缺少 `source=prediction`。原始 response、request、状态和 `controller-verdict.json` 保留在 `controller-v2-engineering-probe-02/layernorm/`，分类 `generation_schema_failure/controller_rejected`，未进入 binding/compile/GPU；不再重试，MatMul 不派发。

阶段 0/1 已停在本地协议层：主配置/source_campaign 的主路径使用 response_format_v1；posterior 后验入口为 `analysis/engineering_repair_probe.run -> validate_generated_proposal`，通用 fail-closed 接口为 `agent/posterior_validation.validate_model_proposal`。31 项 focused tests 全绿；compact_vllm_json 仍存在于若干历史 adaptive/raw 入口，未在本阶段扩散修改。

adaptive-04（2026-12-18，已结项）只做针对性独立复核，不发模型。LayerNorm L02 两个既有候选独立配对 `2.7543×/2.5760×`，MatMul L02 `64×64×16` 候选两次独立配对 `2.4404×/2.4532×`，IQR 均合规；ReduceSum L01 离线 review 判定无新机制族，未发请求。MatMul 两次独立配对和第二类算子 LayerNorm 均通过，完整冻结实验资格门槛满足，但没有自动启动下一轮或冻结。证据入口为 `流程/实施证据/多算子优化平台/engineering_workflow/operator_skills/all_v2/adaptive-04/adaptive04-summary.json`。

adaptive-03（2026-12-18，已结项）已完成 LayerNorm L02（2048×4096）、MatMul L02（1024³）的 G0 与各两次结构化模型请求，并完成 ReduceSum L01（512×4096）G0 与两次模型请求；固定 PCI `0000:86:00.0`、CPU16、registry hash `c7c8e7e2…abf21b8`。MatMul 首轮 `64×64×16` 候选相对 G0 `2.350831×`、最大相对 IQR `4.62%`，仅为筛查保留；第二轮正确性失败，尚无独立确认。LayerNorm 两轮因 graph schema 控制器错误 `replay_blocked`，不计收益。ReduceSum 两候选均正确且图不同，相对 G0 `0.960736×/1.000000×`，均回退。累计6次请求输入20201、输出3137（思考2298）、服务203.539秒，候选进入计时率50%。未达到完整冻结实验门槛，生产未变、未启动 adaptive-04、全量、消融或替换。证据入口为 `流程/实施证据/多算子优化平台/engineering_workflow/operator_skills/all_v2/adaptive-03/adaptive-03-summary.json`；服务器原始目录为 `shape-search/results/matrix-exploration/raw-g0-01/adaptive-03`。

adaptive-03早期离线搭建、正式 runner registry 诊断、旧7次准入失败和控制器阻塞回执均保留在同一证据目录；不要把这些失败归为算子或模型失败。

adaptive-02第二轮结构化决策小试已完成，详见[文档](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#第二轮结构化决策开发小试-adaptive-02)。仅三点同卡86:00.0、CPU16，先离线回放adaptive-01六条，再4次新模型请求：MatMul历史32×32×16首轮0新请求+第二轮1次；LayerNorm两次；ReduceSum一次同图早停。输入5856、输出2073（含思考1532），141.02秒。LayerNorm首轮完整行缓存对G0/A独立1.774–1.786×，保留该点研究候选；相对F约1.0007筛查低于3%未确认，第二轮对首轮退化。MatMul约0.985×G0且二轮数值失败；ReduceSum同图回退。choice联合约束已从138组压到最多12个，非目标回退G0。原始证据adaptive-02，未生产替换、扩形状、消融、封存或追加实验；当前可继续从该分支审阅，但不自动跑新轮。

最新授权的三点adaptive-01开发小试已全部完成，取代下文旧停止状态，详见[结项](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#硬件感知自适应多轮-agent-三点开发测试)。从5247420增量构建，首版042adc3。只用cooperative-01标准A真实G0，MatMul L01、LayerNorm L03、ReduceSum M03各两请求，共六次；三题均保留G0，没有新候选晋升。实际9406输入/4011输出（含2298思考）、254.63秒；旧实际6次352.70秒和有效5次279.75秒分列，不作端到端节时声明。首次Path/receipt适配错误发生在零请求时，adapter1仅接口更正，原件保留。三次准入等待失败后，用户通知新窗口，按正规八卡准入在86:00.0恢复剩余两题及一次MatMul F补核，window-resume2返回0。F三窗对最终G0速度比0.73339～0.73450×、最大IQR0.371%，稳定判负；旧42.70μs噪声不作胜负。仅目标计时，完整契约22/22/26项验对。后续纯离线修复分开host tile/核体、只保留验证父版桥接、拒16线程Wave64方案，真实两条回放零新增请求/编译/跑卡，不混入性能。19项相关回归通过。生产未改、不提议消融、不追加实验，无运行或等待。原件shape-search/results/matrix-exploration/raw-g0-01/adaptive-01，closure SHA-256为27bfdd67522048ebcd077fb027db2e0809c5232ebaae2294fd06ffb5a58de018，本地adaptive-shapes.csv/adaptive-summary.json及证据归档见索引。保护主工作区并发改动。

2026-12-17 新授权的协同改造随机筛查也已结项，当前有效停止安排见[协同结项](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#生成与优化协同改造的一次随机筛查结项)。固定MatMul S01/L01、LayerNorm M04/L03、ReduceSum M03/L01，A标准新生成+冻结f1daf25 raw_last，B紧凑协同。20次实际请求。A3/3生成交付；B MatMul修复后numeric_fail、ReduceSum修复响应截断、LayerNorm因控制器中断无持久响应，均未进入优化。A真实schema只有hypothesis/body，适配器误拒已复用原响应更正，L01额外第二条不编译不择优；状态机漏调生成修复也在原预算恢复。原回执与adapter1/2/3修正均保留。节时不可判，上限条件未达，方向关闭，不再追加或提议消融，不动生产。旧M03单点仍保留。原件在shape-search/results/matrix-exploration/raw-g0-01/cooperative-01，closure.json封存，无运行/等待进程。

2026-12-17 后续授权的最后限额验证已结束。独立分支 codex/raw-g0-agent-study 预登记后回放上批 11 条，再以 B-only 跑 MatMul M03、LayerNorm M03、ReduceSum M04，每形状恰好两请求，共六条。combined-02 冻结交付同卡重测为 F，旧中位数未用作胜负。MatMul 候选 d7dc22d13be3 通过对 F 独立三窗 1.08340～1.09029×，仅保留该点源码与证据。其他两题没有正确候选。A 交付口径不可直接对齐，20% 节时条件不可判。生产未变、支线不整体晋升，本次到此结束，不自动追加实验。原件在 shape-search/results/matrix-exploration/raw-g0-01/last-check，当前无运行或等待任务。见[去留记录](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#最后一次限额去留验证)及 raw-last.csv。

2026-12-17 用户要求先做多算子多形状可行性测试，暂不做消融。独立分支 `codex/raw-g0-agent-study` 的 `agent.raw_smoke` 已完成 MatMul、LayerNorm、ReduceSum 各两个形状，11 次真实请求，无运行中或等待任务。新卡 0000:86:00.0 已重测三个历史 contract G0，未用轻量生成。三项有正确候选，只有 MatMul M03 首轮初筛 1.278×，其余保留 G0。旧 ablation 断点保留，不自动恢复。见该分支的[小试记录](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#多算子多形状可行性小试)及 `raw-smoke.csv`。服务器证据为 shape-search/results/matrix-exploration/raw-g0-01/feasibility。ReduceSum 首轮 x/y 与包装 X/Y 的歧义单列；M03 模型的 16 块说法错误，实际原图 512 块，占用率未知。

## 分轮提案与完整复核

[M04 生成与交接小试](../../tasks/plan.md#bw1000-小试结果)已结束。新生成的两份正确 G0 在专项入口无法直接识别，换入共同框架后目标设备图和可编辑程序一致。没有修改默认配置或启动新三轮。下一步先让专项入口保留真实 G0，回放 15 份历史交付后再考虑共享首轮的有反馈与无反馈对照。证据位于服务器 `matrix-exploration/g0-guidance-pilot/`。

study-01 全部完成，continue-search.log 为 completed search。`analysis.study_results` 已逐轮复算 15 个起点及 6 对共享首稿，主要判据 2/15、共享首稿 0/6，没有任何目标达到 2/3 的重复性要求。按原停止规则暂停扩大模型调用。每题三个 G0 源码不同，但目标形状共同框架设备图相同，不能把它记成异构算法起点泛化成功。[完整解释](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#十五起点与共享首稿复核)。本轮服务器任务均已完成，无需继续等待或重发。保护本地尚未提交的 operator_queue 相关改动，它们未部署到本批实测服务器。

2026-12-16 [整版复核](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#最终整版结果)完成，combined-02 六窗 92/100，transfer-on-9e 三窗 46/50。transfer-03 中断记录保留，已停其空闲等待进程。study-01 的 15 份首稿均已派发。继续核对 continue-starts-b.log 和 continue-search.log，六窗和迁移已完成，无需重发。

[研发试验](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#分轮提案与归因实测)第二批过门禁，27/30 个新图计时。融合 M04 后续轮次对首轮的三窗最小增益 6.04%，与无反馈同图。原始证据见[索引](../../流程/实施证据/README.md#三轮探索与整版复测)。目标模块为 combined-02，首轮迁移 transfer-02 需保留其数值失败。transfer-03 修复后单列。发生负载争用时按原 PCI 恢复，先查 continue-six、continue-three、continue-starts 日志和对应派发回执，禁止重复派发。study-01 按预注册起点顺序生成，已确认截断允许在原预算内修复，未知状态不重发。

## 2026-12-15 六目标单核搭建

用户要求先搭建，再完整测试。[单核入口与边界](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#六目标单核工程搭建)已接入 shape-search，代码 `498d666`。42 项离线回归通过，六个目标的 17 个映射变体和人工结构改写仅验证了源码与配置。未派发模型或启动 GPU 试验。保留 matrix-feedback 冻结版与 93/100 历史验收。新开发批尚未开始，多发射、工作区和全量迁移不能记为已完成。

## 2026-12-15 M04 分支首测

[单核开发结果](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#m04-单核探索)。T01、T02 已复算与编译对照，T03 至 T05 已打通 M04 单核、探索父版和同卡配对 Profile，仍需补齐检查项。固定对照及三轮均未晋升。7 次模型请求已结束，未启动 30 次开发批。继续用下文 matrix-feedback 冻结清单。第二轮曾继承较慢父版但重复提交，下一步优先约束修复目标与实际改动，验证断点恢复和盲组隔离。

## 2026-12-15 三轮算法探索方案待实施

[实施方案](../../tasks/plan.md#三轮-agent-的算法探索与验证计划)与[清单](../../tasks/todo.md#算法探索实施清单)已登记。本次只做规划，未改源码、未运行模型或上卡。下一步从 T01 只读复核九份矩阵响应与历史 30 份源码决策开始，随后隔离编译错误和 M04 主区与边缘耗时。工程对手沿用下方冻结版，研究对照另用独立验对的 G0。新协议与开发放行条件须在试验前冻结。

## 2026-12-15 三个矩阵形状增量试验完成

[实测与下一步](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#三个矩阵形状的增量试验)。最新开发清单在 shape-search/results/matrix-feedback/frozen/release.json，SHA-256 `d4cda1bd8509cebf297a5dcaf712c97fe44cd52a0c4c8ecc1a4214ca5737d8fb`。6 号卡，M04 采用固定 BK16。三个形状均未超过 1.5×，无后台实验。保留九次请求和两次独立重放，后续协议变更另建试验。全量成绩暂不更新。

## 2026-12-15 首批恢复与模型核体确认

最新[开发候选](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#历史分支恢复与融合-l04-试验)在服务器 shape-search/results/body-diagnostic/frozen/release.json，摘要 `797f2ec66a3ba0af33282a52bdbde9da7c979560178022d5f01767c61d92cd90`。7 号卡历史固定分支三项已恢复，5 号卡融合 L04 单级暂存改写已合入，后两轮未再提速。无后台任务。旧全量仍为 93/100。后续须用新记录验证非方形分块、普通 L01 和 M04。真实计时镜像见主文档，通过进程级 HLK_SCORING_IMAGE 绑定。不得重用旧三轮的输出目录。

## 2026-12-15 复测后的下一阶段设计

[改进方案](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#六窗验收后的改进方案)已写入主文档。本次仅复算历史记录并制定方案，未更换交付版本或启动新实验。下一项为候选归属、重放校验和 A 批历史候选复核。新旧测量和研究对照须分开记录。

## 2026-12-15 六窗全量复测已结束

已合并三处胜出核体并完成 100 个形状的[同卡验收](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#合并版六窗验收)。6 号卡 results/body-acceptance 保留冻结版本、60 份主测及 60 份对照。Add+ReLU M01 参考端波动复核单列，主测 93 项通过。无后台任务。

## 2026-12-15 核体改写实卡复测完成

已在 6 号卡完成两组五个目标并复算，队列结束。详见[五项复测](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#五个目标的同卡复测)。保留独立候选与同卡证据，旧的离线断点已过期。下一步合并并做完整回归，勿把本轮结果直接加到历史达标数。

## 2026-12-15 首批核体改写待实卡

见[断点与恢复入口](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#首批模型改写与断点)。服务器 shape-search/results/body-search 保留 14 个模型回执，已完成离线检查和 4 次修正。25 次准入失败，未跑新候选。下一项从 layer feedback 进入设备阶段，复用原请求预算。没有后台任务。

## 2026-12-15 十算子源码对照

已核对主测 30 份反馈请求及 20 份父版与交付源码，见[改造方案](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#从调度选择到核体改写)和[证据索引](../../流程/实施证据/README.md)。本次只分析与设计，未更改搜索策略或重跑性能。下一项是让模型看到并能改写当前形状真正执行的函数。

## 2026-12-15 继承优化和三组对照完成

见[主测与补测](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#继承最优版本的三组对照)。shape-search/results/inherited-search/controlled 的主测、重新校准、独立复核、迁移、归一化补测都已结束。PyTorch 严格超过 1.5 倍为反馈 92、无反馈 93、固定 95。只有 3 个形状在同组首轮后继续取得可确认的改进。主动探索补测六项增益单列。维持旧证据，避免重复派发。未证明反馈优于固定策略。保留方向、reduce_replay 和第五周学习资料。

## 2026-12-15 调度选择直接对照

已完成 [十算子逐形状调度](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#逐形状调度与自主性对照)，搜索 90ec891，复算 07efb91。服务器 shape-search 的 results/paired-schedules 复用上一批 G0，独立于原始自由补丁结果。主测模型合并候选 59 项稳定获益，36 项双达标，整版回退后分别为 53 和 32。固定策略同为 59 项，双达标 38。直接比较 79 项相同、10 项持平、模型 3 胜 6 负、2 项不稳定。模型未显示整体优势。后续须冻结新几何和不同起点，研究模型能否提出固定调度集合外的机制，保留等预算对照。没有导师盲评，未判断本人掌握程度。

## 2026-12-15 全量开发测试完成

[十题结果](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#十算子完整开发复测)已由 0cb220f 的复算脚本检查。十题 100 形状，PyTorch 达标 74，G0 稳定获益 5，双达标 2。独立 MMAC 七项获益单列。服务器 shape-search/results/all-v2 主队列、补测和独立比较均已结束。历史中断记录保留，勿重新派发。工程下一项是将 MMAC 固定规则接入模型可选动作，并解决 LayerNorm、ReduceSum 无有效候选问题。用户学习状态未知，可先解释同一 MatMul 对两个基准的差异。保留接手时的方向内容和两个未跟踪 reduce_replay 文件。

## 2026-12-14 十算子完整开发复测

[批次说明](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#十算子完整开发复测)对应 shape-search 的 results/all-v2。已提交 f018ee2、66b6c43、9648060、6b684bf。服务器有串行模型请求和设备准入队列，接手时先核对 generate.log、progress.json、queue.log 与实际进程，避免重复派发。results/reduce-crosswidth 的 CPU、静态和历史回放已归档，开发面板实测仍须准入。方向下用户内容及接手时已有的两个 reduce_replay 文件均保留。本人掌握情况未知，可先解释不同 FP32 归约树为何可能同时接近 FP64 却互相超差。

## 2026-12-14 ReduceSum 新源码与行数复测

[新 G0 与扩展测试](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#reducesum-新源码与扩展行数复测)在 shape-search 的 results/reduce-general 完成。19d6fa8 完成编译点适配与扩展门禁，G0 b1988329c563，补偿版 bdbc905694ef。四项稳定获益。4096 行原 G0 超差，不报加速。作业已结束，方向下原改动未动。工程下一步验证新列宽和独立输入。本人掌握情况未知，可先解释 G0 一致性与 FP32 参考误差的区别。

## 2026-12-14 ReduceSum L04 保序归约

[保序归约实测](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#reducesum-l04-保序归约)在 shape-search 的 results/reduce-order 完成，代码 3f7f9a2、45ae3c0。模型版 436df802b43d 通过独立开发复核，固定版最终设备图相同，未证明模型独立增量。保留此前全部版本。测试已结束，方向下用户改动未动。下一步迁移保序规则到不同生成起点。本人掌握程度未知，可先解释 XOR 64 与 Wave 内合并的顺序。

## 2026-12-14 ReduceSum V3

[硬件诊断和组合实测](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#reducesum-v3-硬件诊断与组合搜索)在原 shape-search 的 results/reduce-v3 完成，4d762de、fc3f41f 已推送。两臂同轮找到 L02 dual_v2_t256，专项约 1.03×，整组未过，保留 3fb029cf23a2。未推进其他算子，所有本轮作业已结束。方向下原修改未动。工程下一步分离 L04 归约次序和加载策略。本人学习状态未知，可先用 L02 解释专项与整组噪声门槛。

## 2026-12-14 ReduceSum 精简反馈

[三轮机制切换](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#reducesum-精简反馈与机制切换)在原 shape-search 的 results/reduce-adaptive 完成。b8147ad 限三个反馈指标，沿用 4e06e6ccdb85 和 2ade38c6f859。两次模型与一次控制器，五分支持平，L04 pack4 拒绝。无新增收益。首次旧版对照不稳定，重新准入后持平。作业全部结束。

## 2026-12-14 ReduceSum 新生成起点

[完整复测](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#reducesum-新生成起点完整复测)在原 shape-search 的 results/reduce-endpoint 完成。149bef8 新 G0 4e06e6ccdb85、新组合 2ade38c6f859，与 3fb029cf23a2 十项持平，保留旧版。首次终验 M03 波动超限，独立同卡重测三项获益、双达标 1/10。L02/L04 两轮行分组正确但无收益，尚未证明 Agent 增量。作业结束。

## 2026-12-14 ReduceSum 三分支

[同提案预算对照](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#reducesum-三分支与模型对照)已在原 shape-search 的 results/launch-study/wide 完成。两组选中 3fb029cf23a2，新增 L01 pack2，保留 M03/L03。G0 获益 3/10，双达标 1/10。作业已结束。6689ec1 增加编译资源及修复旁支判定，独立目录验证。旧计划绑定旧源码，下一次实验另行冻结。

## 2026-12-14 ReduceSum 双行组合与启动器

4ebabf7、f19be20 接入 prepared 和多分支继承。原 shape-search 下 results/launch-study 的 start、confirmed、wide 对应新基线、组合和已冻结未执行的宽行计划。fcfc318e8d8f 对同路径 G0 的 M03 1.252–1.289×、L03 1.669–1.673×，其余持平。对 PyTorch 10/10、双目标 1/10。本轮无模型请求，旧留出仅作回归。见[数据](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#reducesum-启动路径与双行组合实测)。作业已结束。

## 2026-12-14 ReduceSum 宽行有限搜索与空核诊断

实卡版本 35d0945。固定和模型各三个提案，五次回退 L04 后重新验对，未新增稳定收益，保留 010515ec16a4。六个预登记开发留出全部回退通过。a273381 加固验收，版本 3 需新冻结。三个同卡进程的空核诊断显示 9/10 个原配置含分配耗时超过双基准目标。下一步独立核对 prepared launcher 和 ctypes，对两条路径分别复测 G0 与候选，主机收益与内核收益分列。L03 需拆分网格调度效应，L04 需核对流量和精度。全部作业结束，未推进 Softmax、正式盲评或多起点消融。见[结果表](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#reducesum-宽行搜索与调用成本实测)和[归档索引](../../流程/实施证据/README.md)。

## 2026-12-14 ReduceSum 逐形状先导完成

生成与质量入口 ee45cb6，逐形状先导 91b9b11。新 G0 b0cc7d0d5056 通过 26+170。固定搜索、两次真实模型排序均选中 010515ec16a4，只有 L03 每块两行，完整调用对 G0 约 1.2×，其余持平。六邻近回退 102/102。全部任务已退出。见[原始记录](../../流程/实施证据/README.md)、[表格及入口](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#reducesum-逐形状选择先导实测)和[未完成项](../../tasks/todo.md#生成-g0-后的优化改造)。该变换绑定一次生成哈希，单阶段三点都测，不能据此主张模型胜过调参。下一步增加独立机制、有限预算跨阶段挑战和预登记留出，保持双基准目标。

## 2026-12-14 优化模块改造设计

仅制定[方案](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#生成-g0-后的优化改造方案)，未改运行逻辑或新增跑卡。[R01–R12](../../tasks/todo.md#生成-g0-后的优化改造) 待实施。先复核 ReduceSum G0 的 L04 质量反例与旧评分回放，再做 M03/L03 无模型变换对照。此前 L02 配对虽全低于 1，候选相对四分位距 11.6%–20.4% 超限，按不稳定处理。后续将逐形状搜索、组合验收与同预算 Agent 消融分开。

## 2026-12-14 ReduceSum 重新生成与验收

独立生成两次，第一次交付在 v2 L04 超差，加入公开长行反例后第二次生成首发通过。G0 9f2c70bb6b86 经两个多轮预算后只有宽行修复版 93043b72125b 通过26项主检查，配对0/10达到1.5×，保留G0。两版各有同一行在两种流下与CPU FP32参考超差，附加检查168/170，同卡参考通过。严格验收未过。详见[逐形状记录](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md)及[证据](../../流程/实施证据/README.md)。本批作业已结束。

## 2026-12-14 Softmax 全自动验收

- 用户要求先完成 Softmax 各形状的全自动闭环与质量验收，暂停下一算子。登记父版闭环已完成，五次真实请求、两份有效候选、两次格式拒绝和一次重复补丁。两个有效候选均做两次 A/A 及三次独立全形状配对，未达每形状 1.5×，保留父版。父版与两候选各 170 项附加检查通过，合计 510 项。
- 固定旧镜像缺失已通过显式冻结可用镜像 `sha256:1dcedaa3229a479a7345d3ee014966b9c24fbdeeebb8dee572665eaf0cbbd67d` 解决。源码编译与设备包评分均在容器中，镜像、PCI、输入及 CPU16 绑定。新增镜像切换拒绝与严格目标传递，55 项 Linux 回归通过。附加验证经历参数、模块路径及 4 GiB 内存限制修复，原始失败记录保留，数值协议未改。
- 历史生成 G0 交接已验。原生成任务 `20261212_200230_603609_8b4edf`、源码 `c61eb2b54f8c…`，交付谱系和哈希已核对，未重生成。v2 新候选 `1747d41e512d…` 已在隔离环境通过 26 项检查。第一轮 G0 闭环两请求、两补丁均数值失败，安全回退，原 G0 最终三进程及 170 项附加检查通过。证据在 `softmax-v2/g0-handoff`，本地同名归档已校验 SHA。
- `aa8bf89` 增补 Softmax v2 的公开错误值与行和反例。第二批 `softmax-v2/g0-feedback` 已终态停止，三请求、两补丁。首稿EOF匹配失败，第二稿标量片段归约导致六形状数值失败，第三稿wave原语多传参数导致编译失败。失败观测已自动进入后续请求，未出现合格优化版。最终回退G0在三个独立完整评测及170项附加检查中通过。详细逐形状结果见[方案](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md)，原始包和摘要在[索引](../../流程/实施证据/README.md)。
- `105502c` 修复EOF匹配，重放原首稿可生成diff，未作内核成功计数。`6289dab` 补wave原语单参数提示与单元素片段范围说明。68项Linux回归通过，最后两项修复尚无新模型验证。所有本批控制器和GPU任务已退出。当前交接、门禁及回退有效，G0自动优化产出和逐形状1.5×均未通过，不推进其他算子。

## 2026-12-14 Softmax v2 首轮

- `8262efb` 加入四个专项与概率检查，`3ede0ef` 加入指数存储轴、行片段预测与反例。Windows 35 项、Linux 52 项回归通过。见[方案](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md)与[证据索引](../../流程/实施证据/README.md)。
- 同 PCI 三窗，256 线程对父版 L01 约 1.137×、L02 约 1.044×、L04 约 1.029×。原位缓存与父版图相同，手工 512 线程退化。保留注册父版。固定镜像缺失，`softmax-wide`、`softmax-cache` 已响应并待审，勿自动批准或重发。独立直接 runner 为开发观测，生成端 G0 和容器闭环仍待验证。下一项 RMSNorm 先核对权重广播、平方和、epsilon、输出舍入与宽行 Profile。

## 2026-12-14 ReduceSum v2 首轮

- `e023f61` 增加四个专项和数据集隔离，`0a476d5` 将阶段、资源、评分和单目标确认范围对齐。Windows 33 项、Linux 51 项相关回归通过。详见[方案](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md)与[证据索引](../../流程/实施证据/README.md)。
- 服务器独立目录的 `reduce-M04`、`reduce-L03-admitted` 均已收到真实模型响应并停在 awaiting_review，不自动重发或批准。固定容器镜像缺失，独立直接 runner 全形状配对后保留注册父版。M04 持平，L03 两行分组对父版三窗约 1.40–1.43×，对 PyTorch 初测 1.87×。L03 模型版有并行写警告，独立手工对照无此警告。未晋升，未完成生成端 G0 联动或多轮自动复测。下一算子为 Softmax 宽行缓存与分工。

## 当前交接增量：2026-12-13 MatMul v2 硬件感知候选第五轮直接复测

- 在服务器隔离 overlay `tmp/2026-12-13-BW1000硬件感知优化验证/v2-overlay` 中继续实施 MatMul v2。source campaign 第五轮候选 `951cec90ce71aae5dbc699a24da25172ee5d703b59951de5d8ce274494c55471` 修复了宽矩阵分派被后续 `threads<=128` 条件覆盖的问题。
- 自动 campaign 的容器入口因缺少 Docker 镜像 `sha256:1d458166e8ae521516dd9a025f100685cf5d2809eeb419539a11d8b66f340242` 退出 125。没有把该次结果算作候选失败。相同源码在隔离 overlay 通过直接 `runner.evaluate` 入口复测。
- 绑定物理卡 `0000:86:00.0`、未屏蔽运行时索引 4、进程内索引 0，shape-set `thesis-dev-v2-shapes`，摘要 `a6060175a1c9f61f20d305aae27d67d1a81cbab105f66c436a3a4948bb7a4a9a`。候选编译通过，22 个正确性案例通过，10 个性能形状完成完整调用 wall 测量。
- 用同卡直接 runner 的父版和候选报告计算父版相对加速。S01 1.030×、S02 1.026×、M01 3.186×、M02 3.179×、M03 1.674×、M04 2.370×、L01 1.649×、L02 9.147×、L03 43.816×、L04 17.423×。8/10 形状达到相对父版 1.5×，S01 和 S02 未达标。相对 runner reference 的比例单独保留，不能替代父版比较。
- 新增证据在 `tmp/2026-12-13-BW1000硬件感知优化验证/server-evidence/`，入口为 `matmul-v2-hw-aware-round05-summary.json`，原始父版、候选报告、候选源码和 campaign 同目录保存。该批仍是 `development_only`，动态 MMAC 利用率、occupancy、DRAM bytes 和活跃寄存器计数未知。
- 下一步应针对小形状设计保持父版回退或低开销专用路径，并补正式 `runner.compare` 配对确认和设备包分派审计。当前已有独立 direct-runner 重跑，但还不能把它写成正式配对确认。不能因大形状显著收益而宣称十形状全部达到 1.5×。
- 已做一个仅针对 S01 的 16×16 tile 诊断候选。22 个正确性案例通过，但相对 runner reference 为 1.453×，低于第五轮候选的 1.482×，已保留为失败诊断，不晋升。该结果支持小形状优先控制启动/调用固定开销并保留父版或成熟库回退。
- 另做 L01 单轴诊断，将 `512×512×512` 的输出列 tile 从 64 改为 128，保持 BM=64、BK=16 和 128 线程。两次直接 runner 复测均通过 22 个正确性案例，相对 runner reference 的 L01 wall 为 1.445× 和 1.448×，比第五轮候选的约 0.75×显著改善，但仍未达到 1.5×，暂不晋升。原始报告和源码在 `server-evidence/matmul-v2-hw-aware-round07-l01-*`。
- 已把 `matmul_bias_silu_v1` 接入同一 v2 overlay 父版评测。同卡编译和 22 个正确性案例通过，10 个性能形状完成测量。相对 runner reference 的 wall 比例为 3.388×、3.496×、1.007×、0.996×、2.073×、0.729×、0.903×、0.362×、0.074×、0.130×，L03/L04 是首要优化对象。报告为 `server-evidence/matmul-bias-silu-v2-parent-report.json`。
- 最后一轮按真实控制流覆盖顺序生成的 L01 修正候选已回传本地，报告为 `server-evidence/matmul-v2-hw-aware-round08-l01-final-report.json`，源码为 `server-evidence/matmul-v2-hw-aware-round08-l01-final.py`，源码哈希 `387939cd514705e4005b5db9e60523b4b0f769eeae30b6a661c6d011604d5416`。22 个正确性案例通过，但 L01 相对 runner reference wall 为 `0.886×`，M04 为 `1.071×`。因此早期 `1.445×/1.448×` 的 L01 结论已撤回，只保留为控制流覆盖风险的历史诊断。当前没有任何正式十形状晋升结论，下一步仍需 L01/M04 单轴实验、设备包审计和 `runner.compare` 配对确认。
- 本轮将 shape family 分派落实到本地 `resource_model` 和 `dispatch_policy`，并测试了源码级 small、square、wide、tall、irregular_tail 路由。r10 通过 22 个正确性案例，但 L01 只有 0.882×、M04 只有 0.509×相对 reference，说明统一分类路由会退化，已保留为反证，不晋升。后续必须对 L01/M04 分别做单轴实测并保留父版回退。相关计划为 `server-evidence/matmul-v2-dispatch-plan.json`，r10 报告和源码同目录保存。
- 2026-12-13 后续单轴搜索已完成并写入 `server-evidence/matmul-v2-single-axis-round09-summary.json`。r12/r13 只改 L01 tile，r14/r15 只改 M04 tile，r16 改全局线程，r17 采用形状专属 launch，r18 组合 L01 大 tile 与局部 256 线程。所有候选均通过编译和 22 个正确性案例。r17 是本批开发阶段最佳组合，L01 相对 runner reference `1.138×`，M04 `1.527×`，相对 v2 父版 10 个形状中 8 个达到 1.5×，相对 reference 7/10 达到 1.5×。L01 仍未达到目标，r17 尚未完成 `runner.compare --experiment source-bundle` 和独立确认，不能晋升正式父版。
- 新增 `optimization.dispatch_policy.audit_matmul_source_dispatch`，并接入 `agent.source_preflight.validate_sources`。它会在模型候选进入编译前检查 `_pick_tile` 的形状分支是否位于线程默认分支之后，防止形状参数被后续通用条件覆盖。新增测试后相关 v2 测试为 23 个用例通过，资源与协议回归合计 20 个用例通过。
- 继续完善其余算子方案。`resource_model` 新增行算子的 `row_shape_family`、`row_dispatch_plan` 和尾部填充浪费预测，`dispatch_policy` 新增 `build_row_dispatch_table`，硬件指导会把这些分派计划注入 ReduceSum、Softmax、RMSNorm、LayerNorm 和 Residual+RMSNorm 的 Agent 上下文。方案文档补充了按算子、形状族、机制、参数轴和回退路径的首轮执行顺序。相关回归为 48 个测试通过、22 个子测试通过，`compileall` 通过。

## 当前交接增量：2026-12-12 汇报三项主线重组（当前阅读入口）

- 用户要求先暂停实验并整理分享报告；当前原位维护的唯一成果是 [`学习/第四周任务/韩灵康_第四周学习与任务汇报.md`](../../学习/第四周任务/韩灵康_第四周学习与任务汇报.md)。本轮没有启动模型/GPU任务、没有提交或推送；用户明确表示需要推送时会另行通知。
- 报告现在按三项核心工作及两项扩展重组，每项都使用“方案→实验→问题与处理→结论”：Harness 三轮自主工具实验、算子生成系统、生成与优化联动；八算子大形状父版/优化版扩展；MMAC 矩阵乘扩展。第一人称只描述已核对的系统操作和证据，不把助手运行通过写成本人已掌握。
- 本轮报告核验：5个一级章节、11张表、28个本地链接和3张正文图片；文档底部保留六项后续改进方案，并补充实际优化路线及五个真实案例。报告 SHA-256：`349186a28432797a9aa1b7d4081574c847943e08d8f3dc76f5aecaa6962ac4a4`。来源集合核验 SHA-256：`0168a2aeeca5a2fa5a067e705c6d5702410c90fcd600f440e605f2d9a7404d9d`。
- 数据口径：Harness 39请求/54工具/5候选/2正确/0晋升/469272 tokens；生成八题首稿与预算内交付表，固定源码复验666次数值+666次生命周期全部通过、4个负例拒绝；联动两题各小中大三档，最终大形状对G0 ReduceSum 1.6374–1.6565×、Softmax 2.1374–2.1399×，小中持平；八算子大形状17获益/1持平/9退化；MMAC 27项正确性检查无超差、PyTorch直接配对范围已列入正文。
- 八算子大形状性能表明确是父版/优化版计时，PyTorch只作正确性参考，完整PyTorch大形状计时缺口已在报告中说明；MMAC/PyTorch范围由既有原始配对倒数得到，无新增实验。原报告备份、脚本、图片和证据均保留于既有任务/temp及证据目录。
- 2026-12-13 已按用户指定名称生成教师分享包：[`韩灵康_第四周学习训练与核心证据.zip`](../../学习/第四周任务/韩灵康_第四周学习训练与核心证据.zip)。包内328个清单文件，展开约81.9 MB，ZIP约3.8 MB，报告链接已在包内验证，SHA-256：`e99f56c30b82d1e7878f2f483975ad4878d7fa3a8f57a0a21b60c593a5ab9c3d`。未带出缓存、隐藏评价数据、真值或密钥，未提交或推送。


## 当前交接增量：2026-12-10 GitHub 仓库建设

- 2026-12-12 用户最新要求**暂停继续推进，先整理已完成内容并同步原分享报告**。已停止独立学习根`learning/harness-improvement/`控制器及试次进程（原进程组3523490，已退出），`batch-state.json`为`paused_by_user`，禁止自动继续或重发未知请求。预登记六次A/B/C，仅ReduceSum A实际启动：7请求、6响应、8工具、0新候选，第7请求结果未知；B/C和Softmax未启动。已完成计时契约/首轮证据/C臂预检与实际变化反馈、5次提交统一预算、搜索结束恢复保护；14项CPU回归及整链19项、留出30数值+30生命周期自检通过。固定旧G0/采用版各三窗显示prepared路径下ReduceSum小形状1.743–1.804×、Softmax小1.736–1.747×/中1.553–1.556×，原ctypes路径均持平；属于宿主调用路径诊断，非新模型优化或生产发布。Softmax C3/C4各三次核Profile约13/53µs，ELF未报告spill，具体因果未定。已同步[原分享报告扩展五](../../学习/第四周任务/韩灵康_第四周学习与任务汇报.md#week4-generation-optimization-three-scales)、[学习实施计划10.1](../../学习/第四周任务/韩灵康_第四周学习与托管实施计划.md#learning-harness-improvement-plan)和[实验入口](../../学习/第四周任务/生成与优化实验/README.md#harness-improvement)，原章节/三档数据保留。公开[改进对照证据](../../学习/第四周任务/生成与优化实验/改进对照证据/manifest-sha256.json)50项＋清单，含冻结方法10文件；隐藏最终输入/种子/真值留远端，生产321项摘要未变。旧8个学习维护文件冻结于`历史实现/三档测试/`，旧三档终态不重开；未提交推送，报告需要推送时用户另行通知。

- 2026-12-12 重新授权的生成→第四周Harness三档测试已全部完成，纯学习线、未提交推送。ReduceSum/Softmax统一测D07 7×1003、D03 128×1024、D04 512×4096，FP16开发契约，完整八形状19项及专项检查，最终G0/PyTorch双基线三窗。ReduceSum生成ID `20261212_183621_552677_3d90b1`两请求交付G0 `df91cf577793…`，优化25请求/25工具/2源码，C1 `e825c8768835…`最终采用；C2仅改Python包装、设备图重复，不能计作独立有效内核优化。Softmax生成ID `20261212_200230_603609_8b4edf`首请求交付G0 `9eeb77f0bfc5…`，优化20请求/29工具/4源码；C1占位函数编译失败，C2缓存FP32整行/指数获益，C3线程128→256继续获益并最终采用 `a2c11eaff216…`，C4改512线程大形状对C3仅0.2551×而淘汰。最终两题小中对G0均持平；大形状ReduceSum对G0 1.6374–1.6565×、对PyTorch 1.0943–1.1125×，Softmax对G0 2.1374–2.1399×、对PyTorch 5.2124–5.2383×。最终12次A/A每次三形状均通过，门槛3%；Softmax独立行和396次通过。可信ctypes调用含正常分配、PyTorch Softmax含FP32/FP16转换，不等同工程prepared路径。已恢复证据切片、Profile分析和分类成本，7项CPU回归/GPU整链自检通过，按阶段取卡锁、模型等待不持卡锁。PCI 0000:86:00.0，独立运行根本批 `learning/three-scales/`终态completed，无在跑控制器；旧未知请求未重发，上轮38项证据保留。公开90项文件+清单导入[三档测试证据](../../学习/第四周任务/生成与优化实验/三档测试证据/summary.json)，摘要逐项核对，无最终隐藏种子/输入/真值。生产清单321项一致；原Harness和两个EGG文件未改。原汇报新增精简扩展五，原任务/图表保留；详见[当前入口](../../学习/第四周任务/生成与优化实验/README.md)。以后先读终态，不重复启动本批。

- 2026-12-12 用户要求撤回本次生成→第四周Harness→双基线学习扩展，之后再新增。已移除报告扩展五及相关当前待办，停用独立实验入口；原第四周Harness、报告三项任务/四项扩展、既有算子生成项目、共享Skill及毕设主线保留。原设计、五份候选、提示/账本/计时留在[已撤回实验目录](../../学习/第四周任务/生成与优化实验/README.md)供历史追溯，不自动继续、重发超时请求或新增实验；用户再次安排后重新设计。独立运行根为 `/srv/shaowenjie-storage/hlk-learning/week4-generation-harness-20261212`，本轮只停用其新增入口，未改写原证据。未暂存、提交、推送；EGG两个既有文件未动。

- 汇报全篇精简（2026-12-11，当前阅读版）：用户要求所有任务减少实验描述，现报告保留六章/四扩展、八图和核心结果表，正文描述按排除表格/链接的中文计数8491→1975字，约减77%。五张原始实验表逐字保留，生成八题成绩回查JSON，39链接通过。旧长稿仅在已有temp目录保留恢复快照，现维护文件不分叉；来源与当前摘要见原实施计划第9节。无新实验、未暂存/提交/推送，其他EGG文件未动。下列新增扩展说明按历史改稿过程理解。

- 汇报新增扩展（2026-12-11）：按用户要求，在现有第四周汇报第五章新增“扩展四：搭建简单的算子生成项目，接入模型并验证生成结果”，原三项扩展和任务次序保留。回查generation_parallel_writes14原归档、模型后端与配置，讲清生成/实机验对/反馈修复/交付流程。八题表区分七题原批次14/28首稿、25/28预算内与OP07最终4/4；固定源码16进程、666数值+666生命周期通过及4负例拒绝另列，不冒充生成成功率。并行写入12/16→16/16、LayerNorm尾列17/20→20/20与融合矩阵源码/协议问题分别解释。历史12月4日前实验不改标本周实测，无新模型/GPU/服务器实验；24个新增表值和60链接已核对。来源摘要和报告摘要记于原实施计划第8节。仅本地修改，无暂存/提交/推送；只读fetch因TLS握手失败。用户“任务报告需要推送时再通知”继续有效，其他任务的EGG文件未动。

- 汇报修订增量（2026-12-11）：用户指定WorkBuddy工作树的学习/第四周任务/gemini作为参考，已完整读取code_artifact.md与五图，复制至本地同任务gemini/并逐文件SHA-256核验；原位改写既有第四周汇报，保留“学习→任务一/二/三→三项扩展→收获”结构，每项内部讲实现、测试、数据、问题处理与结论。采用三层架构/工具/轨迹叙事，校正模块职责、A/A依赖、R08调用顺序、成本因果和速度比/延迟百分比。新增09/10两张核对后的PNG，取代Mermaid，原六图沿用；七形状MMAC完整表保留。43项数字、54工具事件及51链接核验，两新图已查看。来源与六个输入哈希在原实施计划第7节，过程文件复用既有temp目录。用户要求任务报告仅本地修改，需要推送会明确通知；本轮未提交/推送、无设备或模型实验。其他任务的EGG文档修改和egg_icml2026.md均未动。

- 用户确认：毕设工程是主线，也是后续研究本方向的起点；学习是配套过程，允许工程先行、本人逐步追赶，不设两条同等优先级主线。
- 私有仓库已建立并首次同步：<https://github.com/computerslearner/bw1000-operator-agent>，默认分支 `main`，导入检查点标签 `bootstrap/github-2026-12-10`。项目入口为根目录 `README.md`，日常同步规则见 `docs/仓库协作说明.md`。正式源码沿用根目录模块布局。
- 只读采集服务器 `/srv/shaowenjie-storage/hlk` 当前 448 项核心源码与配置，采集时 HEAD 为 `1deb7f63c0d1a948bea990a620f4de89386114f8`，有未提交改动，状态采集前后稳定。本地 14 项重叠源码与远端相同。原始文件哈希见 `docs/repository-source-manifest.json`。
- 毕设和学习的原 Git 历史都保留为合并祖先，导入前标签为 `archive/bw1000-before-github` 与 `archive/learning-before-github`。学习练习与记录正文保持字节不变，仅调整 `.gitattributes` 禁止自动换行；原 Git 元数据和 bundle 保存在忽略的 `tmp/2026-12-10-GitHub仓库搭建/`。
- 本轮不运行 GPU 或模型实验，未改写服务器工作树、Git 历史、依赖或在跑任务。旧摘要中的 `28/64` 等断点未在本轮重新确认，不作为当前运行事实。
- 第四周已有任务/汇报和 `.superpowers` 的本地执行记录，保留原身份；助手实验完成不代表本人掌握。当前本人学习状态仍需教学时根据实际操作确认。
- 下一项工程工作：先核对工程 `tasks/todo.md`、相关原始证据和 Antigravity 尚未落盘的决定，再选择一个工程任务；服务器切换 GitHub 版本前先只读比较，不直接 pull 覆盖。
- 下一条学习动作：沿用第四周块内 ReduceSum 任务，根据本人实际进度确定一条动作，不代填已掌握。
- 验证增量：原 Linux 软件基线 518 项/5 项错误，根因是工程上下文测试的契约根目录未一起替换。修正测试初始化后在服务器内存加载，518 项通过，原部署文件未修改。独立 Git 归档检出仍出现冻结投影配置原部署路径/派生哈希绑定及缺少空 `temp/` 的问题，单列到工程待办；不取消校验或重写旧实验来取得通过。
- 入库核验：1,992 个文件与本地字节一致；221 个原学习文件中仅 `.gitattributes` 作迁移配置调整，练习与记录正文不变；23 个维护入口链接可在仓库定位。450 项服务器采集源码的哈希、原 HEAD 和 Git 状态摘要复核一致。两份原 Git 历史与候选文件的凭据扫描未检出实际凭据。
- 2026-12-10 相关工作增量：已检索并阅读 EGG（arXiv:2606.26758v1）的阶段策略、三角色交接、消融及附录提示，见 `方向/EGG与BW1000毕设工程对照分析.md`。当前建议优先完善既有控制器的阶段约束、上下文交接与条件化专家先验；未实现这些增量、未跑新模型/GPU 实验。未定位可核验的作者官方代码仓库。保留既有数值、证据与确认协议，EGG 的 NVIDIA 指标/阈值和 top-k 展望不直接当作 BW1000 事实或本项目新颖性。

以下保留 2026-12-06 的历史交接摘要及来源索引；具体事实按当时记录理解，不自动作为当前状态。

---

- **项目根目录**：`D:\Job\毕业设计`
- **同步基线时间**：`2026-12-06 20:25`（覆盖 Codex 最新会话至 `2026-12-06 16:34`）
- **数据来源**：`C:\Users\34462\.codex\sqlite\codex.db`（共 14 条会话索引）+ 本地 8 份最新 `.jsonl` 会话全文 + 项目内 `AGENTS.md`
- **长期约束入口**：必先遵守本项目根目录 [AGENTS.md](../../AGENTS.md)（含 v2.0 统一算子规范、v6 完整工程主线、5090 学习与 BW1000/DCU 正式工程边界、8 卡同卡绑定与实证口径）

---

## 一、当前最新进度总览（做到哪一步了）

截至 `2026-12-06`，本项目已在 **“学习实训（第 1–3 周）+ BW1000/DCU 工程评测与优化平台（v6）”** 两条线上取得实质性阶段成果：

1. **第三周任务（`11/30 – 12/06`）已收口打包**：
   - 完成 Benchmark 原始样本、BW1000 选卡与设备上限测量（FP32 FMA 计算吞吐 + 跨缓存大数组复制持续带宽）、六组 Profile 与 Roofline、ReduceSum 两轮真实模型请求/响应/补丁与复测、R04 回放以及八算子扩展实验摘要。
   - 核心生产轨迹与 Skill 已打包并校验：`D:\Job\毕业设计\学习\第三周任务\韩灵康_第三周核心生产轨迹与Skill.zip`（约 5.6 MiB，解压后从 `README.md` 开始看）。
   - 项目内置两套自研 Skill 已落地于 `.agents/skills/`：
     - `bw1000-operator-profile`（当前 `v1.0.1`，R04 实测用的 `v1.0.0` 快照已随包保存）
     - `bw1000-operator-optimization`（含 elementwise / layernorm / matmul / matmul-bias-silu / qwen2-rmsnorm-bf16 / reduce-sum / residual-rmsnorm / rmsnorm / softmax 参考与校验脚本）
2. **项目自建最终盲评与证据归档完成（版本 `bw1000-project-blind01`）**：
   - **五基础算子 5/5 正确，3/5 达到完整八形状 GM ≥ 1.2×**（三独立评分进程支持）：
     - `Add+ReLU`：三进程 GM `2.3766 – 2.4001×`
     - `ReduceSum`：三进程 GM `2.3130 – 2.3261×`
     - `Softmax`：三进程 GM `1.7756 – 1.7957×`
     - `MatMul`：仍慢于库（`torch.mm`）
     - `RMSNorm`、`LayerNorm`：性能稳定性尚未确认
   - 证据包已回传本地并完成哈希校验（公开包 `4,778` 成员、私有评价包 `765` 成员，公开包 SHA-256：`86c3c7c15152484df1ce78f45eb2f31cb130ca1b5911dcb873394cb489950865`；隐藏样本/种子/真值留在服务器评价侧）。
   - M3 匹配实验、M4 成本核算已完成；E3/E4 如实保留缺项与负结果（不支持校准方法普遍更优）。
3. **独立 MatMul 专项优化方案已完成调研与实验设计（待上机验证）**：
   - 文档：`D:\Job\毕业设计\流程\md\BW1000_独立MatMul优化方案.md`
   - 已核对 BW1000 硬件属性（80 CU）与公开开发形状实测：
     - `384×384×384`（FP16）：自研标量回退 `30.2 µs` vs 同卡 `torch.mm` `11.7 µs`（差距 `~18.5 µs`，首轮重点验证矩阵乘加指令 + `64×64` vs `32×32` 输出分块）
     - `96×96×96`：自研 `6.3 µs` vs `torch.mm` `6.7 µs`（小矩阵回归对照，防退化）
     - `127×18944×3584`：已启用矩阵指令，`224 µs` vs `111 µs`（下一步查数据搬运与主循环）
4. **远端多轮优化任务断点（来自 `毕设任务指导` 2026-12-05）**：
   - 最近确认进度为 **`28/64`**，交接闭环 **`5/8`**，当时 `RMSNorm` 第二种子的 `F3` 正处于第二轮运行中（因 SSH 短暂断开停在只读状态查询，未重启远端控制器）。
5. **汇报材料与 TileLang vs 手写 HIP 边界澄清（来自 `毕设任务-实施` 2026-12-04）**：
   - 已厘清百万元素 Add+ReLU 融合核的实测差异边界：TileLang 融合 HIP（128 线程/块、每线程 2 元素、4096 块、`float2` HCU buffer、项目适配器）完整调用 `15.323 µs`；手写融合 HIP（128 线程/块、每线程 1 元素、8192 块、标量读、`ctypes` 调用）完整调用 `27.974 µs`；两者尚未放进同一调用/计时窗口做单因素对照，报告中不可把两组拼成连续优化。

---

## 二、未完成项与下一步接力清单（可直接接着做）

按优先级排序，打开 Antigravity 后可直接选其中一项推进：

1. **P0 — R07 严重退化（慢约 2.44×）的单因素因果拆解**：
   - 128 列候选同时改了循环次数（64→128 轮）、读取方式（双元素→标量）和累加链（双部分和→单部分和）。下一步应设计**单因素控制变量实验**并检查生成 HIP/机器指令，不要凭直觉继续加候选。
2. **P0 — `rocprof` 实际显存流量（DRAM 字节）校准**：
   - 当前采集配置在 `64/128 MiB` 复制对照下**未通过全卡实际流量校准**（`韩灵康_第三周学习与任务汇报.md` 已明确标为“实际 DRAM 流量未知”）。需核对 `gfx936` 指标定义、计数实例聚合范围与 DTK 推荐采集方法。
3. **P1 — 核时间与完整调用时间线对齐**：
   - R06（核 Profile 慢、完整调用平）与 A05（融合核快、正常调用慢）均暴露测量边界差异；注意**独立采集的核时间与完整调用不能直接相减当作 CPU 开销**，需读完整时间线拆解参数准备、输出分配、提交与设备执行。
4. **P1 — 独立 MatMul 首轮上机实验**：
   - 按 `BW1000_独立MatMul优化方案.md` 在 BW1000 同卡验证 `384³`（`64×64` vs `32×32` 输出分块）与 `96³` 小矩阵回归对照。
5. **P1 — 检查远端 `28/64`（RMSNorm F3）与 v6 剩余闭环**：
   - 只读查询服务器 `/home/ubuntu/hlk`（或 `/srv/shaowenjie-storage/hlk`）最新状态；后续仍待完成：**导师签认、独立人员上机复核、L40 独立对照**。
6. **P2 — 汇报与知识消化**：
   - 按用户要求准备面向老师的阶段汇报（如只需展示基础框架阶段时注意按汇报口径裁剪）；重点手推并消化三个代表案例：`Add+ReLU`、`ReduceSum`、`Softmax`。

---

## 三、关键产出文件索引（已核实路径）

- **项目约定**：`D:\Job\毕业设计\AGENTS.md`
- **长期工程主线 (v6)**：`D:\Job\毕业设计\流程\md\pro\韩灵康_BW1000毕业设计完整工程_v6\韩灵康_BW1000毕业设计完整工程_v6\README_完整工程说明_v6.md`
- **统一算子规范 v2.0**：`D:\Job\毕业设计\流程\share\本周共享算子统一任务规范_v2.0.md`
- **第三周主计划 / 任务单 / 汇报 / 打包成果**：
  - `D:\Job\毕业设计\学习\第三周任务\韩灵康_第三周学习与前期查验补收计划.md`
  - `D:\Job\毕业设计\学习\第三周任务\韩灵康_第三周任务单.md`
  - `D:\Job\毕业设计\学习\第三周任务\韩灵康_第三周学习与任务汇报.md`
  - `D:\Job\毕业设计\学习\第三周任务\韩灵康_第三周核心生产轨迹与Skill.zip`
- **盲评 `bw1000-project-blind01` 证据目录**：
  - `D:\Job\毕业设计\流程\实施证据\多算子优化平台\engineering_workflow\operator_skills\v6_evaluation01\report.md`
  - `...\v6_evaluation01\delivery.md`、`opaque-evaluation-cases.csv`、`recompute_m2.py`、`evidence.zip`
- **MatMul 专项优化方案**：`D:\Job\毕业设计\流程\md\BW1000_独立MatMul优化方案.md`
- **项目专属 Skills**：
  - `D:\Job\毕业设计\.agents\skills\bw1000-operator-profile\SKILL.md`
  - `D:\Job\毕业设计\.agents\skills\bw1000-operator-optimization\SKILL.md`

---

## 四、已确认的工程铁律与踩坑提醒

- **不混淆口径**：不把 5090/CUDA 的 warp/tile/Nsight 结论当作 BW1000/gfx936 事实；不把助手跑通等同于用户已掌握；不把负结果（如两轮 ReduceSum 候选未确认收益）为了出加速而改判定标准。
- **同卡绑定**：8 卡服务器每次测试前先查负载/显存/PCI 映射，基线、候选、复核绑定同一物理卡；换卡须新建运行记录并重测参考。
- **不直接相减计时**：独立采集的 `hipprof` 核时间与完整调用时间不可直接相减算 CPU 开销；`rocprof` 未校准前不得声称测出真实 DRAM 流量。
- **远端谨慎**：SSH 断连时只重查只读状态，不擅自重启远端控制器或重发模型请求。

---

## 五、Codex 全部 14 条历史会话索引（含原始 `.jsonl` 路径）

需要追溯某次旧对话原文细节时，可按下方路径精准检索（勿整文件倾倒进上下文）：

| 更新时间 | 创建时间 | 会话标题 | 本地 `.jsonl` 路径 |
|---|---|---|---|
| 2026-12-06 16:34 | 2026-12-06 09:05 | 说明算子优化 Skill 用途 | `C:\Users\34462\.codex\sessions\2026\12\06\rollout-2026-12-06T09-05-23-01a248e2-5835-78a3-95b0-f7a2989e577c.jsonl` |
| 2026-12-05 21:32 | 2026-11-30 14:16 | 第三周任务 | `C:\Users\34462\.codex\sessions\2026\11\30\rollout-2026-11-30T14-16-02-01a22b18-9b23-7762-b044-efb4572c1996.jsonl` |
| 2026-12-05 03:04 | 2026-11-27 15:16 | 毕设任务指导 | `C:\Users\34462\.codex\sessions\2026\11\27\rollout-2026-11-27T15-16-03-01a21bdc-79df-7511-8eb5-60944be7d876.jsonl` |
| 2026-12-05 02:17 | 2026-12-02 22:20 | 项目进展 | `C:\Users\34462\.codex\sessions\2026\12\02\rollout-2026-12-02T22-20-28-01a23720-d51f-79c1-8a30-f98e70c435b8.jsonl` |
| 2026-12-05 01:36 | 2026-12-01 20:13 | 梳理毕设进展与后续搭建 | `C:\Users\34462\.codex\sessions\2026\12\01\rollout-2026-12-01T20-13-29-01a23186-38d7-72e0-b05c-7996c2d8234e.jsonl` |
| 2026-12-04 16:32 | 2026-11-30 01:38 | 毕设任务-实施 | `C:\Users\34462\.codex\sessions\2026\11\30\rollout-2026-11-30T01-38-08-01a22862-bb3e-7110-a23f-3793be2e3670.jsonl` |
| 2026-12-04 12:24 | 2026-11-23 11:54 | 第二周任务 | `C:\Users\34462\.codex\sessions\2026\11\23\rollout-2026-11-23T11-54-15-01a2068a-477e-7f10-a5d7-0a27facf7371.jsonl` |
| 2026-11-29 19:44 | 2026-11-29 10:31 | 判断学习报告进度 | `C:\Users\34462\.codex\sessions\2026\11\29\rollout-2026-11-29T10-31-38-01a22524-cd6f-76e0-93ea-796a7259939d.jsonl` |
| 2026-11-23 11:51 | 2026-11-15 20:19 | 规划 SSH 中转配置方案 | *(仅存 `codex.db` 索引)* |
| 2026-11-22 13:14 | 2026-11-21 18:42 | 连接内网服务 | *(仅存 `codex.db` 索引)* |
| 2026-11-21 19:42 | 2026-11-16 14:12 | 梳理毕业设计中的 Agent | *(仅存 `codex.db` 索引)* |
| 2026-11-17 15:53 | 2026-11-02 13:30 | 评估毕业论文方向与研究生衔接 | *(仅存 `codex.db` 索引)* |
| 2026-11-15 20:15 | 2026-11-13 19:40 | 整理毕业设计项目分享文档 | *(仅存 `codex.db` 索引)* |
| 2026-11-12 19:04 | 2026-11-10 15:48 | 搭建BW1000算子实验环境 | *(仅存 `codex.db` 索引)* |
