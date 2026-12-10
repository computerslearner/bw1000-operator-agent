# 韩灵康：文献与GitHub对照后的优化建议 v7

核查日期：2026-11-18。本文是对v2学习与实施方案的研究补充，不修改原任务、验收目标或学校截止时间。

## 1. 核查边界与结论

核查对象包括：v2实施手册、v2工作簿对应周次与实验表、代码包C08—C12，以及下列论文相关方法/实验章节、官方项目说明与部分源码。没有执行BW1000或L40实验，没有完整复现外部项目，也不把论文报告的性能转为本项目性能。

优先改进的不是增加算子数量或Agent角色，而是：补足候选特征的区分能力；补上原生调优器和同模型简单Agent基线；建立有成本记录的分级测量与可信晋升；将结构化反馈落实为可审计的信息转换。

现有方案已经包含：正确性门禁、16/32/64预算、失败计费、强基线、四组反馈、隐藏测试、全调用计时、L40和片段。以下是实现强化，不把这些已有要求重新称作新增创新。

## 2. 代码核查：教学示例与研究实现之间的具体差距

### C09：81个方案，只有8组资源特征

路径：`hlk_code_v2/labs/c09_candidates.py`。

对原代码D=1003运行静态审计：81个Plan，在logical_bytes、tail_fraction、logical_live_bytes三个字段上只有8组不同向量；加入C10静态评分与回归输入后为24组。没有测量候选时延。

同一block、threads、rows_per_group下，writeback与recompute可能得到完全相同的C09特征。C10仍用structure做分层探索，不能因此说整个搜索器完全不知道结构；问题在于静态评分与回归预测没有编码相应差异。

原C09为两者都使用6Dq总逻辑访存。假设R0两内核且归一化只读一次U、R2单内核且重读X/R：R0可拆成4Dq读+2Dq写；R2为5Dq读+1Dq写。它们还可能有不同启动次数、工作区和重计算次数。这个推导不是DRAM实测，缓存和编译器变换会改变实际行为。

建议保留教学文件，新建研究模块：

- `analysis/features_v2.py`：结构类别、逻辑读/写字节、启动数、临时空间、重计算量、尾块、行数、线程/行映射、分存储层逻辑峰值；每个字段有单位、作用域和来源。
- `analysis/compile_features.py`：只在已编译后加入实际可取得的寄存器/共享存储/溢出等字段。缺失用null+原因，不补0；获取成本计入。
- `tests/test_feature_distinguishability.py`：列出特征碰撞组，检验增加字段是否真正区分机制。特征碰撞本身不等于错误；须结合实测确认哪些区分有价值。

特征消融顺序：形状/参数 → 读写与尾块/启动 → 分层生命周期 → 付费编译反馈。评价候选排序、预算内最终性能和总时间，不只看回归拟合误差。

### C10：正确的教学预算逻辑，还不是在线优化器

路径：`labs/c10_budget_search.py`。它正确地把失败记为attempt，并隔离未测标签；但demo是合成数据，table是离线回放，不能代替在线编译成本。

研究版先接真实evaluate，再增加：短组性能预筛、接近候选的独立复测、按需Profiler与独立晋升。完整开发正确性检查仍在任何性能评测之前，不因为想节约测量而降低正确性标准。保留原16/32/64协议，同时分别增加等墙钟预算对照；提前编译、复测、Profiler、缓存与模型调用都计费。

### C11：F3现在只是键值重排

路径：`labs/c11_feedback.py`。F3把profile键值排序，尚未实现瓶颈诊断；accept仅比较一次median_us，没有不确定性判定。这是明确标注的教学简化，不是既有科研功能已完成。

建议字段：观测事实、数值单位、证据报告ID、数据来源、缺失项、待验证假设、替代解释、允许的单因素动作、推翻该假设的结果。

F2/F3必须来自同一组观测。若F3额外使用专家诊断规则，规则应向比较组公平开放，或把“增加专家知识”作为另一个明确消融，不能归因为单纯结构化格式改善。选择性Profiler与固定Profiler也要分实验，不混入信息格式实验。

### C12：宽度阈值只是接口示例

路径：`labs/c12_selection.py`。正式选择器不能把教学max_width阈值写成实测最优。最小增强是加入行数B、宽度D、尾块/长宽比和可用资源约束，保持少量版本。训练/开发/最终按形状区间和边界隔离；换随机种子只能说明输入值变化，不自动说明形状泛化。

## 3. 外部项目怎么借鉴，不怎么照搬

### TileLang-Hygon [R1–R3]

README区分HCU性能调优内核与继承的上游examples。前者用于验证强基线，后者优先用于学习DSL。`tilelang/autotuner/tuner.py`已有缓存、编译/测量组织和early_stop逻辑，不应将普通自动调参或提前终止本身宣称为创新。

接入时保留本项目数值契约、完整调用主计时和预算口径。若使用共享评价器替换原测量，应称“原生调优器思想的适配基线”；完整原生模式可以另列工程参考，不能混同为同空间纯算法对照。当前公开main不等于团队安装版本，不建议直接全局升级。

`perf/gemm/persistent_gemm.py`可学习配置生成、分块/流水与编译组织，不把persistent、split-K、Stream-K全部增加为本科必做。

### KernelBench与KernelBench-Verified [R4–R7]

借鉴评价器和输入分布检查，而不是复制其容差或NVIDIA设置。原任务FP16中间舍入、合法域和输出规则保持不变。增加同存储更新输入、跨调用数据依赖、输出完整写入和回退覆盖检查；静态代码检查仅作辅助，不能替代运行验证和隔离。

报告最终交付正确率、真正生成内核覆盖率、回退率、性能改善率。PyTorch分配器峰值、全局临时空间、寄存器和共享存储是不同层次的指标，不混为一项“显存占用”。

### KernelAgent与KernelPro [R8–R10]

KernelAgent相关源码体现Profiler到瓶颈诊断的实现边界；KernelPro论文描述将原始指标转换为有操作含义的指导。因此，“Profiler+LLM”或“结构化反馈”不足以独立主张新颖性。

借鉴接口分层和按需诊断，不直接复制NCU计数器、NVIDIA阈值或预设因果结论。KernelPro本次所读版本写明代码待发表后发布，本文只把它作为论文依据，不声称检查了其工程实现。

### ATREX/AKA [R11–R12]

借鉴源码快照与评测绑定、独立验收、成对ABBA比较及经验库的证据门禁。保留DSH和现有runner，抽取机制，不整体更换框架。

晋升建议：A旧候选/B新候选交错测量，多组记录后才决定替换；收益实用门槛与确认样本数在开发集冻结。复测计费，冻结最终候选后再独立确认。ABBA不能消除严重设备争用，正式运行仍需稳定授权时段。

知识库先用少量本地JSON/Markdown：硬件、编译器提交、数值合同、适用shape域、补丁、证据ID、失败与回退。最终测试结果不回流知识库后再称独立验收。

### JustGoal [R13]

2026年10月预印本提醒：专用机制应与同模型、同任务范围的简单Agent比较，其单形状与完整工作负载结论并不相同；不能推成所有Agent框架无用，也不能直接推到BW1000。

本项目增加一个本地透明基线：相同DSH、模型、合法工具、HCU示例、任务与预算，仅不给自研生命周期排序、校准器和诊断策略。独立评价器与安全规则不移除。它借鉴该比较问题，不称完整复现JustGoal。

### Welder、ROLLER、Ansor、KernelEvolve [R14–R17]

既有工作已涉及数据复用、资源感知分块、成本模型与反馈搜索；这些通用概念不是本课题独占的新颖点。KernelEvolve的搜索图/轨迹与知识复用可启发小规模候选档案，但不需要复制完整MCTS或多Agent。

## 4. 推荐收敛为两项研究问题

**RQ1：** 在相同候选空间与预算下，区分读写/重算/启动的生命周期特征，加上按成本获取的编译反馈，是否改善BW1000融合任务的候选排序与最终性能？

对照：形状/参数特征；加入逻辑读写/尾块；加入分层存活；再加实际可得编译反馈。失败、误筛、无收益与成本全部报告。

**RQ2：** 在相同候选上限和独立等时间预算实验下，区分生成、测量、复测、诊断与停止的反馈决策，是否比固定分配预算更有效？

先做“固定测量 vs 分级测量+独立晋升”的简单实现，再决定是否加入预计收益/预计成本排序。不把使用现成回归器或增加一个工具称为方法创新。

Agent是执行这些决策的系统载体；可信评价器是实验基础；知识库与形状选择是可选增强或验证场景。研究结论由实验决定。

## 5. 与26周计划的增量对齐

| 原窗口 | 本次改进 | 可检查产物 |
|---|---|---|
| W3评价器 | 增加交错复测、源码/二进制/输入合同绑定，异常分类 | tests/test_promotion.py、配对原始采样 |
| W7基础与强基线 | 区分HCU调优内核和上游教学示例 | baseline_registry.json：源码版本、等价性、覆盖、计时 |
| W8文献/预实验 | 加入原生调优与简单同模型Agent比较问题 | related_work_matrix、两个可被推翻的研究假设 |
| W11生命周期 | C09碰撞审计、作用域/单位/来源明确的特征 | features_v2.py、碰撞组与特征消融 |
| W12预算搜索 | 真实回调、分级计时与总成本台账 | online_trace、候选曲线和墙钟曲线 |
| W14选择器 | 行数/宽度共同判断，按shape区间验证 | frozen_policy、分布内/外与回退报告 |
| W19反馈实验 | F3同信息结构化；专家知识和动态Profiler另行消融 | feedback_schema、信息来源对照表 |

不增加新的强制平台或算子，不改变13周硬截止的审批要求。设备或权限不足时先保留明确阻塞，不将缺失字段填成0。

## 6. 最小预实验：先验证特征是否有用

在既有开发集选择 `(B,D)=(128,1024)、(32,8192)、(7,1003)`，比较Residual+RMSNorm三种结构；每种结构先选择4个实际可编译的配置，共36个“结构/配置—形状”组合。此数仅为预实验规模建议，不替代正式8形状与最终验收。

每组合先做开发正确性检查，再记录完整调用时间、各项成本、逻辑读写量、启动数、工作区及可取得的编译资源。计时重复和失败同样保存。比较旧/新增特征是否改善排序；全部实测表只用于后验分析或明确的离线回放，在线策略不得提前读取未测标签。

即使实测R0/R2时间接近，也应保留结果；不能因理论上不同就预设必须有性能差距。若特征没有增量价值，先检查模型和任务条件，不立即升级为复杂多Agent。

## 7. 配套静态审计复现

附件`audit_v2_features.py`仅针对可信的原v2代码包；需要其原有NumPy依赖。命令：

```bash
python audit_v2_features.py --package-root /你的路径/hlk_code_v2 --out v2_feature_audit.json
```

预期原版输出81个Plan、8组C09向量、24组C10预测输入。报告含源文件SHA256，源码变化可导致计数变化；脚本不启动GPU、不计时、不修改原代码。C10生成的合成时延/状态不进入审计输出或结论。

## 8. 来源登记与核查深度

以下均为本次实际访问的官方仓库、官方会议页或论文页面；链接供后续阅读。main分支会变化，本次没有取得并验证所有远端commit SHA；正式复现实验需记录实际检出提交。论文不能运行的部分不称“工程复现”。

| ID | 来源与核查层次 | 入口 |
|---|---|---|
| R1 | TileLang-Hygon官方README，HCU支持与示例分层 | https://github.com/tile-ai/tilelang-hygon |
| R2 | AutoTuner实际源码，配置/缓存/评测/提前终止 | https://raw.githubusercontent.com/tile-ai/tilelang-hygon/main/tilelang/autotuner/tuner.py |
| R3 | Persistent GEMM实际源码，配置与编译组织 | https://raw.githubusercontent.com/tile-ai/tilelang-hygon/main/perf/gemm/persistent_gemm.py |
| R4 | KernelBench官方评测说明 | https://raw.githubusercontent.com/ScalingIntelligence/KernelBench/main/EVAL.md |
| R5 | KernelBench计时实际源码 | https://raw.githubusercontent.com/ScalingIntelligence/KernelBench/main/src/kernelbench/timing.py |
| R6 | KernelBench静态检查实际源码，能力有限 | https://raw.githubusercontent.com/ScalingIntelligence/KernelBench/main/src/kernelbench/kernel_static_checker.py |
| R7 | KernelBench-Verified论文相关评测与限制；配套仓库 | https://arxiv.org/html/2607.16241 ; https://github.com/facebookresearch/kernel_bench_verified |
| R8 | KernelAgent官方项目/架构说明 | https://github.com/meta-pytorch/KernelAgent |
| R9 | KernelAgent瓶颈分析实际源码 | https://raw.githubusercontent.com/meta-pytorch/KernelAgent/main/triton_kernel_agent/opt_worker_component/prescribing/bottleneck_analyzer.py |
| R10 | KernelPro论文方法与代码发布声明；未复现工程 | https://arxiv.org/html/2606.26453 |
| R11 | ATREX/AKA官方仓库与设计文档 | https://github.com/alibaba/atrex-kernel-agent ; https://raw.githubusercontent.com/alibaba/atrex-kernel-agent/main/docs/design.md |
| R12 | AKA知识库设计文档 | https://raw.githubusercontent.com/alibaba/atrex-kernel-agent/main/gpu-wiki/README.md |
| R13 | JustGoal预印本，同模型/任务范围比较与限制 | https://arxiv.org/html/2610.36434 |
| R14 | Welder，OSDI 2023官方摘要页；未声称完整复现 | https://www.usenix.org/conference/osdi23/presentation/shi |
| R15 | ROLLER，OSDI 2022官方摘要页；未声称完整复现 | https://www.usenix.org/conference/osdi22/presentation/zhu |
| R16 | Ansor论文摘要与方法定位 | https://arxiv.org/abs/2006.06762 |
| R17 | KernelEvolve论文相关搜索方法章节；不声称取得工程 | https://arxiv.org/html/2512.23236v1 |

最终建议：先用C09审计和小规模真实结构对照证明“模型需要哪些区分信息”，再增加复杂的搜索与诊断。优先顺序是可信证据、合理强基线、可区分特征、预算决策，最后才是扩大自动化功能。


# v4增量：将建议落实为优秀线证据模块

## 本轮已实现的代码级改动

1. 新增 `features_v3.py`，把候选表示拆成逻辑读字节、逻辑写字节、启动次数、重计算量、尾块、分存储逻辑峰值、线程/行映射，并给出源码估计与编译字段的来源标记。
2. 新增资源特征碰撞审计。审计同时区分“完整候选字段”与“资源字段”，不再用包含全部参数的key掩盖资源特征碰撞。当前教学候选为243个，完整字段向量243组，资源向量141组，资源碰撞组69组；这些都是静态代码统计，不是硬件性能结论。
3. 新增 `promotion_v3.py`，在候选晋升前检查编译和正确性，样本不足或IQR过大时要求复测，并将分项成本与实际墙钟分开，避免重复计费。
4. 新增 `cross_call_correctness_v3.py`，检查不同输入、输入不变性和切换输入后再次调用首个输入。
5. 新增强基线登记、实验清单、F3结构化反馈和同模型简单Agent基线模板。

## 本轮没有声称完成的内容

BW1000/HCU实测、TileLang-Hygon原生调优器适配、DSH真实调用、Profiler字段、L40实验和正式搜索结果仍需在团队环境完成。v3模块只是把优秀线的证据要求变成可执行模板和CPU侧逻辑。

## 研究判断更新

当前最值得验证的不是再增加Agent角色，而是：

- 增加读写、启动、重计算和生命周期特征后，候选排序是否有增量价值；
- 在相同候选空间、16/32/64预算和总成本口径下，校准搜索是否优于静态/原生调优器/简单Agent；
- F3结构化反馈是否在不额外注入专家答案的情况下改善决策；
- 这些收益能否在两组融合任务和未见形状上复现。


## 9. Profile 驱动 Agent：从候选搜索到反馈闭环

### 9.1 改进判断

现有方案已经包含候选生成、正确性和成本记录，但如果 Agent 只根据参数和最终运行时间继续试错，仍然无法解释“为什么要换策略”。本轮将 Profile 作为中间反馈信号，形成：

```text
候选生成 → 编译/正确性 → 短测 → 选择性Profile → 瓶颈诊断 → 策略切换/局部搜索 → 复测
```

Profile 不取代硬件实测，也不意味着每个候选都要完整 Profiling。建议采用分级测量：所有候选做编译和正确性，合法候选做短测，Top-K、异常候选和新策略代表做 Profile，最终晋升候选做配对复测。

### 9.2 ProfileAdapter 和证据字段

新增 `ProfileAdapter` 设计，将 BW1000 Profiler 的文本、JSON 或 CSV 字段统一为：运行时间、计算利用率、带宽利用率、占用率、寄存器、共享空间、逻辑读写、kernel launch 数、启动开销、临时写回和停顿比例。每条记录绑定候选 ID、源码/二进制版本、输入合同、硬件、编译器、缓存状态和采样时间。缺失字段必须带原因，不得填 0。

论文中应区分：

- **实测字段**：Profiler 或编译器直接给出；
- **静态估计**：由形状、dtype、代码和候选配置估算；
- **解释字段**：Agent 或规则根据实测数据生成；
- **最终结论**：只有经过复测和独立复现才可进入结论表。

### 9.3 按瓶颈选择动作

| Profile 现象 | Agent 可优先尝试 | 需要避免的误导 |
|---|---|---|
| 启动开销高、计算利用率低 | 减少阶段、融合、增大单次处理粒度 | 只增加计算 tile |
| 带宽高、计算低 | 向量化、复用、减少中间写回 | 只增加 pipeline |
| 寄存器/临时空间高 | 缩小 tile、降低 pipeline、减少融合 | 继续扩大资源占用 |
| 计算利用率高 | 增强数据复用、调整 tile 和布局 | 仅按读写量判断 |
| 停顿或同步高 | 改归约树、减少同步、切换归约策略 | 把任何慢都归因于线程数 |
| 复测波动高 | warmup、交错复测、环境检查 | 直接宣布加速 |

这些是决策先验，不是 BW1000 的硬件事实；正式阈值必须以基线噪声和平台实测校准。

### 9.4 策略切换而不是无限局部调参

`two_stage_reduce` 失败时，Agent 不应无限改变 `threads`、`vector_width` 和 `reduce_tile`。每个策略需在注册表中声明适用条件、独立预算、失败动作、回退策略和连续无改善上限。例如：局部搜索 8 个候选，连续 3 次无改善后切换到 `hierarchical_reduce` 或 `vectorized_single_stage`；所有策略均未超过基线时返回基线并生成 `target_not_met` 报告。

候选必须先经过合法性校验和去重。成功晋升要求正确性通过、资源约束通过、配对复测稳定且中位数达到收益阈值。失败候选仍然消耗预算并进入成本账本。

### 9.5 LLM 在闭环中的位置

第一版不需要微调大模型。LLM 的输入是算子规格、策略注册表、代码模板、Profile 摘要、历史候选、失败原因和剩余预算；输出为结构化的诊断、下一策略、候选参数、风险和是否需要 Profile。输出由规则校验器过滤，编译器、正确性评价器和 BW1000 结果决定是否接受。

因此，模型的贡献不是“凭空知道最优参数”，而是将结构化反馈转化为下一轮可执行假设。持久化能力来自实验历史和候选数据库；如果后续数据量足够，再增加性能预测器，暂不把强化学习或大模型微调设为主线。

### 9.6 新增研究问题与对照实验

建议增加一个明确问题：

> 在相同候选空间和总成本下，Profile 驱动的策略切换是否比只根据运行时间的搜索减少无效候选，并提高最终性能或单位成本收益？

至少比较：

1. 只看运行时间的搜索；
2. 运行时间加 Profile 规则；
3. 运行时间加 Profile 规则和 LLM 建议；
4. 固定策略预算；
5. 分级测量、动态切换和基线回退。

记录候选数、编译失败、正确性失败、Profile 次数、组件成本、墙钟时间、最终性能、波动和回退次数。无收益或失败也必须保留，不能只报告 Agent 成功案例。

### 9.7 对当前优秀线的影响

本轮改进提高了方法闭环和可解释性，但没有替代真实 BW1000 证据。仍需在团队环境完成：Profiler 字段映射、HCU/DSH 真实调用、平台阈值校准、强基线、两组融合任务和独立复现。若 Profile 驱动方案在某个算子上没有收益，应将其作为适用范围或负结果报告，而不是强行扩大结论。


# 韩灵康：HLK BW1000 环境约束与具体实施路线

本文件把《HLK_实验环境安装与使用》中的实际环境记录转换为毕业设计执行路线。环境记录表明，G1“环境可运行”已经通过：指定 BW1000 上的 PyTorch 计算通过，TileLang-Hygon 可以编译运行 HCU 内核，hipprof 可以采集 HIP API、Kernel、CSV 和数据库轨迹。这个结果只说明工具链可运行，不能直接写成“算子已经加速”或“正式性能验收通过”。

## 1. 当前环境合同

| 项目 | 固定值 | 执行规则 |
|---|---|---|
| 项目目录 | `/home/ubuntu/hlk` | 所有实验从此目录进入 |
| 激活入口 | `source env/activate.sh` | 每个新终端重新执行 |
| 物理卡 | card1，PCI `0000:2b:00.0` | 只使用已授权物理卡01 |
| 设备标识 | `TEH96408080601` | 正式实验前复核 |
| HIP 原始编号 | 1 | 设置 `HIP_VISIBLE_DEVICES=1` 后逻辑编号为 `cuda:0` |
| 架构 | `gfx936:sramecc+:xnack-` | 编译目标为 `hcu`、`mcpu=gfx936` |
| Python | 3.10.12 | 使用项目 `.venv` |
| DTK | `/opt/dtk` → `/opt/dtk-25.04.2` | 不修改公共安装和软链接 |
| DCC / Clang | 25.08.0-0 / 17.0.0 | 与正式实验一起冻结 |
| PyTorch / HIP | 2.5.1+das.opt1.dtk25042 / 6.3.25405 | 不直接升级或替换 |
| TileLang-Hygon | 0.1.12+cuda.git28bb2c7e | 源码固定为 `28bb2c7e214323efdebefea7d4772970db48c6c0` |
| TVM-FFI | apache-tvm-ffi 0.1.11 | 记录 pip 快照 |
| DLPack | 0.1.5+hlk.hip1 | 使用当前 HIP 源码构建补丁 |
| NumPy | 1.26.4 | 只按锁定环境使用 |

TileLang 的 “+cuda” 是打包标签，实际构建启用 HCU/ROCm，目标是 HCU 和 gfx936。不能根据包名把它当成 NVIDIA CUDA 环境。

## 2. 每次实验的固定入口

在服务器新终端依次执行：

    cd /home/ubuntu/hlk
    source env/activate.sh
    python scripts/probe_device_mapping.py
    python scripts/smoke_torch.py
    python scripts/smoke_tilelang.py
    python -m pip check

机器重启、驱动重载或设备枚举变化后，必须在没有设置设备屏蔽变量的新 Shell 中先运行设备映射脚本。确认 PCI 地址仍为 `0000:2b:00.0`、物理卡仍为 card1、HIP 原始编号仍为1，才重新激活并运行计算。逻辑 `cuda:0` 不等于物理卡0。

每次复核保留：

- `env/environment.json`、`env/packages.txt`、`env/constraints.txt`、`env/device_mapping.json`；
- `reports/env/smoke.json` 和不可覆盖的 `reports/env/smoke_cold.json`；
- `reports/env/pip_check.log`；
- `logs/env/build_tilelang_compatible.log`、`logs/env/smoke_tilelang_compatible.log`、`logs/env/reentry_validation.log`；
- `reports/env/profiler/<run_id>/` 下的原始 Profile 文件。

## 3. 阶段 G1：环境复核

**输入：**环境 JSON、依赖快照、设备映射、固定源码提交和 DLPack 补丁。

**操作：**核对设备和版本；运行 smoke_torch、smoke_tilelang、pip check；记录 `torch.__version__`、`torch.version.hip`、设备名、架构和磁盘余量；确认冷编译和新进程复现。

**通过条件：**设备映射正确，真实 PyTorch 计算通过，HCU 内核可编译和执行，依赖无破坏，冷编译和新进程证据存在。

**失败分流：**PCI 或 HIP 编号变化时重新做未屏蔽设备映射；HCU 编译失败时先查 DCC、目标架构和 TileLang 提交；pip check 失败时恢复锁定环境；冷编译失败时检查缓存；新进程失败时检查激活脚本和环境变量。当前记录约剩26GB根分区空间，空间不足时只清理已确认的临时输出和旧压缩包，不删除 `.venv`、`third_party`、`packages` 或源码。

## 4. 阶段 G2：Add + ReLU 首题四件套

首题固定为 FP32 `y = relu(a+b)`，测试 N=1024、N=1003，种子0、1、2，至少包含一次冷编译和一次新进程复现。四件套是：PyTorch 参考、HCU 实现、正确性评价器、独立计时器。

N=1003 用来检测尾块。block=256 时逻辑位置为1024，合法位置1003，必须屏蔽21个越界位置；错误的整除网格会漏掉235个合法元素。反例先用 CPU 索引检查器验证，不在共享设备上运行删掉 mask 的越界内核。

正确性必须检查输出、shape、dtype、device、最大误差和输入不变性。计时必须预热、重复调用并同步，记录正常调用墙钟，不能只报一次调用或缓存命中时间。输出包括生成的 `.hip` 源码、源码哈希、编译日志、运行日志、正确性 JSON、独立计时结果和失败分类。

G2 的第一目标是证明评价器、编译器、运行入口和日志链路可信，不要求首题立即超过 PyTorch。

## 5. 阶段 G3：hipprof 和分级测量

环境记录确认 hipprof 已经成功采集短任务。实际接入先执行 `which hipprof` 和 `hipprof --help`，使用服务器上已经验证过的采集入口，并把完整命令写入 manifest，不凭空假造参数。

采用四级测量：

| 层级 | 对象 | 内容 |
|---|---|---|
| L0 | 全部候选 | 编译、正确性、短测 |
| L1 | Top-K 和新策略代表 | warmup、重复计时、波动 |
| L2 | 当前最佳、异常候选、策略切换候选 | hipprof 瓶颈诊断 |
| L3 | 最终候选和强基线 | 交错复测、独立进程和论文证据 |

ProfileAdapter 把原始文本、CSV、JSON 或数据库导出统一为运行时间、计算利用率、带宽利用率、占用率、寄存器、共享空间、kernel 数、启动开销、临时写回和停顿比例。缺失字段保留为空并写原因，不填0。Profile 采集成本单独计入账本。

## 6. 阶段 G4：五个基础算子

G2 和 G3 稳定后，按 ReduceSum、Softmax、RMSNorm、MatMul 的顺序扩展。每个算子都经过：参考实现、朴素 HCU、正确性、独立计时、选择性 Profile、一个可解释优化候选、失败或回退记录。

- ReduceSum：归约轴、非整除输入、两阶段临时区；
- Softmax：最大值归约、指数稳定性、归一化精度；
- RMSNorm：epsilon、累加精度、权重形状；
- MatMul：M/N/K、tile、尾块、累加精度和强基线。

五组都要保留失败 shape 和未加速结果。最终目标数值必须在开发集上校准并由导师确认，不能从 CPU 或合成数据推导。

## 7. 阶段 G5：两个融合算子

分别对照分离和融合结构：

- `MatMul → Bias → SiLU` 与 `MatMul + Bias + SiLU`；
- `Residual → RMSNorm` 与 `Residual + RMSNorm`。

记录 kernel 数量、逻辑读写、中间张量、寄存器、临时空间、完整调用时间和正确性。融合后资源超限或性能退化时回退成熟非融合基线，退化结果保留。

## 8. 阶段 G6：Profile 驱动 Agent

Agent 输入为算子规格、当前候选、归一化 Profile、失败历史、策略注册表、剩余预算和基线。规则层先限制合法动作，模型只提出结构化诊断、下一策略和候选参数，编译器和硬件对建议进行裁决。

控制顺序：

1. 人工冻结策略注册表和硬约束；
2. Agent 读取当前候选、Profile 和历史；
3. 规则层给出允许和禁止动作；
4. 模型输出结构化 JSON；
5. 合法性校验器去除重复、越界和超资源候选；
6. 编译、正确性、计时和按需 Profile；
7. 连续3次无改善时切换策略；
8. 预算耗尽或所有策略失败时返回基线和失败分析。

当前环境记录说明模型/DSH部分暂留空。先用本地结构化回放验证调度逻辑，再接真实服务，避免把模型接口问题和 HCU 性能问题混在一起。

## 9. 阶段 G7：正式实验冻结

冻结物理设备和逻辑映射、软件版本、输入和 dtype、16/32/64 候选预算、缓存规则、Profile 触发规则、warmup、重复次数、正确性容差、基线、失败计费、最终测试集和结果是否允许回流搜索。最终测试集开封后不能修改策略、阈值和特征。

## 10. 阶段 G8：独立复现

从新的 Shell 或独立目录重新激活，重做设备映射，使用冻结 manifest、固定提交和固定输入。复现记录包括设备、版本、源码哈希、缓存状态、正确性、性能、Profile 状态及与主实验的差异。最终论文性能句子必须能定位到 run ID、原始日志和脚本。

## 11. 证据目录

建议在 `/home/ubuntu/hlk` 下使用：

    reports/correctness/<task_id>/<run_id>.json
    reports/benchmark/<task_id>/<run_id>.json
    reports/profile/<task_id>/<run_id>.json
    reports/agent/<task_id>/<run_id>.json
    reports/reproduction/<task_id>/<run_id>.json
    logs/compile/
    logs/runtime/
    logs/profiler/
    logs/agent/
    candidates/<task_id>/<candidate_id>/
    manifests/<run_id>.json
    archive/<date>/

每个 run_id 必须能找到设备、版本、输入、源码、候选、成本、日志、Profile、结论和复现状态。

## 12. 禁止事项

- 不升级 PyTorch，不安装另一个 TileLang 发行包；
- 不移动 editable TileLang 源码，不修改公共 DTK、驱动或软链接；
- 不在未核实设备映射时运行计算；
- 不在没有授权时执行模型生成代码；
- 不把 CPU、合成搜索或离线回放写入论文性能表；
- 不删除失败日志，不把 Profile 缺失填成0；
- 不在共享设备上用单次运行宣布加速。

## 13. 现在开始的最短路线

1. 新终端进入项目并激活；
2. 完成设备映射、smoke 和 pip check；
3. 固定 card1、PCI、逻辑 `cuda:0`、`gfx936` 和 TileLang 提交；
4. 完成 Add + ReLU 的 N=1024/1003、三种子、冷编译和新进程证据；
5. 使用批准的独立计时入口完成短测和复测；
6. 对首题代表候选采集一次 hipprof；
7. 运行 ProfileAdapter，生成统一 JSON；
8. 让 Agent 提出一轮结构化建议；
9. 由编译、正确性和实测决定保留、切换或回退；
10. 只有完成上述闭环，才进入 ReduceSum。

任何一步阻塞，都登记阻塞和负责人，不通过更换版本、放宽容差或删除失败样本来推进进度。
## 环境落地复核结论

基于 HLK BW1000 环境记录和对 v5 代码、流程、工作簿的独立审查，当前设计详细度已经足够进入服务器实施，但真实落地程度应分层表述：

- 已可执行：环境契约检查、Profile 解析、瓶颈诊断、策略切换、基线回退、本地调度回放和工作簿证据登记。
- 部署后可执行：真实版本/设备预检、G2 Add+ReLU、hipprof 采集、真实 HCU 候选编译和 Profile 归一化。
- 仍有外部前提：DSH/模型服务权限、真实 hipprof 命令和数据库导出规则、正式同空间同预算对照、独立复现和正式性能验收。

本次复核新增了设备映射双路径、v5 工具部署说明、G2/G3 命令冻结、G4/G5 任务矩阵、G6 服务清单、G7 冻结清单、共享卡状态和失败事件日志要求。`env_preflight_v5.py` 也改为保守状态聚合：版本、pip、设备映射或架构不匹配时阻塞，磁盘低于警戒线时返回 warning，不能仅因路径存在就判定环境可用。

Profile 归一化器目前是保守起点。若 hipprof 数据库同时包含 summary 行和 per-kernel event 行，正式接入前必须在服务器上确认导出层级、去重键和聚合规则，不能直接把示例求和结果写入论文。
