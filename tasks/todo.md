# 完整工程任务清单

## 生成 G0 后的优化改造

2026-12-15 [六窗验收后的改进方案](../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#六窗验收后的改进方案)待实施。先做历史候选统一复测和父版回放，分别攻克三项已有候选和三项结构问题。以 30 次源码决策的 13 次有效计时为旧基线，随后做多起点和共享首稿对照。不得预记收益。

2026-12-15 [合并版六窗验收](../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#合并版六窗验收)完成，93 项稳定通过，6 项矩阵未过线，1 项参考计时波动。优先复验普通 M03、融合 L01、L02 的固定组候选，再验证普通 M04、L01 和融合 L04 的新方案。

2026-12-15 [核体改写实卡复测完成](../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#五个目标的同卡复测)。五个目标中反馈组对 PyTorch 达标三个。待合并三项胜出改写后全量回归，继续定位普通 M04 和融合 L04。

2026-12-15 已完成[首批模型源码改写](../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#首批模型改写与断点)的离线阶段，待 4 号卡空闲后执行隔离编译、数值门禁、逐轮 Profile 和同卡独立复核。

2026-12-15 [十算子源码对照与改造计划](../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#从调度选择到核体改写)已整理。待实现当前命中函数提取和受限核体改写。先用 LayerNorm 检验改写能力，再挑战矩阵 M04 和融合 L03、L04。历史模板收益与模型新实现分开统计。

2026-12-15 [继承优化主测](../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#继承最优版本的三组对照)已完成。反馈组 92/100，固定 95/100，主动探索补测六处新增收益另计。后续在新起点复核主动探索，重点攻克两题 M04、融合长 K、动态 Profile 和模型结构编辑。

2026-12-15 用户调整目标，按[以多轮 Agent 为核心的优化方案](../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#以多轮-agent-为核心的优化方案)推进。工程目标为最终完整调用严格快于 PyTorch 1.5 倍，G0 用于衡量稳定增量。先改造父版继承、逐形状反馈和整版回退逻辑，再用普通矩阵 M01、M02、M04、L01、L03 验证。增加同预算无反馈模型对照。此条为待实施计划，历史主测不重标。

2026-12-15 [逐形状调度和控制组](../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#逐形状调度与自主性对照)已覆盖同一组 G0 的 100 个形状。模型与固定组均有 59 项稳定提升，直接比较未证明模型更优。下一项是在新几何上验证先做低成本搜索、再由模型针对未解决瓶颈改变算法的增量。

2026-12-15 [十题全流程及跨列宽验证](../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#十算子完整开发复测)已收齐，双达标 2/100。优先恢复 LayerNorm 和 ReduceSum 的有效提案，验证 MMAC 作为模型可选动作的独立贡献。保留超宽尾列退化原始记录，后续使用新留出集。

2026-12-14 [十算子完整开发复测](../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#十算子完整开发复测)已完成硬件指导覆盖及 CPU 参考预检。跟踪独立交付、实际变图、候选确认、回退、双基准 100 形状与未完成原因。另查跨列宽面板的独立迁移结果。

2026-12-14 [新 G0 全流程](../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#reducesum-新源码与扩展行数复测)对 G0 四项稳定获益，4096 行补偿版已验对。后续独立验证未调优的行列组合。

2026-12-14 [L04 保序归约](../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#reducesum-l04-保序归约)完成逐位对照、固定与模型调度和十形状复核。对 G0 4/10 获益，双达标 1/10。仍需多起点消融。

2026-12-14 [V3 专项](../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#reducesum-v3-硬件诊断与组合搜索)完成 PMC、控制实验和同预算三轮开发对照。L02 专项约 1.03×，整组未新增获益。待做受约束计算片段、多起点消融及 L04 精度保护。

2026-12-14 [精简反馈实测](../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#reducesum-精简反馈与机制切换)已在 L02/L04 验证跨机制决策、逐候选 Profile 和独立回退。输入 947 tokens，双基准 1/10，R12 多起点贡献尚未验证。

2026-12-14 [新起点复测](../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#reducesum-新生成起点完整复测)已完成第二个具体模板交接与携带编译资源的真实两轮决策。L02、L04 未获益。R12 多起点一致协议、封存评价与逐项双达标仍未完成。

2026-12-14 [三分支开发验证](../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#reducesum-三分支与模型对照)。R09 与 R12 单起点固定/模型同提案数已完成。G0 稳定获益 3/10，双达标 1/10。待验证静态资源提示的增量以及多起点消融。

2026-12-14 [启动路径复测](../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#reducesum-启动路径与双行组合实测)。R04 已补 prepared 十形状 Profile 与启动开销配对。R09 已验证 M03/L03 双分支继承和宽行计划冻结。R10 新组合通过完整调用和六形状回归。R12 尚缺新路径下真实模型对照和多起点消融。双 1.5× 为 1/10。

2026-12-14 [先导进展](../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#reducesum-逐形状选择先导实测)与[宽行搜索](../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#reducesum-宽行搜索与调用成本实测)。勾选仅覆盖 ReduceSum 受审 G0 开发范围。R02 缺全部历史回放。R04 已采十形状 Profile、三进程空核和同卡拷贝，缺正式校准。R07–R09 已完成固定与模型各三次提案、L03 继承、失败分支回退与重新验对，仍需通用预算、跨阶段恢复和费用核对。R10 预登记开发留出 102/102 通过，完整运行时路由验收待补。R12 单起点没有新增收益，尚缺多起点 A–E。新入口 agent/reduce_budget.py 和 agent/reduce_holdout.py 未替换原评分入口。

2026-12-14 计划，详细指标见 [实施方案](../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#生成-g0-后的优化改造方案)。各项按依赖执行，括号内为预计涉及文件数，含测试。检查点由执行者复核证据并记录尚未达到的目标。

- [x] **R01 冻结基线及质量资格**（无依赖，3–5）。在 `agent/generation_evidence.py`、`runner/weekly.py` 及验收测试绑定 G0 来源。复现 L04 反例，原 168/170 不得判通过。用换源码、换设备、换输入负例验证拒绝交接。
- [ ] **R02 重放旧验收**（无依赖，2–3）。在 `tests/test_source_campaign.py` 等加入只读回放。旧判定逐项一致，识别 Softmax L01 局部收益、越界改动和 ReduceSum L02 波动，全程零模型请求。
- [x] **R03 逐形状筛选**（R02，3–5）。调整 `agent/source_scoring.py`、`agent/source_campaign.py`、`optimization/qualification.py` 的新策略。以两次 A/A 和三次 A/B 的模拟数据验证持平、缺测、方向冲突及相对当前最佳的提升。局部确认不得直接更新发布版。
- [ ] **检查点一**。回放无历史改写，质量失败、作用域不符与性能失败可区分。R01 缺合格 G0 时单列阻塞，后续开发仅限诊断。

- [ ] **R04 逐形状证据绑定**（R01，3–5）。联调 `runner/profile.py`、`optimization/profile_ingest.py` 与 `optimization/hardware_guidance.py`。M03/L03 请求各有自身证据，错误使用 L04 时拒绝，缺失计数器显示 unknown。
- [x] **R05 实现双行变换**（R02，2–4）。在 `optimization/source_transforms.py` 和 `tests/test_source_transforms.py` 测试单二维并行域、尾掩码及唯一写者。模板不匹配、错误父哈希和重复图必须拒绝或去重。
- [x] **R06 无模型对照**（R03–R05，3–5）。复用 `optimization/search_protocol.py`、`runner/compare.py`，完成 M03/L03 同卡网格核验、十形状质量检查和独立配对。核对模型请求数为零，报告成本与反证。
- [x] **检查点二**。至少一个正确且实际不同的设备图进入计时。若没有稳定收益，记录原因并先试方案中的下一个轴。未证明收益前不扩大全量模型实验。

- [ ] **R07 受约束策略输出**（R04–R05，3–5）。在 `agent/source_campaign.py`、`agent/role_prompts.py` 复核决策 ID、父版、单轴、参数和作用范围。回放无证据与越界请求，输出 Token 统计，确认无隐藏样本进入提示。
- [ ] **R08 修复与费用分账**（R07，3–5）。在 `agent/source_repair_feedback.py`、`agent/source_campaign.py` 回放 base、acc、嵌套并行与数值失败。复核一次同因修复后换分支，超时与未知回执不重发，重启不重复计费。
- [ ] **R09 跨阶段迭代**（R03、R06–R08，3–5）。联调 `optimization/stage_protocol.py`、`agent/source_campaign.py` 与搜索记录。验证当前最佳版会传入下一轮、G0 不变、无收益能切换机制、无提案额度不再采无用 Profile。
- [ ] **检查点三**。一次真实模型先导能从 G0 到不同设备图再回传测量。核对策略来源、失败计数、预算停止和安全回退，收益单独判定。

- [ ] **R10 组合验收**（R09，3–5）。验证 `optimization/dispatch_policy.py`、`optimization/runtime_dispatch.py` 和 `optimization/qualification.py` 的真实入口。十形状逐个核对运行分支、端到端开销、未知形状回退和留出隔离，拒绝拼接成绩。
- [ ] **R11 Softmax 迁移**（R10，3–5）。扩展 `optimization/source_transforms.py` 和 `agent/operator_skills.py`，重放四类历史错误，验证稳定归约、行和、尾列与动态输入。按相同流程提交 G0 和组合的十形状独立对照。
- [ ] **R12 消融实验**（R10–R11，3–5）。复用 `optimization/agent_evidence_study.py` 和 `optimization/study_runtime.py`。先验证 A–E 起点、候选池和预算绑定，再按冻结方案开展多起点配对。覆盖无收益、提前停止、零有效候选和整轮回退。
- [ ] **检查点四**。完整证据能重建各形状选择及 Agent 对无模型基线的净贡献，所有未达目标项仍列出。未经独立验收不晋升，不改 P7/P8 状态。

软件验证在隔离 Linux 检出使用 `python -m unittest discover -s tests -p 'test_source_campaign.py'`，按切片将模式换为 `test_source_transforms.py`、`test_dispatch_stage_protocol.py`、`test_hardware_guidance.py`、`test_source_repair_feedback.py`、`test_runtime_dispatch.py` 及新增测试。实卡检查另做八卡准入、容器编译、设备包评分及同卡独立确认，单测不代替实测。

## GitHub 仓库接入（2026-12-10）

- [x] 明确毕设主线、配套学习及成果引用规则。
- [x] 只读采集 BW1000 当前源码，逐文件核对本地重叠文件。
- [x] 保留毕设与学习原始 Git 历史、未提交源码和学习工作文件。
- [x] 建立根入口、工具交接、证据索引、导入清单和忽略规则。
- [x] 完成入库范围、凭据、链接、原始字节和 Linux 软件测试核验；固定部署 518 项通过，新检出路径绑定限制独立记录。
- [x] 创建私有 GitHub 仓库、推送并核验 `main` 与两份导入前历史标签。
- [ ] 后续服务器接入：先比较现有工作树、部署依赖与 GitHub 版本，再独立验证切换；本次不在现有部署目录直接拉取。
- [ ] 独立检出迁移：创建 `temp/`，解决投影冻结配置中的原部署绝对路径及派生哈希绑定；保留旧记录与校验强度，重新登记新部署身份后复核完整软件测试。

## P0 当前冻结实验收口

- [ ] 核对暂停断点和 740 份证据清单
- [x] 恢复独立搜索剩余 12 个预算结果
- [x] 恢复 F0–F3 未完成组并处理未知模型响应
- [x] 完成搜索结束后的两个低负载源码复测窗口
- [x] 回归暂停、恢复、准入、进度和缓存键改动
- [x] 审查后合并稳定的运行时改动

## P1 可扩展任务与候选接口

- [x] 定义 TaskAdapter 和版本化任务契约
- [x] 定义 CandidateSpace、候选 IR 和源码快照
- [x] 定义分析器、Profile 解析器、选择器和后端注册接口
- [x] 为八项既有任务建立兼容适配器
- [x] 用一个新增任务完成统一接口的纵向验证

## P2 源码生成与修复

- [x] 抽象 ModelBackend 和模型请求回执
- [x] 完善源码提取、补丁应用和状态机
- [x] 增加语法、接口、数值契约和编译前检查
- [x] 完成 2048/4096 思考预算独立对照
- [x] 完成八项任务从零生成能力评估

## P3 Profile 与生命周期

- [x] 统一中间值生命周期和分层存储字段
- [x] 增加登记结构与新源码的特征提取器
- [x] 完成三种分析输入的等预算消融
- [x] 将写回、保留、重算和部分融合落为源码变换
- [x] 完成估计偏差、未知字段和误筛报告

## 框架优先连接验收

- [x] 六接口开放搜索与多来源候选接入
- [x] 成本账本、去重、未知终态与预算前缀
- [x] 统一可恢复项目调度与既有 Agent 连接
- [x] 多形状运行目录、可信回退与计算图组合
- [x] 证据发布、能力清单与小预算实机流程
- [x] 软件回归、恢复验证及本地证据闭包校验

## P4 成本可核算的开放搜索

- [x] 拆分提议、过滤、观测、更新、停止和选择接口
- [ ] 完成固定候选空间 16/32/64 预算复核
- [x] 接入源码变换和模型提议候选空间（工程接口已通，能力强化待做）
- [ ] 完成冷热缓存、超时、重复和等价候选记账
- [ ] 输出预算曲线、失败统计和总成本

## P5 Profile 驱动 Agent

- [ ] 完成公平 F0–F3 矩阵
- [ ] 接入证据引用、假设、预期和证伪条件
- [ ] 完成动作选择、拒绝和安全回退
- [ ] 分离相同正确起点与端到端生成评估
- [ ] 汇总有效补丁率、晋升率和综合成本

## P6 多形状与计算片段

- [ ] 冻结未见形状选择规则
- [ ] 计入分发、冷编译、工作区和回退成本
- [x] 完成 FFN 片段四路径的模型级调用（开发验收；独立正式实验待做）
- [ ] 输出实现数量、代码体积和缓存体积对照

## P7 BW1000 正式验收

- [ ] 冻结最终实验清单和提交哈希
- [ ] 封存五项基础任务最终测试集
- [ ] 完成五项基础任务正式正确性和性能
- [ ] 完成两项融合和 LayerNorm 正式报告
- [ ] 核对 1.2 倍验收线、负结果和波动规则
- [ ] 完成 claim-to-evidence 映射和最终证据包

## P8 L40 与最终交付

- [ ] 获取并记录 L40 合法环境
- [ ] 适配 CUDA 后端并建立同卡参考
- [ ] 完成代表任务的 L40 正确性和性能
- [ ] 完成交叉复现
- [ ] 完成论文图表、失败分析和答辩演示
- [ ] 生成最终交付清单并清理未授权内容

## 检查点

- [x] P0 运行时可暂停、恢复，冻结实验收口
- [x] P1 新任务可通过统一接口接入
- [x] P2 源码生成、修复、预算对照和八题能力评估完成
- [x] P3 生命周期分析改变候选构造并有等预算消融
- [ ] P5 Agent 能从 Profile 到源码到评测闭环
- [ ] P7 BW1000 正式验收和证据包完成
- [ ] P8 交叉复现和论文交付完成


## 工程负载与编译研究增量

- [x] 实现八卡只读扫描、运行级绑定、PCI 核验与隔离容器传递
- [x] 原生 HIP 硬件能力探针及工具链回执
- [x] 有来源的场景协议、资源预检和成熟基线
- [x] 归一化多线程与写回/保留/重算配对
- [x] 保存编译产物、启动及对应资源字段
- [x] 在合格窗口完成独立确认与方向裁决

- [x] 同一 FP32 库 GEMM 的单内核 epilogue 源码机制与两次确认
- [x] 同一设备码的上层延后输出分配、旧输出生命周期与 allocator 峰值对照

本节完成的是首轮开发研究。原 retain 的库对照得到确认，epilogue 只在 T128 超过最小收益线；分配顺序只确认显存峰值改善。未进行全形状运行时晋升，P4–P8 和正式验收勾选保持原状态。证据入口：results/engineering/bw1000_workloads/README.md。


## 真实轨迹与生命周期增量（2026-11-30）

- [x] 核查权重、推理/Agent服务和采集依赖，保存原始资源回执
- [x] 真实Qwen2.5-7B受控prefill/decode轨迹、形状/布局/长度桶/时间分母与语义映射
- [x] 两融合T1/128的none/logical/layered，两个种子、同动作预算的实际模型选择
- [x] 请求可见性和因果历史审计、独立确认、none胜者与生命周期胜者直接配对
- [x] 五法与三分析器的有限池因果前缀及耗尽说明
- [x] 评价端T32插值与完整FFN四路径两次实测
- [x] 软件回归、成本/失败、原始证据与本地归档

该增量未确认生命周期信息带来的时延收益；动作改变与显存峰值效应另列。24次模型请求均有回执，但仅为有限源码动作Agent，不能改标F0–F3任意补丁实验。T32为插值，真实未见维度族和P7封存集仍保持独立；有限池在16前耗尽，正式P4开放空间与P5/P6目标不因回放而提前勾选。详见 results/engineering/bw1000_workloads/trace_lifecycle01/next-stage-plan.json。


## agent_evidence02：独立搜索与F0—F3（2026-11-30）

- [x] 定位并修复新反馈模块导入，4项边界测试及259项全量回归
- [x] 八卡扫描、同PCI协议与服务指纹，冻结模型/源码/空间/种子/预算/门槛
- [x] 初始源码与同源Profile实机检查，F0—F3首个最小配对（seed17含F3截断失败）
- [x] 两融合五法16/32/64独立设备轨迹与耗尽/成本（20轨迹、160实际尝试，确认另列）
- [x] 两融合、两个种子F0—F3实际模型请求和可见性审计（31真实请求，1截断，30正确试跑）
- [x] 独立确认、首个可确认收益预算及阶段裁决（4新进程、32候选确认；F2/F3无稳定增量）
- [x] 本地证据、实施记录和后续方案同步（local-import-verification.json；最终入口verification.json）

冻结入口：results/engineering/bw1000_workloads/agent_evidence02/protocol.json。F2/F3使用同一raw Profile键和采集账本；F0不读取隐藏时延，统一评价端仅在轨迹结束后从已试正确候选选确认者。候选试跑是本轮新设备工作，不读旧共享表作为试跑。

阶段收束：224候选观测、8064常规检查及逐形状精确舍入见证均通过，262项最终回归通过。矩阵epilogue相对同FP32 GEMM split父路径两次跨形状约1.048—1.053倍；归一化无过线动作，F2/F3所有直接配对均未过两次增量门槛，不晋升。停止该有限族的反馈表示/线程扩搜；下一项另冻显式权重复用/库转换或未见宽度机制，保持开放补丁、真实门控BF16图、P7及L40独立。


## open_patch03：开放源码与显式权重复用

从d261b3d接续，运行bw1000-open-patch03。八卡扫描选PCI 0000:bf:00.0，父实现按上批两次确认几何均值最低冻结late256（近邻差异不作显著性声明），新卡重测。协议results/engineering/bw1000_workloads/open_patch03/protocol.json，源18c0f13；容器挂载与准入接口修正见amendment1/2，原失败保留。dynamic每调用FP16可变B，prepared双方共用显式FP32快照与同GEMM/舍入；准备费用、R=1/2/4/8/16/32、版本失效与旧输出生命周期单列。真实模型每条件最多3请求/2已评估补丁，第三槽仅修复；开放before/after源码补丁经CandidateStore和既有无网络容器执行，禁止主机import。全模型决策后两次同PCI独立确认，不晋升、不push，L40后置。当前基线/Profile采集中。


### open_patch03完成状态

- [x] 公平最强父/八卡选择/协议及两份修订
- [x] 两条件基线与带采集形状、dtype、calls的真实Profile
- [x] 3实际千问请求、真实diff/隔离编译失败/advise原文与成本
- [x] 4新进程同PCI确认、R曲线/回本/驻留/失效/输出检查
- [x] 267项回归与阶段裁决：0正确模型补丁、不晋升
- [x] 本地证据/实施记录/后续计划同步：local-import-verification.json；最终计数verification.json


## matrix_path04

- [x] 现场/六未跟踪文件保护、八卡多次负载、源头命名诊断
- [x] 旧/新builtin与MFMA编译层次、实机输出/ISA哈希闭包、FP16/FP32见证
- [x] 局部TileLang映射和mixed库三随机/正式形状/两次舍入检查
- [x] 冻结源码预算、动态ABI强父、270回归及新父Profile
- [x] 实际千问新补丁、隔离检查和两次确认
- [x] 归档/实施记录/后续计划同步


### matrix_path04收束状态

- [x] 三真实请求与原始diff/超时未知记账；第三源码经准入器修复后保持原样
- [x] 两次同PCI确认及T1/T128发射/epilogue.text核对
- [x] 同库成熟后处理与更快合法FP16输出T1强参照，两次独立完整调用
- [x] 271回归；固定父开发线通过但更快库领先，不晋升；无信息因果声明
- [x] matrix_path04本地归档/实施记录/下一阶段同步（local-import-verification.json；最终计数verification.json）


## precision_dispatch05：T128精度定位与动态权重强父

协议：results/engineering/bw1000_workloads/precision_dispatch05/protocol.json；父6d2fed1。K3584/N18944，T1/128，种子17/29/2026，不改正式参考或0.001/0.002容差。六份未跟踪文件保留。PCI0000:bf:00.0，八卡五次采样；0模型调用。原生MMAC仅暴露FP32产品的同布局诊断，精确dyadic点积作独立见证；splitK2/4和guard64有界检验，不通过则回退。已完成分段诊断、正确性筛选和两次独立确认、本地原始包6812路径核验；不push，L40后置。


### precision_dispatch05收束

precision_dispatch05已完成：T128三种子全尺寸复现P/C舍入边界差异及D/Y放大，原生分段与融合逐位一致；不改参考/容差。splitK2/4拒绝，guard64正确但更慢。动态强父T1合法快库、T128late256；两次新进程同PCI完整确认，T1约135—136µs、T128891—892µs，直接快库无新增收益，非模型贡献。276回归，0模型请求，原Halfnextafter接口失败经e877c82修复保留。六原文件/历史证据保持，不push/L40后置。

- [x] 冻结协议、分段数值见证与首个全尺寸复现
- [x] 纠偏失败/成本与合法强父，2独立进程确认
- [x] 276单测及六原文件/原始证据哈希
- [x] precision_dispatch05本地归档和实施记录同步（local-import-verification.json；最终计数见本地verification.json）


## unseen_dispatch06：P6独立未见投影族

从e09ab6c接续；协议bw1000-unseen-dispatch06-P6，预测先于标签冻结。官方Qwen2.5-0.5B K896/N4864与1.5B K1536/N8960，T1/7/128；配置仅支持尺寸，不冒称真实模型合同。公开19079份JSON未找到目标投影，大HIP轨迹绑定原7B上下文，P7/sealed/holdout不读。只用7B T1/128开发表，三候选、七规则（近邻/加权按全开发正确资格、另列局部近邻风险）。PCI0000:9e:00.0，八卡五次扫描；两次同卡独立确认，0模型请求。运行入口optimization.unseen_dispatch_study；全部转换、分配、分发与末端同步计完整调用。已完成全池检查/计时、单次返看、两次独立确认及本地原始包核验。


### unseen_dispatch06收束

unseen_dispatch06完成：两官方新宽度族×T1/7/128预测先于标签冻结；三候选七规则，同PCI两次独立确认。nearest/weighted预先等价，6/6正确但约慢52%/最差175%；局部nearest_domain6/6正确，oracle等权慢1.7—1.8%、最差7.5—7.9%，两次过10%保持线；fixed_half4/6，真实异常回退0，标签事后救回不算运行。首个性能误选采集4核/8核及分配反例；数值C/D边界返看。282回归，0模型请求，六原文件和6814旧路径保持，不push/晋升/L40。相对original中位数比非直接配对，不作次级收益晋升。

- [x] 官方配置/历史与开发来源、协议/预测先冻结
- [x] 全池完整正确性、真实回退边界、2独立确认
- [x] 单次首个性能误选采集、数值返看、成本与282回归
- [x] unseen_dispatch06本地证据与实施记录同步（local-import-verification.json；最终计数见本地verification.json）


## dispatch_direct07：P6直接部署对照与第三族

从9d8678b接续，冻结nearest_domain/original两臂及原7B开发表。前六点标为已见直接确认，官方Qwen2.5-3B K2048/N11008×T1/7/128作为独立外推，预测先于标签；19164公开JSON无目标投影，P7不读。PCI0000:bf:00.0八卡五次择卡，两个新进程反转形状顺序、每点正反向直接配对。按每族3点独立覆盖/直接增益/最差/池oracle保持裁决，不合并九点掩盖失败。286单测，0模型调用，不默认晋升、不push，L40后置；既有暂存保留，不再尝试删除。


### dispatch_direct07收束

dispatch_direct07完成：六点已见直接确认+3B独立外推；原7B表/nearest_domain/original不改，两个新进程反转形状顺序、每点正反向直接配对。0.5B两次1.14637/1.13911、1.5B1.95970/1.95727、3B2.22268/2.22019，逐族全覆盖/同窗增益/最差/池oracle门槛均过；0.5BT1约7.5%退化保留。仅支持列出签名开发部署，默认未改、不正式晋升；无九点混合结论。286回归，0模型请求，六原文件/7013旧路径保持；暂存保留、不push，P7/L40后置。

- [x] 3B配置/未见性与预测先冻结，六旧点单列
- [x] 两新进程正反直接配对、逐族覆盖与门槛
- [x] 全池失败/成本/286回归/原文件与历史哈希
- [x] dispatch_direct07本地证据与实施记录同步（原始包7184路径核验，最终计数见本地verification.json）

dispatch_direct07封存核验发现后续计划引用归档补全前的preservation-verification哈希；保留原计划/metadata-amendment1，修正归档生成顺序及封存前依赖断言。原协议/预测/实测全不改，无设备或模型重跑。最终封存和计数以本地verification.json为准。


## generation_reliability08：生成体系稳定性开发结果

已完成原P2回执根因审计、正常agent.generation/generation_flow改进和真实BW1000重复验证。最终固定thinking=true、python_module/complete_module_v3、4096思考/16384总输出、900秒；ReduceSum/MatMul各3起点，另六题各2，共18，首发完整通过12/18、三次内15/18，27真实调用。ReduceSum2/3、MatMul2/3、融合矩阵1/2；其余五题各2/2。仍有布局/API、数值和最终通道继续推敲/截断，不能称稳定全过。所有原精度合同/舍入/生命周期/额外811、991及隔离保持，无人工改模型源码或参考库回退成功。

v1/v2/v3失败与早停单列保留；最终回到既有思考开启纯源码，不再叠格式。所有版本61实际请求，tokens已知下界509100，4次用量未知；未发起点零调用。正常generation_check_only=false，实验显式true；project自动确保完整评测再交优化。complete-evaluation无新模型调用且幂等，8形状时延/下游分析/optimization.prepare实测通过。298回归；六原文件和third_party原件、12优化配置保持。

当前报告results/engineering/p2/generation_reliability08/README.md，协议fallback-protocol.json，逐次trial-results/attempt-results、源码实现diff、数值失败、真实发射和总成本在同包；导出manifest与本地verification.json记录闭合/导入核验，旧P2 manifest/source.bundle保持历史身份。开发worker源e4ae9c1，源码仍仅HCU维护；未push，P7/L40后置，既有及本轮暂存全部保留。服务权重字节未独立认证，无旧新因果或跨硬件稳定性结论。

- [x] 原始回执/配置与示例来源审计、通道及编译根因
- [x] 通用完整性/类型化修复/源码余量及真实18独立起点
- [x] 298回归、正常完整评测与优化准备交接、原文件哈希
- 归档及后续依据：同包manifest/verification/next-stage-plan；优先输出遵约与剩余三题，不追加本批模型调用。


## generation_planning09：规划因素配对开发结果

接续7d2492b，冻结源83bc203，三题ReduceSum/MatMul/MatMulBiasSiLU×seed521/547，两臂从零、3AB/3BA。A直接源码+至多2修复，B短计划+源码+至多1修复，每条≤3、总上限36；实发24请求。两臂同thinking=true/4096、16384总输出、temperature0.2、900秒、纯源码与targeted_v1共同API/数值反馈，最多2客户端请求/设备串行，PCI0000:9e:00.0。

A首份源码3/6、累计请求1/2/3通过3/5/5，8调用；B首份源码2/6、累计0/2/4，16调用（含6规划）。A最终5/6、B4/6，不晋升规划、不改日常direct/思考开启/完整评测默认。A已报tokens下界69861且1次用量未知，B162526（规划26420），不能据下界当完整费用。融合521局部B首份源码过而A先截断，但两者请求2均过，不改整体裁决。

通用API小探针验证Buffer与标量dst/33元素布局、sblock_attr/import_source作用域；旧D04/D08失败隔离回放首实际超差点，区分max_abs点，参考P/C/D/Y与位及独立FP64点积保存，候选中间量unknown。实际B融合547的3条数值违规点进入真实修复请求，修复仍截断；特定API分支本批0触发，不声称模型修复增益。所有原8形状/舍入/动态输入输出及额外877/997通过才算成功，无人工改源码/预置或参考回退。

309回归，38旧上下文可恢复，恢复保留绑定文档快照但继续校验任务/参考/ABI/配置；原拒绝与修复测试保留。B正确产物8形状完整时延、下游分析/优化准备和幂等实测通过，0新增模型调用。报告results/engineering/p2/generation_planning09/README.md，协议protocol.json，首配对first-pair.json、实际诊断first-live-numeric-feedback.json、逐试次/成本/decision/manifest均在同包。六现场文件/third_party/12优化配置、08的2173数据文件保持；本地核验见verification.json。源码仅HCU，所有暂存/原始证据保留，不push，P7/L40后置；权重字节未认证，小样本不作全域/跨硬件结论。


## generation_channel10：思考开启的源码正文约束

接续cb55fad，现役qwen3 parser/模板与2个单列模型探针已核：guided regex只约束最终正文import torch换行，思考646tokens保留、严格stop/AST/末端标记有效。13字节为协议强制但模型实际发出，客户端补写0字节。85旧回执结构审计不复述推理正文，成功/失败63回放检查和321回归通过。三题×新seed617/643×A直接/Bguided，12起点、每条≤3/总36，含探针≤38，3AB/3BA；同提示/思考/修复/纯源码/八形状与额外1117/1151，日常默认和旧恢复不变。协议results/engineering/p2/generation_channel10/protocol.json；保留默认门槛先登记，P7/L40后置，不push，原始和暂存全保留。


### generation_channel10收束

已完成三题各2新种子的A直接/B guided-prefix配对：A首完整5/6、首正确3/6、三请求4/6（11调用）；B对应5/6、3/6、5/6（10调用）。主批21/36，机制探针2，总23/38；两臂同thinking=true，主批21回执均有思考字段/正tokens。A两次length、B零次，但B ReduceSum643三次stop缺标记而失败，逐题覆盖与首完整/首正确增量门槛未过，保留日常direct/思考开启/纯源码/完整评测默认。

补充离线审计只读原字节：3次缺标记均过AST、唯一同步build及现有静态源码检查，仅发现交付标记问题；编译/数值/生命周期仍未知，未执行、未计通过，原评分/预算不变。另2个length正文存在原字节语法问题，不能用缺标记推断数值错误。4编译阶段/3数值失败保留，未人工改模型源码。321回归、50旧上下文恢复、两配置各8形状完整时延与下游优化交接/幂等通过，0额外模型调用。六现场/third_party及08的2173、09的1098证据文件哈希不变。

协议、首配对、逐次成本、离线审计、默认裁决与源码闭包见results/engineering/p2/generation_channel10/README.md；冻结源码490efff，归档提交见source-seal.json。每题两种子、服务权重字节未认证，仅作开发结果。源码只HCU维护、原始/暂存全保留，不push，P7/L40后置。


## generation_counterexample11：附录J独立源码交付

从c74a23e接续：新显式正常配置configs/source_generation_contract.json（thinking=true、纯完整源码），首发/修复不读取或发送完整算子示例；旧默认及92旧上下文可按冻结字节恢复。反例和父哈希唯一应用的定点修复进入agent.generation正常引擎；所有候选重建完整源码，原合同/舍入/额外输入/动态输入输出与生命周期、真实设备对象必须通过。独立交付另核对本次真实模型回执/源码谱系，registered/replay只可作诊断或基线，不能计独立生成。正确性交付不要求计时，完整时延可用complete-evaluation随后补给优化消费者。

同PCI0000:9e:00.0八卡五采样。原ReduceSum256/257 one-hot重读/漏读已实机复现；旧3份缺标记原文2份新规则数值/生命周期过、1份编译失败，原评分不改，零新增模型成功计数。先导三难题×4新seed、共用真实首回复，A整模块/B定点后完整重验，逐臂至多3逻辑请求，物理首回复只计1；12首发+48修复≤60物理请求。缺项再用本批新的正常入口、每契约至多3独立起点/每起点3次、交付阶段全局48次，整批上限108；未知/失败计费，预算或明确外部阻塞停止，无预置/手写目标内核、无性能门槛。若修复相当或有效配对不足，保留rewrite。

协议results/engineering/p2/generation_counterexample11/protocol.json，首个实机见证diagnostics/original-reduction/visible/report.json，接口说明docs/generation_contract.md；源码只HCU维护，本地同步证据，保留六现场和全部原始/暂存，不push，P7/L40后置。


### generation_counterexample11收束：附录J正确源码

已交付八契约各一份本批真实千问源码及独立绑定回执，实际GPU对象和原始Python/JIT callable均通过，速度不作门槛。冻结先导三难题各4新seed、共享首回复，A9/12、B11/12；4有效失败配对可见修复A1/B3、修复调用8/6，显式新配置保留localized_v1。41个冻结请求和原评分封存不变。封存前合法近常量D06揭露LayerNorm初稿的矩消去误差，正常recheck撤销交付资格；仅用该试次第二个真实请求的唯一模型补丁改为中心化方差，全部原合同、额外输入、边界及生命周期重验通过，未用第三次额度。最终42/108请求、443992已报tokens、0未知、4length；17独立首发原门槛9正确，边界复核后8正确，不能把八份覆盖说成每次生成稳定。

正常独立入口：python -m agent.generation start --task reduce_sum_v1 --config configs/source_generation_contract.json。新配置思考开启、无完整核示例、正确性先交付；require_delivery核验真实模型谱系、候选/包/PCI及唯一完整(shape,seed)和显式边界集合。registered/replay不计独立生成。普通时延可用complete-evaluation补，原project优化消费者仍须完整评测；旧配置文件、显式历史复现及旧prepared保持。recheck不确定时不自动发模型修复。349回归、旧上下文/原证据与六现场文件保持；源码只HCU维护，所有暂存保留、不push，P7/L40后置。协议、全部失败/成本、当前可编辑源码和后续见results/engineering/p2/generation_counterexample11/README.md及next-stage-plan.json。


公开入口补正：八题新增model的裸start/prepare及项目generate(mode=model)无config时，现路由既有source_generation_contract.json；旧文件不改字节，旧prepared/显式旧config/replay/registered保持。日常有界命令为python -m agent.generation run --task reduce_sum_v1 --budget 3，--budget 1显式单次，未知结果不重发；prepare不请求模型。该调整仅用离线准备/分派、124旧上下文与8已有回执验证，不新增模型/设备试验；当前统计note按source/point_patch实际轨迹记录。


- [x] Appendix K completed. 13 independent pairs, 43 physical requests and 19 verified source trajectories. Keep current default; explicit simple_v1 and EOF repair evidence in results/engineering/p2/generation_firstdraft12/README.md.


## 八项算子优化技能（实施手册附录 L）

- [x] L01 核实八题父版、技能正文及请求身份，冻结可重建起点。
- [x] L02 按文献与本卡证据补技能条件和反证，检查 F0/F3 可见范围与恢复。
- [x] L03 核实 Softmax 原八形状的父版与成熟基线、Profile 和同卡 A/A。
- [x] L04 完成同模型、同预算的 Softmax 技能开关先导，保存两臂直接确认与成本。
- [x] L05 先检验 OP08 强父，再逐题完成 OP02/04/05/01/06/07 的开发对照或登记未决原因。
- [x] L06 在已验证案例上独立检验反馈等级与前置冻结的留出形状。
- [x] L07 完成两融合 FFN 四路径同卡确认及可复查证据归档。

阶段回执 softmax01：L02 的 Softmax 指引及实采 F3 双臂请求已验，另七题的情境补全仍待实施。两次父版自对照合格，开发收益门槛 3%。L04 四条轨迹已封存。11 次模型请求、5 份设备候选，关/开得到独立收益分别为 1/2 与 0/2。种子 29 关闭组取得 22.386× 和 22.535× 的同卡独立确认，开启组保留父版。修订后的 Softmax 指引已有离线验证；下一项先补共同修复反馈，在新种子下验证技能，再转 OP08 强父版。逐轮账本、资格与配对见 results/engineering/operator_skills/softmax01/L04/result.json，技能版本与回放见同目录 skill-revision.json。

2026-12-02 开发验收完成。operators02 冻结八题公开技能、逐题反证和七次真实机制选择，4/7 在适用形状通过。softmax02 新种子共 18 条源码轨迹、54 请求、948499 tokens、2 份新源码通过独立复核。强父版保存指数的补丁在三个已测形状超过原生，弱父版补丁的八个形状均由原生领先。generalization02 留出九个形状并完成 FFN 四路径，双替换完整调用三轮约 1.037×。证据分别见 results/engineering/operator_skills/{operators02/summary.json,softmax02/result.json,generalization02/holdout-summary.json,generalization02/fragment-summary.json}。技能与共同修复反馈保留独立实验开关，两个种子未支持统一默认。357 项工程软件测试通过。

2026-12-02 修复反馈第二版已接入源码 CLI、DAG、MCP。54 份旧请求复现，恢复 9 份归属字段受阻的补丁后，同卡 5 份通过全部 19 项且改变设备码，3 份编译失败、1 份数值失败。新种子单轮正确补丁 v1 0/2、v2 1/2，四次均选择从合格父版重写。详见 results/engineering/operator_skills/repair03/result.json。后续独立验证对失败子版直接编辑的能力及正确候选的配对性能。

2026-12-02 正式根目录 /srv/shaowenjie-storage/hlk。隔离评分器的旧输入地址已修复，11 份清单 192 项文件校验、383 项软件回归和 Softmax 新基线 19/19 完成。repair05 七文件版本已核实。repair06 在 HCU7 实测两组配对种子，最终技能 1/2、旧版 0/2 得到正确并行候选。新候选 D05 相对已有并行约 1.35×，D06 约 0.90×，八形状汇总未过 3%。D05 的 hipprof 已解析。后续复核长行私有累加与共享内存写入代价。见 results/engineering/operator_skills/repair06/result.json 与 performance/shapes.csv。

2026-12-02 Softmax 长行实验完成。D06 下指数和私有累加三轮为直接父版的 1.086–1.088×，D05 未过门。正式技能与模型入口已验证。单次新技能模型补丁 19/19，D06 为 1.079–1.082×，在该组 A/A 门槛内。原始与独立模型计时见 results/engineering/operator_skills/softmax03/result.json。

2026-12-02 已建立 softmax04-confirmed-one-row。工程候选 80489db0 以 wave 归约和私有指数缓存替代串行合并，八形状相对上一轮并行父版 1.433–1.439×；相对原生 0.973–0.987×。小行数的完整调用仍约 12 µs。三次模型请求的来源、正确性、修复及独立计时见 results/engineering/operator_skills/softmax04/result.json。


## K.7 生成模块独立部署验收
- [x] 定位 OP07 非整除宽度编译错误，保存原源码与单因素回放
- [x] 将公开长 K 分组遗漏接入日常首稿及预算内修复的可执行诊断
- [x] 冻结四个新种子，逐项记录首稿和三次预算内交付、额外形状、生命周期与重建
- [x] 核对其余七题既有四种子证据与当前版本受影响检查
- [x] 完成部署摘要、复现入口、源码证据归档与模块验收


## 算子优化模块独立部署验收

- [x] 八题 16 个工程形状的父版、可编辑源码、数值契约与同卡参照逐项绑定
- [x] 补充形状接入现有全契约评测、定向 Profile、源码修改与配对入口
- [x] 真实多轮模型、失败及未知回复的停止、恢复与费用记录
- [x] 同卡独立重放、发布候选选择及已知舍入反例的工程回归
- [x] CLI 部署与逐题验收，证据入口 results/engineering/operator_skills/depth15/result.json
- [ ] P7 正式冻结及封存验收
- [ ] P8 L40、第三方交叉复现与论文交付
- [ ] 指导对话协调两模块正式交接
