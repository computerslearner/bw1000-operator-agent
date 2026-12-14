# BW1000 硬件感知多轮 Agent 优化 v2 实施方案

## 目标

本方案保留现有的多轮 Agent、候选源码、Profile、修复反馈、正确性门禁和独立确认流程。升级重点是把形状族、BW1000 资源模型和按形状分派纳入每一轮决策，使模型根据当前物理卡和实际形状选择 wave、block、tile、LDS、寄存器工作量与回退路径。

v1 任务、历史报告和盲评形状继续作为冻结历史。v2 使用独立的 `thesis-dev-v2-shapes` 形状集，任何 v1 与 v2 结果都不能混合统计。

## 形状规格

每个核心算子使用 10 个性能形状，固定为 2 个小形状、4 个中形状和 4 个大形状。每个形状登记以下信息。

- 形状来源和模型阶段
- dtype、布局和轴序
- 小、中、大分类依据
- 方形、宽型、高瘦型或尾部类型
- 预计 wave、block、tile 和资源预算
- 正确性、完整调用 wall 和独立确认状态

MatMul v2 首批形状覆盖小方阵、中等宽矩阵、中等高瘦矩阵、中等尾部矩阵、大方阵、大宽矩阵和大高瘦矩阵。归约、Softmax、RMSNorm、LayerNorm 和 Residual+RMSNorm 使用二维行数与行宽族。逐元素算子使用小、中、大长度和非向量整除尾部。

形状入口为 `configs/thesis_dev_v2_shapes.json`，结构约束为 `schemas/thesis_dev_v2_shapes.schema.json`，校验模块为 `optimization/shape_registry.py`。该入口目前已经包含 10 个任务，每个任务均通过 2/4/4 数量校验。

## 多轮优化状态机

现有 `source_campaign` 继续负责预算、父版、候选、证据归属、修复和晋升。每轮内部采用以下阶段卡片。

| 阶段 | 主要问题 | 可修改轴 | 必须锁定 |
|---|---|---|---|
| `algorithm_structure` | 选择融合、重算、分段归约或矩阵计算组织 | 算法族、融合、归约结构 | dtype、布局、精度、生命周期 |
| `parallel_mapping` | 决定行、列、batch 和 lane 的归属 | wave 数、线程数、lane 映射、行分组 | 算法族、数值契约 |
| `tiling_resource` | 决定 tile 和每线程工作量 | BM、BN、BK、LDS 布局、行分组 | 算法族、lane 映射、精度 |
| `memory_pipeline` | 决定向量化、预取和流水 | 向量宽度、预取、流水深度、LDS 布局 | 算法族、tile、精度 |
| `dispatch_validation` | 验证形状分派和安全回退 | 分派谓词、形状变体、回退 | 数值契约、计时边界、父版变体 |

阶段卡片由 `optimization/stage_protocol.py` 生成。每轮输出必须包含 `stage`、`role`、`hypothesis`、`affected_shapes`、`unchanged_shapes`、`risk_shapes`、`candidate_scope` 和 `stop_if`。`candidate_scope` 取 `general`、`shape_family` 或 `diagnostic_only`。

模型角色采用 EGG 的逻辑分工，但仍由一个 campaign 控制器统一计费和调度。

1. Profile 角色整理当前硬件和编译证据，提出一个瓶颈。
2. Plan 角色选择一个机制和一个参数轴。
3. Code 角色提交最小源码修改和形状分派。
4. Debug 角色只处理编译、数值或生命周期失败。

角色之间只传递已接受源码、数值契约、锁定决策、资源摘要、风险和证据 ID。失败尝试继续归档，避免污染下一阶段上下文。

## BW1000 硬件上下文

硬件事实只能来自当前物理卡快照、设备包、反汇编、hipprof 或经过校准的 PMC。gfx936、wavefront、CU、LDS 和寄存器上限属于静态约束。occupancy、DRAM bytes、动态 MMAC 和活跃寄存器缺失时保持 `unknown`。

`optimization/resource_model.py` 负责生成资源预测，输出 wave 数、grid blocks、tile、LDS、尾部和驻留块代理。预测字段统一标记为 `source=prediction`。`optimization/profile_ingest.py` 只读取已有证据，不把静态 MMAC opcode 转换成动态利用率。

每轮模型上下文固定包含以下五部分。

1. 全局数值、布局、生命周期和输入输出契约
2. 当前算子契约和 10 个形状矩阵
3. 当前物理卡硬件快照和资源上限
4. 当前阶段卡片和允许修改轴
5. 结构化 JSON 输出格式与真实失败示例

硬件绑定入口继续使用 `runner.device_pool`。基线、候选和独立进程必须绑定同一物理 PCI。手工设置 `HIP_VISIBLE_DEVICES` 不能替代运行级 PCI 校验。

## 算子优化路线

### MatMul

- 小形状优先减少启动和分配开销，避免为了使用 MMAC 引入过大的 tile。
- 中形状比较 64 和 128 级 tile、MMAC、LDS 复用和 wave 数。
- 大形状比较更大的 tile、LDS 双缓冲、MMAC 主循环和流水深度。
- M、N、K 非整除时使用专门尾部路径。
- 每个候选检查设备代码、MMAC 静态证据、LDS、寄存器和完整调用 wall。

### MatMul+Bias+SiLU

分别诊断主 GEMM 和 epilogue。融合收益必须通过完整调用确认，不能把后处理减少的时间直接归因于 MMAC。

### ReduceSum

根据行数和行宽选择单 wave、多个 wave、行分组和两级归约。大行宽比较向量化加载、LDS 归约和部分和合并成本。

### Softmax

比较稳定 max/sum 归约、指数复用、重算和中间缓存。任何缓存方案都必须同时检查寄存器、LDS 和同步代价。

### RMSNorm、LayerNorm 和 Residual+RMSNorm

根据行宽和行数选择行分组与 wave 数。重点检查输入重读、统计归约、私有中间量生命周期、中心化方差和残差融合的舍入语义。

### Add+ReLU 和其他逐元素融合

重点选择向量宽度、线程数和启动配置。尾部使用安全标量路径，融合收益按完整调用 wall 确认。

## 其余算子的形状化完善方案

MatMul 的单轴搜索暴露出统一线程和统一 tile 会把一个形状的收益传播成其它形状的退化。因此其余算子沿用多轮 Agent，但每一轮先选择形状族，再选择一个机制和一个参数轴。

| 算子 | 主要形状族 | 首选硬件机制 | 重点参数轴 | 必须保留的回退 |
|---|---|---|---|---|
| ReduceSum | small decode、wide row、tall batch、irregular tail | wave 内归约、向量加载、LDS 部分和 | rows_per_block、threads、vector_width | 单 wave 标量尾部 |
| Softmax | small row、宽行、窄高批、尾列 | max/sum 稳定归约、指数复用、LDS 或寄存器预算 | threads、rows_per_block、缓存策略 | 原稳定两遍归约 |
| RMSNorm | decode 小行、宽 hidden、窄高批、尾宽 | 平方和归约、输入复用、FP32 累加 | threads、rows_per_block、vector_width | 单行安全归约 |
| LayerNorm | 宽行、窄高批、尾列 | 均值/方差合并、Welford 或两遍归约 | lane_mapping、rows_per_block、LDS_layout | 原中心化方差路径 |
| Residual+RMSNorm | 小行、宽 hidden、尾宽 | 残差求和与 RMS 统计融合 | fusion、threads、生命周期 | 保守中间结果 U 路径 |
| Add+ReLU、SiLU | 小长度、中长度、大长度、非整除尾部 | 向量化访存、融合、启动开销 | vector_width、threads、tail predicate | 标量尾部 |

行归约和归一化统一使用 `row_shape_family` 与 `row_dispatch_plan`。计划会根据 M/N 几何区分 `small_decode`、`wide_rows`、`tall_batch`、`balanced_rows` 和 `irregular_tail`，并计算向量宽度、行分组和尾部填充浪费。所有值标记为 prediction，模型必须引用同卡设备包、A/A 和完整调用 wall 才能接受。

硬件路由还会向模型冻结算子专属约束。ReduceSum 锁定累加类型和输出生命周期，Softmax 锁定稳定 max/sum 顺序，RMSNorm 锁定 FP32 平方和与 epsilon，LayerNorm 锁定中心化方差语义，Residual+RMSNorm 锁定残差舍入边界和中间结果 U 生命周期，逐元素算子锁定尾部掩码与输入生命周期。模型只能在约束允许的轴上提出一个改动，并必须覆盖相应失败检查。

### 多轮 Agent 的具体执行顺序

1. **Profile 阶段**读取当前物理卡、父版设备包、grid/block、核数量和可用动态计数，分别指出每个形状族的瓶颈。
2. **Plan 阶段**只选择一个形状族、一个机制和一个参数轴。例如只改 `rows_per_block`，同时冻结数值精度、布局和计时边界。
3. **Code 阶段**生成分派表，明确主路径、尾部路径和父版回退。不得把宽行的线程配置套到小 decode 行。
4. **Debug 阶段**只处理编译、数值、生命周期和分派覆盖问题，并引用失败形状的真实反馈。
5. **Validation 阶段**先检查完整形状正确性，再做同卡 A/A、配对 wall、独立进程复测。任一风险形状退化时，候选降级为分形状诊断。

### 各算子的首轮研究任务

- ReduceSum 先做 `M04=[257,1003]` 尾部路径和 `L03=[4096,1024]` 窄高批路径，验证行分组是否真正改变 grid/block。
- Softmax 先比较宽行的寄存器复用与 LDS 缓存，重点观察寄存器压力和完整调用边界。
- RMSNorm 先比较 `N=256` 窄 hidden 的多行分组和 `N=4096/8192` 宽 hidden 的单行多 wave 路径。
- LayerNorm 先验证尾列、抵消输入和 Welford/两遍归约的数值一致性，再比较资源配置。
- Residual+RMSNorm 先拆解残差读写、中间结果 U 生命周期和统计归约，避免只修改线程数。
- Add+ReLU、SiLU 先测小形状启动开销，再测大形状向量宽度和尾部安全路径，不能用大形状收益覆盖小形状退化。

每个算子完成首轮后再进入下一算子。每一轮保存候选源码、形状分派、失败记录、设备包摘要、输入哈希和同卡计时，最终按逐形状结果判断是否保留父版。

## 候选晋升与评测

每个候选依次通过以下门禁。

1. 源码接口、编译和设备包检查
2. 全部 10 个形状正确性和边界检查
3. 输入保护、旧输出保持和生命周期检查
4. 同卡 A/A 波动校准
5. 同卡完整调用 wall 配对
6. 独立进程确认和必要 Profile
7. 形状分派表与 holdout 形状验证

1.5 倍目标按逐形状完整调用 wall 计算。

```text
candidate_complete_call_wall <= parent_complete_call_wall / 1.5
```

几何均值不能掩盖退化。未达到目标的形状登记为 `infeasible`，保存退化原因和父版回退。相对 PyTorch 或成熟库的结果单独报告。

## 工程实施阶段

### P0 版本和输入冻结

- 保留 v1 任务与历史证据
- 冻结 v2 形状注册表和摘要
- 为任务契约增加 `shape_set_version` 和 `shape_set_sha256`
- 确认每个形状的来源、dtype、布局和阶段

### P1 硬件画像和父版基线

- 通过 `runner.device_pool` 选择空闲卡
- 保存 PCI、环境哈希和硬件快照
- 对 10 个形状记录 grid、block、wave、LDS、寄存器和完整调用 wall
- 识别动态 Profile 字段是否可用

### P2 多轮阶段协议

- 在 campaign 中绑定当前阶段和阶段卡片
- 引入 Profile、Plan、Code、Debug 角色字段
- 固定单机制、单参数轴和反证条件
- 修正硬件计划 JSON Schema，避免模型输出紧凑旧格式导致预算浪费

### P3 形状分派实现

- 候选源码保存 shape-to-variant 分派表
- 小、中、大形状允许不同 wave、block、tile 和流水配置
- 所有形状保留可执行父版回退
- 编译和评测覆盖每个分派分支

### P4 MatMul 和 MatMul+Bias+SiLU

- 先完成 MMAC、LDS、tile 和尾部路径闭环
- 对照无阶段约束的同预算 campaign
- 记录每轮模型调用、编译、Profile、正确性和完整调用成本

### P5 其余算子

按 Softmax、RMSNorm、LayerNorm、Residual+RMSNorm、ReduceSum、逐元素算子的顺序扩展。每个算子先完成一条形状族策略，再扩大到全部 10 个形状。

### P6 正式证据和消融

- 同卡、同环境、同父版重新运行全部 10 形状
- 报告逐形状加速、最差形状、稳定性和失败类型
- 比较固定流程、硬件感知流程和阶段化多轮流程
- 统计模型调用、token、Profile、编译和设备运行成本

## 当前已创建和待完成内容

已创建以下工程组件。

- `configs/thesis_dev_v2_shapes.json`
- `optimization/shape_registry.py`
- `optimization/resource_model.py`
- `optimization/dispatch_policy.py`
- `optimization/profile_ingest.py`
- `optimization/stage_protocol.py`
- `optimization/v2_contract.py`
- `agent/role_prompts.py`
- 对应的 v2 单元测试
- `source_campaign` 的可选 shape spec 绑定、阶段卡片和严格嵌套 `hardware_plan` Schema

当前 v2 形状注册表已经完成离线结构校验，评测链路已经支持通过 `--shape-spec configs/thesis_dev_v2_shapes.json` 读取 10 个性能形状、特殊用例和生命周期用例。v1 默认路径仍读取原始 `cases.json`。服务器隔离 overlay 已完成 MatMul v2 父版全形状验证，覆盖 10 个性能形状、22 个正确性案例和 shape-set 摘要绑定。

最近一次硬件感知 MatMul campaign 已成功生成包含 BN、LDS 预算、回退和逐形状目标的候选。早期候选曾在控制流中被后续条件覆盖，实际设备图没有发生预期变化，完整调用收益为 0 个形状达标。这条失败样例已经明确了后续必须加入的源码生效检查，包括最终 launch 参数、设备包差异和反汇编路径。服务器的隔离评测还遇到缺失 Docker 镜像，后续通过项目认可的非容器开发入口继续，不能把该次结果当作正式性能证据。

2026-12-13 已通过隔离 overlay 的直接 runner 完成第五轮 MatMul 候选复测。候选修复了宽矩阵 BN 分派被后续线程条件覆盖的问题，在同一张 `0000:86:00.0` 上通过编译、22 个正确性案例和 10 个性能形状，并完成独立进程复测。相对 v2 父版的完整调用 wall 比例为 S01 1.030×、S02 1.026×、M01 3.186×、M02 3.179×、M03 1.674×、M04 2.370×、L01 1.649×、L02 9.147×、L03 43.816×、L04 17.423×，共 8/10 形状达到 1.5×。S01 和 S02 仍未达标。另一个仅针对 S01 的 16×16 tile 诊断候选通过正确性但退化到相对 reference 1.453×，已保留为失败证据。该批结果仍为 development-only，动态 MMAC 利用率、occupancy、DRAM bytes 和活跃寄存器计数未知，不能晋升正式成绩。

随后针对 L01 做了两类单轴诊断。早期 `BN=128` 测试仍存在控制流覆盖风险，得到的 1.445×和 1.448×仅能作为历史诊断。最后一次按真实覆盖顺序生成的候选已经修正该问题，22 个正确性案例通过，但 L01 相对 runner reference 的完整调用 wall 为 0.886×，M04 为 1.071×。因此早期 L01 数字已撤回，L01 应继续作为独立形状研究，保留父版回退，避免改动已经通过的宽型和高瘦型分派。

同一张卡上已完成 `MatMul+Bias+SiLU` 的 v2 父版接入。其 10 个形状均完成编译、正确性和完整调用测量，22 个正确性案例通过。L03 和 L04 相对 runner reference 分别只有 0.074×和 0.130×，因此该算子后续应先拆分 GEMM 主体与 SiLU epilogue 的成本，再复用 MatMul 的 MMAC/LDS 研究，不能直接套用 MatMul 的单一分派表。

本轮新增了可执行的 MatMul 形状族分派计划。`resource_model` 根据几何输出 small、square、wide、tall 和 irregular_tail，`dispatch_policy` 为每个登记形状生成 BM、BN、BK、线程、LDS 预测和父版回退。将分类路由直接写入候选源码后进行的 r10 反证显示，统一套用分类路线会导致 L01 为 0.882×、M04 为 0.509×、M02 为 0.799×，即使正确性通过也不能直接晋升。最后一轮真实覆盖顺序复核进一步显示 L01 为 0.886×、M04 为 1.071×。因此后续 Agent 必须把“形状族分类”作为候选空间入口，再由每个具体形状的同卡 wall 配对选择路线，不能把分类结果当成最终 tile 决策，也不能把早期未完全生效的 tile 数字当作有效成绩。

## ReduceSum 首轮实测（2026-12-14）

使用注册父版 `kernels/hcu/reduce_sum_fp16.py`，不计为本轮生成端交付。FP16 输入，FP32 累加与输出，容差仍为 provisional。v2 新增 M04 末列、抵消尾列、L03 逐行标记和 L04 全一探针。父版、两份模型候选和一份手工对照各通过 20 项随机用例、5 项专项和 1 项生命周期检查。v1 数据与旧形状集保持原样。

八卡准入后绑定 `0000:86:00.0`，gfx936、80 CU、wave64。同卡两进程 FP32 FMA 及复制参考分别为 15.108 TFLOP/s、1323.91 GB/s。复制参考仅按逻辑读写字节计算。十形状 A/A 最大偏差 0.934%，最大相对四分位距 4.62%，采用 3% 收益门槛。

| 目标与来源 | 父版 → 候选 grid × 线程 | hipprof 中位数 µs | 相对父版完整调用，初筛与两次确认 | 相对 PyTorch，单次评测 |
|---|---|---|---|---|
| M04 257×1003，模型 | 257×128 → 257×64 | 4.16 → 5.92 | 1.008×，未过初筛 | 1.143× |
| L03 4096×1024，模型 | 4096×128 → 2048×256 | 16.00 → 8.64 | 1.426×、1.425×、1.403× | 1.871× |
| L03 保持父版列布局，手工 | 4096×128 → 2048×256 | 16.00 → 8.64 | 1.440×、1.421×、1.406× | 1.886× |

两次 Qwen3.8-Flash-Next 请求分别使用父版目标 Profile、硬件快照、指定单轴和形状范围，各形成一份待审补丁。L03 首次排队在派发前超时，没有产生请求。模型将两行分组与标量加载、单累加器绑定，TileLang 对间接行索引发出并行写警告。生成 HIP 的写回条件为 `threadIdx.x % 128 == 0`，块内两行分别由线程 0 和 128 写出。保留警告和无该警告的手工对照。两版均低于父版 1.5× 目标，继续保留父版。M04 的动态共享内存从 512 字节降到零，核时间增加，完整调用持平。

固定 Docker 镜像缺失，两个 campaign 停在待审状态。人工审查后走隔离开发目录的直接 runner，完成 `runner.compare --experiment source-bundle`。另行重编译导出的十个设备图只有目标形状变化。此审计与计时分开，尚未完成容器内多轮自动反馈、邻近留出及正式验收。新评分逻辑让单目标确认单独登记，十形状晋升继续要求全覆盖。后续 Softmax 先检查父版已有指数缓存和宽行私有工作量，分别比较单行多 wave 和缓存方案。

原始结果见[证据索引](../流程/实施证据/README.md)。本批相对 PyTorch 使用 `torch.sum(x, dim=-1, keepdim=True, dtype=torch.float32)` 的独立正常调用测量，确认窗口的对手固定为父版。

## Softmax v2 宽行首轮（2026-12-14）

结论为保留注册父版 `b00acef3e314…`。本轮三种改法均未达到相对父版 1.5×。父版与第一轮候选各有 8/10 个形状相对 PyTorch 达到 1.5×。小形状 S01 和 S02 仍未达到。PyTorch 参考为 `torch.softmax(x.float(), dim=-1).half()`，包含升降精度。表中 PyTorch 比值来自各自独立的正常调用测量，父版比值来自同卡配对的完整调用。仅 L01、L02、L04 的设备图发生变化，其他行的微小差异按噪声处理。

| 形状 | 行数×列数 | 父版相对 PyTorch | 第一轮相对 PyTorch | 第一轮相对父版，初测及两次确认 |
|---|---|---:|---:|---|
| S01 | 1×128 | 1.016× | 1.081× | 原图 |
| S02 | 16×256 | 1.080× | 1.124× | 原图 |
| M01 | 128×1024 | 1.833× | 1.827× | 原图 |
| M02 | 256×2048 | 3.210× | 3.100× | 原图 |
| M03 | 1024×256 | 2.055× | 2.046× | 原图 |
| M04 | 257×1003 | 2.116× | 2.099× | 原图 |
| L01 | 512×4096 | 3.777× | 4.265× | 1.138×、1.135×、1.137× |
| L02 | 2048×4096 | 4.583× | 4.776× | 1.044×、1.044×、1.045× |
| L03 | 4096×1024 | 3.348× | 3.351× | 原图 |
| L04 | 2048×8192 | 4.866× | 5.007× | 1.028×、1.030×、1.029× |

八卡准入后绑定 `0000:86:00.0`，gfx936，80 CU，wave64。父版 A/A 噪声 0.384%，最小收益门槛 3%。第一轮目标形状的三窗相对 IQR 均低于 0.5%，初测十形状最大相对 IQR 为 5.03%，不作全形状稳定性结论。四版各通过 25 个数值用例和 1 个生命周期检查。v2 新增 M04 尾列、三个宽行交替首尾峰值及概率非负、FP32 行和检查，最大行和误差 0.00026512，限值 0.00097656。逐元素容差保持原值。

| 单行线程数 | L01 核中位数 µs | L02 核中位数 µs | L04 核中位数 µs | 4096 / 8192 列 VGPR | 动态共享内存字节 |
|---|---:|---:|---:|---:|---:|
| 128，父版 | 19.36 | 53.76 | 101.52 | 64 / 127 | 512 |
| 256，模型第一轮 | 17.12 | 51.52 | 99.44 | 34 / 60 | 1024 |
| 512，手工对照 | 54.24 | 59.68 | 101.44 | 26 / 39 | 2048 |

两次 Qwen3.8-Flash-Next 调用分别保存在 `softmax-wide` 和 `softmax-cache`。第一轮把三个目标形状改为单行四个 wave。第二轮注入前后两份 L04 Profile 和配对结果，回退到两个 wave，指定只改指数存储。原位复用 FP32 片段后，独立重编译的十个设备图逐字节相同，L04 完整调用 1.00009×，停止确认。手工单行八个 wave 对照按 L01、L02、L04 顺序初测 0.361×、0.773×、1.006×，L02 相对 IQR 达 5.30%，不晋升。十份 Profile 与独立导出图的 grid、block 和动态共享内存相符。静态元数据中 VGPR、SGPR 均无溢出，动态 DRAM 流量与占用率未知。

后续模型会收到包含输出写回的逻辑字节量，以及按每行 lane 数区分的填充列数、单片段与双片段的 FP32 存储预测。实测后新增的预测字段和反例不追溯计入本轮模型输入。优先检查小形状调用开销、宽行向量访存和跨 wave 归约，避免重复等价改写。下一算子为 RMSNorm。

本轮使用注册父版，尚未对接生成端 G0。固定 Docker 镜像缺失，两个 campaign 均停在待审状态。补丁经审查后在独立开发目录直接运行，两个受控请求由人工串联。结果仅供开发诊断。原始报告、编译图、模型记录和实测时的代码差异见[证据索引](../流程/实施证据/README.md)。

## 参考边界

EGG 提供阶段化 Profile、Code、Debug 协作和结构化提示词的参考。TVM Ansor、MetaSchedule 和 Triton autotune 提供分层搜索空间与按形状配置表的参考。它们的 CUDA、SM、warp、NCU 阈值不能直接作为 BW1000 事实。BW1000 的结论必须来自当前卡的快照、编译产物和可复现测量。

## 本轮工程加固

为避免模型候选出现“形状分支先赋值、线程通用分支后覆盖”的隐蔽错误，`optimization.dispatch_policy.audit_matmul_source_dispatch` 已接入 `agent.source_preflight.validate_sources`。候选源码只要包含 `_pick_tile`，预检就会解析线程默认分支和形状分支的顺序。发现形状分支没有位于通用默认值之后时，候选在编译前拒绝，并把审计 JSON 保存在本轮目录。该审计仍属于静态检查，设备包、实际 grid/block、LDS、反汇编和同卡 wall 仍需继续核验。

资源模型还为每个 MatMul tile 计算填充后的 M/N/K、填充 FLOP 与有效 FLOP 的比例以及尾部浪费等级。`irregular_tail` 形状优先按浪费比例排序，并明确要求主 tile 与残余 tile 的分派路线。这个值是预测，用于缩小 Agent 搜索空间，不能替代同卡测量。

在同一物理卡上完成的单轴搜索表明，L01 的 `128×64×32` 路线比 `64×128×16` 稳定，但相对 runner reference 只有 `1.138×`。M04 的专用 `launch_threads=256` 路线达到 `1.527×`，比直接缩小 tile 的方案可靠。当前最佳组合保留父版回退，尚未晋升正式父版，后续必须补独立进程与 `runner.compare --experiment source-bundle` 配对确认。
