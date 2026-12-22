# 第六周 HIP 源码反馈 Agent 工程

本工程从 93/100 冻结版的 G0 生成结果开始。TileLang 生成器、G0 任务契约和冻结验收证据保持只读。研究对象是 G0 编译后得到的 HIP 源码，候选由 `optimization.hip_candidates.HIPCandidateStore` 管理。

## 研究目标

先完成一个可以被复核的反馈闭环，再决定是否开展三轮 Agent 对照。当前阶段不比较多轮、无反馈或固定策略。第一阶段的成功条件是 L04 `4096×512×4096` 在同一张 BW1000/HCU 卡上相对 G0 得到稳定的完整调用收益，并且 L03 和 M04 不超过登记的回退阈值。

## 固定对象

| 项目 | 约束 |
|---|---|
| 冻结来源 | `d484825` 的冻结评测代码与 `2b1d4ef` 的结果分析 |
| 主算子 | `matmul_bias_silu_v1` |
| 主形状 | L04，`M=4096,N=512,K=4096` |
| 控制形状 | L03，`512×4096×4096`，以及 M04，`257×1025×513` |
| 目标设备 | 实际探测到的 AMD/Hygon BW1000/HCU，通常为 `gfx936`，以硬件快照为准 |
| 计时对象 | 完整调用 median 与 p90，同时保存 kernel median |
| 数值契约 | FP32 累加，C/D FP16 舍入边界，Bias→SiLU 顺序，输入只读，输出生命周期不变 |

## 主线流程

```text
冻结 G0 TileLang
  → 编译并截取生成 HIP
  → 建立 HIP 父候选清单
  → 采集同卡 Profile、ISA、launch、资源和设备包哈希
  → Feedback Agent 读取完整 HIP 源码与事实
  → Agent 只提交一个机制族的一份 unified patch
  → 静态补丁/ABI/Wave64/HIP 方言闸门
  → hipcc/DTK 编译
  → 设备包和 ISA 检查
  → 全形状正确性与生命周期检查
  → 同卡 A/A、A/B 完整调用测量
  → 接受、保留为实验、回退或停止
```

## Agent 输入和输出

每次只给 Agent 一个父候选包。输入必须包括完整当前 HIP 源码、源码哈希、G0 TileLang 哈希、任务契约、父版 Profile、硬件快照、ISA/资源事实、已经观测的候选历史、失败证据和本次允许的机制族。Profile 没有提供的 occupancy、DRAM 带宽、MMAC 利用率、bank conflict 和 stall 分类必须写成 `unknown`。

Agent 只能返回 `patch` 或 `stop`。`patch` 需要说明机制族、证据 ID、假设、预期现象、证伪条件、完整 unified patch、受影响形状、保持不变形状、风险形状和回退方案。一个尝试只允许一份 patch，禁止输出评价器、host wrapper、ABI、输入准备和计时器的修改。

三类机制族已经登记，但当前试点不要求按三轮顺序执行。由 Profile 事实选择本次唯一族：

* `algorithm_structure` 只允许改变数据依赖、融合或归约组织。
* `parallel_mapping` 只允许改变线程/波映射、block/grid 工作归属，并须出现设备图变化。
* `memory_pipeline` 只允许改变全局/ LDS 读写、预取、流水和写回组织。

## 硬件事实表

必须记录 PCI、架构、Wavefront 大小、CU 数、grid/block、kernel 数、LDS、VGPR、SGPR、spill、静态 MMAC 指令、kernel median、完整调用 median/p90、ISA 摘要和 device package 哈希。静态属性和动态计数分栏保存。不能把 CUDA 的 SM、warp32、Tensor Core、Nsight 字段直接代入 HCU 结论。

## 正确性闸门

计时前必须通过全部注册形状，包括 M04 尾部。测试覆盖零、正、负输入和舍入见证，检查输出数值、输入未被修改、第一次和第二次调用、分配释放和生命周期。任何编译、ABI、方言、数值、尾部或生命周期失败都不进入性能统计。

## 首个收益闸门

* 同一 PCI 保存两次 A/A 和三次 A/B。
* A/B 相对 IQR 不超过 10%。
* 有效收益为 `max(3%, 3×A/A 漂移)`。
* L03 与 M04 的已登记控制形状退化不超过 3%。
* 设备图必须在声明的机制族发生变化，只有源码文字变化不算结构性收益。
* 失败候选不能成为下一次的父版。达到闸门的候选才可作为后续研究父版。

## 预算与停止

L04 试点最多生成一个新候选和一个修复候选，Profile 最多额外采集两次。任意编译或正确性失败消耗一次候选预算。没有新硬件证据时停止，不把没有测量的推测写成收益。首个候选通过后，再扩展 L03/M04 和后续对照。

## 分阶段工程任务

| 阶段 | 输入 | 工程动作 | 输出与停止条件 |
|---|---|---|---|
| S0 绑定 | 冻结 commit、G0 TileLang、任务契约 | 编译 G0 并保存 HIP 源码与哈希，登记 PCI、编译器和 DTK 版本 | `hip_source_candidates/<id>/manifest.json`。哈希或任务契约不一致则停止 |
| S1 事实 | S0 父候选、硬件快照、父版运行记录 | 采集 launch、kernel 数、LDS/VGPR/SGPR、spill、ISA 和完整调用时延 | 归一化 Profile。动态字段缺失保持 `unknown` |
| S2 反馈 | S0/S1 全部事实、历史失败记录 | 选择一个机制族，构造反馈上下文，接收一份 patch | 只接受 `kernel.hip` 的统一补丁，ABI 或锁定区变化立即回退 |
| S3 编译 | S2 候选 | 使用 DTK `hipcc --genco --offload-arch=<actual>`，检查设备包和 ISA | 编译失败、CUDA/CDNA 方言或设备图未变化均停止 |
| S4 正确性 | S3 设备包 | L04、L03、M04 全形状，尾部、零/正/负、舍入见证、输入保护、二次调用 | 任何数值或生命周期失败都不计时 |
| S5 计时 | S4 通过的父/候选 | 同一 PCI 做两次 A/A 和三次 A/B，保存 median、p90、IQR 和漂移 | 通过收益闸门才允许作为后续父版，否则保留为失败实验 |
| S6 归档 | S0–S5 原始证据 | 关联候选、Profile、设备包、正确性和计时哈希 | 形成可复核 run。未通过的结果不得写成正式收益 |

过程记录建议使用以下结构，不复制一份学习算子源码

```text
学习/第六周任务/temp/2026-12-22-three_round_hardware_agent_setup/<run-id>/
  plan.json
  context.json
  response.json
  preflight.json
  compile.json
  profile-parent.json
  profile-candidate.json
  correctness.json
  timing-aa.json
  timing-ab.json
  decision.json
```

候选长期存储在 `results/hip_source_candidates/<candidate-id>/`。`manifest.json` 绑定 G0 TileLang 哈希、HIP 源哈希、任务契约、父候选、机制族、编译器/架构/PCI 和设备包哈希。候选源和补丁只允许文本文件，禁止通过 patch 修改 host wrapper、评价器或输入准备。

## 工程入口

上卡实验的逐阶段矩阵、命令边界和停止条件见同目录的 `experiment_plan.json`。该计划先做设备准入和 G0 重新绑定，再允许反馈 Agent 生成候选。

离线检查配置和模块

```powershell
python 学习/第六周任务/hip_agent/controller.py validate
```

在 BW1000 采集 G0、硬件快照和父版 Profile 后，生成绑定计划

```powershell
python 学习/第六周任务/hip_agent/controller.py prepare `
  --hardware <hardware.json> --out 学习/第六周任务/temp/2026-12-22-three_round_hardware_agent_setup/hip_plan.json
```

将 G0 HIP 和任务契约导入候选仓库

```powershell
python 学习/第六周任务/hip_agent/controller.py register-g0 `
  --task-hash <task-contract-sha256> --tilelang-source-hash <g0-tilelang-sha256> `
  --hip-source <generated.hip> --provenance <provenance.json>
```

Agent 返回的 JSON 先经过 `FeedbackCampaign` 和 HIP 补丁闸门，再交给现有 hipcc、正确性入口和同卡计时入口。候选清单、Profile、设备包、正确性报告和计时报告使用同一个 run ID，统一放入既有 `学习/第六周任务/temp/2026-12-22-three_round_hardware_agent_setup/` 过程目录，正式证据仍归档到工程既有证据目录。

## 阶段边界

当前交付的是可运行的单 Agent 工程骨架和离线验证。没有 BW1000 的实际 HIP 源码、Profile 和同卡测量之前，不宣称收益，也不把旧 TileLang 三轮入口当作本阶段主入口。

## 2026-12-22 卡上测试进度

已在 `dcu-hlk` 的独立过程目录完成父版准入、G0 重绑定、正确性和 L04 父版 Profile。运行绑定为 PCI `0000:9e:00.0`、HIP 索引 7、CPU 16，部署树没有被修改。

| 检查 | 结果 |
|---|---|
| 八卡准入 | 8 个 PCI 映射完整，选中 HCU7，GPU busy 0%，空闲显存超过 8 GiB |
| G0 正确性 | L04/L03/M04 各覆盖 uniform、zeros、positive、negative，首次和二次调用均通过，输入保持不变 |
| L04 父版 Profile | grid `(256,32,1)`，block `128`，VGPR 31，SGPR 24，LDS 0，无 spill，静态 MMAC/MFMA 为 0 |
| 父版 A/A | 两个独立进程的 L04 median 为 `3954.93` 和 `3950.25` µs，漂移约 `0.12%` |

原始证据保留在服务器 `/srv/shaowenjie-storage/hlk/temp/hip-feedback-card-pilot/`，本地绑定上下文和导入的父版证据在 `学习/第六周任务/temp/2026-12-22-three_round_hardware_agent_setup/`。动态 occupancy、DRAM 流量、MMAC 利用率和 stall 原因没有工具实测，继续保持未知。

## 首次模型修改 HIP 实测

已实际调用一次 `Qwen3.8-Flash-Next`，并使用一次编译失败修复预算。首稿提出了 L04 的访存路径修改，但原始 unified diff 的 hunk 行数不一致，无法直接应用。归一化后首稿在 `hipcc` 编译阶段因 `uint1` 没有 `y` 成员失败。修复请求基于 G0 重新生成了只改一处 A 读取的补丁，成功编译，L04 的四类输入正确性和二次调用均通过。

修复候选的 device package SHA-256 与 G0 完全相同，静态 ISA 也保持相同。L04 三次配对的父版 median 为 `3955.61 µs`，候选为 `3956.65 µs`，变化为 `-0.026%`，未达到 `3%` 门槛，因此保留 G0。一次把 L04 HIP 直接发到 M04 的回放触发了 VM fault，随后已停止进程并确认卡可用。这个故障确认了 G0 HIP 是按形状特化的源码，控制形状必须继续使用各自的冻结 G0 HIP，不能把 L04 源码跨形状复用。

本轮结论是模型已经具备提交 HIP 修改和根据编译错误修复的能力，但首个修复没有形成设备级变化，也没有带来收益。下一步先完成“候选形状 + 控制形状 G0 回退”的组合契约，再开展下一次模型请求。

## 2026-12-22 形状组合契约与补丁传输加固

在再次请求模型前，已完成两项本地工程加固。

1. `optimization/hip_candidates.py` 为新注册候选支持 `provenance.shape_scope`，其中记录 `shape_id`、形状值、候选或回退角色以及源码是否按形状特化。历史 v1 G0 不被改写。它们只能在 portfolio 中作为显式 `legacy_frozen` 回退使用。反馈候选若指定 L04，不能被绑定到 L03 或 M04。
2. `optimization/hip_portfolio.py` 提供可持久化的 `hip-shape-portfolio-v1` 路由清单。清单逐形状绑定 candidate ID、源码哈希、角色、launch 事实和设备包哈希。加载或路由时会重新核对任务哈希、形状绑定和源码哈希，并拒绝一个候选服务多个形状。
3. `optimization/hip_patch_normalizer.py` 只修复模型传输层损坏，包括转义换行、Markdown fence 和错误的 unified-diff hunk 计数。原始补丁哈希、规范化补丁哈希和原因写入 provenance。它不改变补丁语义，规范化后仍须经过作用域、ABI、HIP 方言和机制闸门。

控制器新增 `portfolio` 命令，`register-g0` 可显式登记 `--shape` 和 `--shape-values`，`apply-response` 按 `--shape` 写入候选绑定。下一次上卡前的组合应为：L04 反馈候选或 L04 G0 + L03 自己的冻结 G0 + M04 自己的冻结 G0。不能把 L04 HIP 设备包直接发射到其他形状。

本次验证结果为定向组合测试 8/8 通过，HIP 相关测试 28/28 通过。这里只验证了候选契约、补丁规范化和历史回退规则，没有再次调用模型，也没有产生新的编译、正确性或性能证据。G0 仍是唯一有效父版，下一步是先生成并审计真实三形状 portfolio，再允许下一次单 Agent 请求。

## 2026-12-22 三形状 G0 portfolio 预审

已从服务器既有过程目录只读导入 L03 和 M04 G0 HIP，并与本地 L04 源码按 SHA-256 核对。源码哈希为 L04 `03e16f…a0b58d5`、L03 `6be7d7…7d26413e`、M04 `32c8ab…c066bcc0`。三份源码分别登记为独立 shape-scoped G0 candidate，并复用既有 G0 捕获的设备包哈希。预审清单 `shape-g0-portfolio-preflight.json` 的 portfolio ID 为 `1486814cd24438d45d9d8474d5670c4b241e9a834a32ad1659c2f2fd7cdee8d5`。

该清单证明源码、既有设备包和路由契约可以绑定，但没有触发 L03/M04 新编译、全形状重新正确性检查或性能配对，`formal_performance_eligible` 仍为 false。下一次模型请求必须以 L04 shape-scoped G0 为父版，并把 L03/M04 作为各自 G0 fallback 送入组合评测。

## 2026-12-23 多形状单 Agent 控制基础

已开始搭建多形状优化的单 Agent 控制层，暂不进行消融或真实模型请求。

新增模块如下。

- `optimization/hip_shape_regimes.py` 生成 `ShapeDescriptor`，按 M/N/K、对齐、尾部比例、归约长度和几何比例划分 regime。
- `optimization/hip_metric_router.py` 把 Profile 压缩为每轮最多四个关键指标，并根据形状和实测指标选择一个 skill。ReduceSum 的对齐长归约可以路由到向量化，少行长归约可以路由到 split-reduction，尾部形状进入安全尾部路径。动态字段为 `unknown` 时只返回预测或 `measurement_required`，不把未知字段当成事实。
- `optimization/hip_skill_cards.py` 保存按需加载的短 skill card。单轮只加载一张卡，不把算法、并行和访存知识全部放进模型上下文。
- `agent/hip_single_agent.py` 定义同一模型的 `diagnosis`、`plan`、`code`、`repair` 和 `decision` 模式。每轮携带目标 shape、shape board、一个 skill card、压缩 Profile 和简短历史摘要。
- `schemas/hip_single_agent_diagnosis_v1.json` 与 `schemas/hip_single_agent_strategy_v1.json` 固定诊断和方案输出格式。

当前本地定向测试为 17/17 通过。该阶段只验证形状路由、指标压缩、上下文隔离和输出合同，没有产生新的 HIP 候选，也没有新的编译、正确性或性能证据。下一步是把 shape-aware context 接入现有模型请求和候选闸门，再在一个 ReduceSum 形状上做单次联调。


## 2026-12-24 形状路由接入候选闸门

已把形状路由接入现有 HIP 反馈候选控制器，仍未进行消融或新的卡上模型请求。

- 新增 `agent/hip_shape_feedback.py`。它为一个目标 shape 绑定父候选、Profile、BW1000 硬件事实、任务合同和 shape board，生成 `diagnosis/plan/code/repair/decision` 的单模型上下文。
- 上下文始终携带当前完整 HIP 源码、一个 skill card、最多四个关键指标和显式 unknown 字段。请求同时写入 `candidate_gate`，锁定 shape-specific、允许的机制族和父版源码哈希。
- 诊断必须与路由器给出的 shape、regime、skill、axis 和证据一致。策略只能声明一个目标 shape 和 `shape_specific` 候选范围。
- 代码或修复响应会经过补丁规范化、机制族检查、`FeedbackCampaign` 的 ABI/作用域闸门，并将路由证据、上下文哈希和 shape scope 写入候选 provenance。`ShapeAwareFeedbackController.invoke_model` 复用现有模型 transport，模型响应仍必须先经过上述验证。
- `学习/第六周任务/hip_agent/controller.py` 新增 `shape-context` 与 `shape-apply-response` 命令。旧的 `context`、`apply-response` 和冻结 G0 流程保持不变。

本地定向测试为 23/23 通过，包含父版 shape mismatch、诊断偏移、全局候选范围、补丁规范化和 shape-scoped candidate 检查。该结果只证明控制层和候选闸门已经接通，尚未产生新的编译、正确性或性能证据。

## 2026-12-24 提示词卡与执行管线

在已有 shape-aware 控制器上补齐了工程化提示词和门禁执行接口。

- `agent/hip_prompt_cards.py` 将 EGG 的上下文隔离、CudaForge 的少量关键指标、旧方案的阶段卡片和 BW1000 机制规则压缩成 `diagnosis/plan/code/repair/decision` 五类短提示词。提示词只引用文献与本地方案的来源 ID，不把论文正文和历史轨迹塞进上下文。
- 提示词按 shape regime 给出有限提示。小矩阵优先检查启动开销，长矩阵先检查 MMAC/LDS/VGPR/spill，ReduceSum 按向量化、split-reduction 和尾部安全分别要求不同证据。
- `agent/hip_single_agent.py` 新增 decision 响应校验。`agent/hip_shape_feedback.py` 可生成默认系统提示词，并对五种模式统一做响应校验。
- `agent/hip_shape_orchestrator.py` 记录每个模式的短回执和上下文哈希，禁止用错误模式处理响应。
- `agent/hip_shape_pipeline.py` 固定 `compile → correctness → same-card timing` 顺序。编译或正确性失败时不会进入计时，收益不足时保留 G0。
- 新增 `schemas/hip_single_agent_decision_v1.json` 和 `schemas/hip_feedback_response_v1.json`，用于结构化输出和后续模型 transport 接入。

这一段仍是工程和离线测试，不包含新的模型调用、上卡编译、正确性或性能证据。
