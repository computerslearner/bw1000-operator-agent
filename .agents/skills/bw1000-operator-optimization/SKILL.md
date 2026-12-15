---
name: bw1000-operator-optimization
description: 为 BW1000 上已有正确源码选择算子优化方向。覆盖逐元素、归约、归一化、矩阵乘和两类融合的源码假设、适用形状、反证与精度边界。适用于优化 Agent 的提案及审阅。
---

# BW1000 算子优化方向

按任务选取下表的一份指引。先读父源码和当前反馈级别允许看到的证据，核对有效 plan 与实际启动。每轮说明哪个开销可能随形状放大、打算改变哪段源码、什么现象会推翻假设。指引提供公共先验；具体测量需要引用当前候选的证据 ID。沿用当前运行的任务契约、完整调用和配对确认协议。

## 四层硬件诊断顺序（提案前必查）

每次提出候选前，按以下四层依次核对本卡实测硬件快照（80 CU、wave64、64 KiB LDS/块、1024 线程/块）与父版证据，并明确引用对应 `evidence_id`：

| 诊断层级 | 必调工具 / 证据来源 | 核心判断依据 | 越过/停止条件 |
|---|---|---|---|
| 1. 调用开销 | 正常完整调用 wall（含正常输出分配）+ 独立 `hipprof` 核时间 | 若核时间远小于完整调用（如 ReduceSum 核 `4.7–5.7 µs` vs wall `9.2–9.4 µs`），小改动或引入二次发射/临时分配极易被启动与分配底噪抵消 | 若预期核内节省小于新增发射/分配代价，禁止盲目拆分，保留单核路径 |
| 2. 并行度 | 父版 `grid / block` + 设备 `compute_units (80)` / `wavefront_size (64)` | 计算总块数与每 CU 分配块数（如 `R07` 仅 4 块/80 CU 占 5%；`MMAC128 1024³` 仅 64 块填不满 80 CU） | 已填满 CU 时不盲目缩小 tile；总块数严重不足时优先考虑并行映射或形状分派 |
| 3. 访存与同步 | 三联 `hipprof`（`--pmc` + `--pmc-read` + `--pmc-write`，重点看 `l2_read_amplification`、L1 stall、L2 命中、LDS bank conflict）+ 真实 ISA 宽指令比 | 查清是否受长行串行访存、频繁 LDS 读写/块同步、16-bit 窄读窄写或 LDS bank conflict 限制；区分有效带宽与未校准的真实 DRAM 流量 | `measured_dram_bytes` 缺失时标 `unknown`，禁止把有效带宽写成真实显存带宽 |
| 4. 计算与资源 | `hipprof --pmc` / 真实 `gfx936` ISA（VGPR、SGPR、**无独立 AGPR**、LDS、`scratch/spill`、`v_mmac`） | `gfx936` 无独立 AGPR（`v_mmac` 累加占用 VGPR，超 128 VGPR 驻留降至 4w/CU）；检查 `scratch > 0` 或 LDS 翻倍是否挤压驻留块数 | 静态 VGPR 不能直接推导实际占用率；若双缓冲/强锁并发引发溢出或完整调用退化立即回退；若 `gap_to_library >= 1.5×` 且网格欠填充，跳出参数微调转向算法级源码重写（如 Split-K） |

**通用反例与门禁**：
- **单改线程数/列块不构成结构优化**（第四周 ReduceSum `1024 列/1024 线程` 与 `64 线程` 完整调用均持平；Softmax `512` 线程在大形状退化至 `0.255×`）。
- **分块越大不代表越快**（MMAC `1024³` 上 `MMAC64` `44.86 µs` 快于 `MMAC128` `51.16 µs`，到 `2048³` 才反转）。
- **核时间下降不等于完整调用获益**（R08 核时间降 `12.5%` 但完整调用持平），最终取舍一律以同卡 A/A + 三独立进程完整调用配对（含正常输出分配）为准。
- **严禁纸面劝退**：历史负结果只作为“实测监控风险项”；只要有效候选预算尚未用完且尚未晋升，禁止仅凭纸面估算提前放弃，必须切换另一条未实测的结构路线验证后再裁决。
- **TileLang-Hygon 编写与审计红线**：禁写 `from __future__ import annotations`；`T.Parallel` 内所有写入下标必须包含全部并行循环变量；多累加器先在线程内合并成单个 1D 片段再做 **1 次** `T.reduce_sum`（避免多做 `AllReduce`）；每次编译后核对 `compiled_hip_audit`（真实全局向量加载 / `AllReduce` 次数 / `v_mmac` 计数）。

| 任务 | 可供检验的方向 |
|---|---|
| Add+ReLU、逐元素激活 | [融合、向量化与尾块](references/elementwise.md) |
| ReduceSum | [行内归约与跨块拆分](references/reduce-sum.md) |
| Softmax | [并行稳定归约与指数复用](references/softmax.md) |
| RMSNorm | [平方和归约与输入复用](references/rmsnorm.md) |
| LayerNorm | [中心化统计与 Welford 合并](references/layernorm.md) |
| MatMul | [权重复用、分块与库参照](references/matmul.md) |
| Residual+RMSNorm | [中间结果 U 的舍入与生命周期](references/residual-rmsnorm.md) |
| MatMul+Bias+SiLU | [主乘法与后处理的分离诊断](references/matmul-bias-silu.md) |

HCU 的多轮源码优化入口 `python -m agent.source_campaign start` 用 `--operator-skill` 开启按题选择。项目 DAG 的 `campaign` 阶段接受布尔字段 `operator_skill`。启动时将选定指引的正文及 SHA-256 记入任务，恢复时沿用原文。无技能对照省略开关。做 F0–F3 对照时各臂使用相同的技能设置、初始源码和预算。

另可用 CLI 的 `--repair-feedback` 或 DAG 的 `repair_feedback: true` 开启修复反馈。编译失败时引用候选源码位置，数值失败时按公开开发形状提供错误类别；再次提案时核对父版证据与对照证据的归属。每次比较固定其余开关并保存失败成本。

修复反馈第二版可用 `--repair-feedback-v2` 开启，DAG 与 MCP 传 `repair_feedback: "v2"`。提交补丁时在 `evidence_ids` 一次列全引用，至少引用一项所选父版证据。以归属账本核对跨版本比较。编辑失败时根据匹配次数和行号缩小或补足上下文；编译失败时结合候选源码行检查网格绑定、局部变量作用域或片段布局。

针对单一登记形状可以给 campaign start 传 --target-shape D05，项目流程和 MCP 的参数名为 target_shape。控制器从已绑定的任务契约取得维度顺序和值。所有登记形状仍做正确性检查。若相对初始基线的设备图变化集合恰好是目标几何，则在该形状上执行自动自对照、筛选和确认。目标未命中或其他登记形状也变化时，查看 target_scope_mismatch 回执。扩展工作负载另行编译并验证分派。

在 OP07 旧标量父版的 D05 配对中，可传 `--history-record op07-d05-scalar`。控制器冻结已核验的退化回执，当前完整正确性、作用范围与同卡自对照通过后，比较设备二进制、发射与工作区、计时器、环境和门槛。若复用筛选，`historical_regression` 记录原回执及节省的一次配对。新源码与本轮实际用量沿用当前试次归属。另加 `--history-feedback` 可在模型请求内看到这条退化观测；DAG 与 MCP 对应 `history_record`、`history_feedback`。做前瞻对照时两臂共用同一历史判定，实验臂开启可见性，并逐项核对首稿真实请求和引用归属。

OP05 的 D07 可用 `--history-record op05-d07-original` 绑定 7×1003 的慢路径。用 `python -m optimization.operator_release show` 查看各题的数值版和回放形状；`verify` 核对冻结源码与证据哈希。


有目标形状的 F1–F3 任务可在 campaign start 同时使用 --target-shape D07 --history-record auto --history-feedback。auto 按当前父版、任务、数值契约、形状与物理 PCI 检索已登记的慢图，启动时冻结回执。先核对实际设备图和当前父版 A/A；只有完整条件吻合才能复用一次历史筛选。显式给出历史登记名可复现旧实验。

Qwen2.5-7B 注意力后的 BF16 RMSNorm 使用[两次舍入与整请求评价](references/qwen2-rmsnorm-bf16.md)。HCU 工程可通过 `python -m agent.qwen_norm_advisor --help` 用实际父版 Profile 选择行分组或单发射融合。

## 硬件上下文协议

Source campaign 会冻结一份 `hcu-hardware-v1` 快照并把摘要作为 evidence ID 注入每轮请求。模型必须结合快照中的架构、wavefront、CU、线程上限、LDS、寄存器和工具链选择路线。候选的编译产物、设备包、Profile 和形状证据要沿同一候选与同一物理 PCI 绑定。

快照中的 `kernel_static` 只表示编译或反汇编可观察内容。`kernel_dynamic` 中的 `mmac_instructions`、`occupancy`、`dram_bytes` 和寄存器活跃度缺失时保持 `null` 或 `unknown`。静态 MMAC opcode 不能推导动态执行次数或利用率。预测资源写入 `resource_prediction` 并标记 `source=prediction`，实测资源必须引用当前候选的 Profile 或设备包证据。

每轮 patch 或 repair 选择一个机制族并显式填写 `mechanism`、`route`、`shape_ids`、`hardware_evidence_ids` 和 `resource_prediction`。证据不足时提交 `measurement` 路线，先完成编译、反汇编、完整调用正确性和同卡配对，再评价收益。


八题可用 `optimization.release_dispatch.prepare(task, *inputs)` 为固定输入缓冲区准备完整调用，调用返回的函数即可取得新输出。准备阶段验证布局、数值契约与物理卡，复用阶段允许原地更新输入值。矩阵开发计时关闭 TF32 与 FP16 低精度归约。F1–F3 源码 campaign 在 `--operator-skill --target-shape D05` 基础上可加 `--library-feedback`；DAG 与 MCP 使用 `library_feedback: true`。控制器按物理 PCI、登记轴序、数值参考与形状查询并冻结配对记录。引用时注明被测实现，候选更换后重新做正确性和计时。

F2/F3 的已有 `--profile` 可配合 `--comparison-profile 历史Profile目录` 冻结同输入的历史设备活动。比较前核对任务、目标形状、输入哈希、PCI、环境和启动器，提示中包含可引用的 `historical_profile_comparison`，恢复时重新校验原始证据。DAG 的 `comparison_profile` 使用 metadata.json 的路径与 SHA-256，MCP 使用 Profile 目录。多核调用按逐次核时间求和后取中位数，完整调用收益继续用独立配对检验。

部署清单中的工程形状可用 `python -m agent.engineering_campaign start ID --task 任务键 --shape 轴序几何` 启动。先用 `python -m agent.release_targets` 查看轴序、可编辑父版、工程评测与发布后端。工程补充形状的记录绑定发布清单和原数值契约，默认预算为两次模型请求、两份补丁、一次 Profile 和八次配对。入口按绑定 PCI 扫描八卡并保留准入记录，共享模型使用无排队时单次派发的现行准入及同一服务锁。按同一 ID 的 `resume` 恢复任务。报告相对可编辑父版及已发布后端各自的完整调用变化，保存失败版本和停止理由。
