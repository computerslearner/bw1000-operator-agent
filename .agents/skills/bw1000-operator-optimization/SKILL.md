---
name: bw1000-operator-optimization
description: 为 BW1000 上已有正确源码选择算子优化方向。覆盖逐元素、归约、归一化、矩阵乘和两类融合的源码假设、适用形状、反证与精度边界。适用于优化 Agent 的提案及审阅。
---

# BW1000 算子优化方向

按任务选取下表的一份指引。先读父源码和当前反馈级别允许看到的证据，核对有效 plan 与实际启动。每轮说明哪个开销可能随形状放大、打算改变哪段源码、什么现象会推翻假设。指引提供公共先验；具体测量需要引用当前候选的证据 ID。沿用当前运行的任务契约、完整调用和配对确认协议。

## 四层硬件诊断顺序（纯 TileLang 提案前必查）

每次提出纯 TileLang 源码改动前，先阅读当前目标形状的硬件体检卡（BW1000 `gfx936`：80 CU、Wave64、64 KiB LDS/块、1024 线程/块、**无独立 AGPR**、VGPR 驻留阶梯 `<=64 / <=128 / <=256`）与父版实测证据，按以下四层逐项定位瓶颈并显式引用 `evidence_id`：

| 诊断层级 | 核心硬件指标（当前卡 + 当前形状） | 异常信号 → 首选纯 TileLang 优化方向 | 停止 / 避坑条件 |
|---|---|---|---|
| **1. 启动底噪与网格粒度** | `wall_us` vs `kernel_us`、`launch_count`、`grid / 80 CU`、`blocks_per_cu`、`work_per_block` | ① `grid < 80` 且 `kernel_us >= 20 µs` → 缩小输出 Tile 或算法更换为 **2-Stage Split-K / 拆行**；<br>② `grid >> 80` 且每块工作极小（如高窄归约 `N <= 512`）→ **每块多行合并（Multi-Row per Block）**；<br>③ `kernel_us << wall_us`（如 `< 10 µs`）→ 保持单核，禁止拆双核 | 若预期核内节省小于二次发射与临时缓冲代价，严禁盲目拆两阶段 |
| **2. 访存效率与缓存复用** | `L1_stall_pct`、`L2_hit_pct`、`L2_read_amplification`、`L2_write_amplification`、ISA 宽访存占比（`dwordx2/x4`）、`eff_bw` | ① 归约逐元素分支读致 `global_vec_loads == 0` → **主段无分支 `T.copy` 向量化 + 奇尾标量保护** / 寄存器多路展开；<br>② 矩阵乘 `L2_read_amp` 高或 `L1_stall > 10%` → **`T.use_swizzle(panel_size=4/8)`**（L2 CTA 光栅重排）或调大复用 Tile；<br>③ 奇 `K` 全循环带分支 → **快主循环 `T.copy` + 末尾单尾块保护** | `measured_dram_bytes` 缺失时标 `unknown`，禁止把有效带宽当真实显存带宽；严禁在奇数行距强行忽略对齐与 `< n` 保护 |
| **3. 同步与片上共享内存** | `LDS_bank_conflict_pct`、`LDS_bytes`、`AllReduce` / `s_barrier` 次数、`wave_shfl` 计数 | ① `LDS_bank_conflict_pct >= 5%` → **`T.annotate_layout({buf: tilelang.layout.make_swizzled_layout(buf)})`**；<br>② 归约多次 `AllReduce` 或不必要跨 Wave 同步 → **寄存器先合并再单次 `T.reduce_sum`**，或单 Wave64 内用 `T.warp_reduce_sum` | 改布局时固定计算 Tile 便于归因；禁止多 lane 写同一槽或漏屏障 |
| **4. 算力、寄存器与流水线** | `VGPR`、`SGPR`、`scratch_bytes`、`max_blocks_per_cu`、`v_mmac` 计数、`alu_pct` | ① `scratch > 0` → 立即降 Tile、`tile_k`、流水级数或切换重读/分段归约；<br>② `VGPR > 128` 卡死在 `4 waves/CU`（1 块/CU）→ 调整 `tile_m/tile_n/tile_k`、`threads` 或 `policy=T.GemmWarpPolicy.*` 压回 `<= 128 VGPR`；<br>③ LDS 与 VGPR 均有余量且 `L1_stall` 高 → 试 `T.Pipelined(..., num_stages=2)` | 静态 VGPR 不能直接推导动态占用率；双缓冲导致 LDS 翻倍挤压驻留或 `scratch > 0` 立即回退；绝不允许静默丢失 `v_mmac` |

**纯 TileLang 通用红线与实证反例**：
- **纯源码边界**：所有改动必须在 TileLang Python DSL（`@T.prim_func`、`T.Kernel`、`T.copy`、`T.Parallel`、`T.gemm`、`T.reduce_sum`、`T.Pipelined`、`T.use_swizzle`、`T.annotate_layout`）内完成；严禁调用 `torch.sum`/`torch.mm` 回退、严禁内联 `load_inline`/自定义 `__global__` C++ 内核、严禁硬编码测试形状常数（如 `if n == 16384:`）。
- **单改线程数/列块不构成结构优化**（第四周 ReduceSum `1024 列/1024 线程` 与 `64 线程` 完整调用均持平；Softmax `512` 线程在大形状退化至 `0.255×`）。
- **分块越大不代表越快**（MMAC `1024³` 上 `MMAC64` `44.86 µs` 快于 `MMAC128` `51.16 µs`，到 `2048³` 才反转；`128×128×32` 盲开 `num_stages=2` 使 LDS 从 `16→32 KiB` 驻留砍半，实测退化至 `0.569×`）。
- **核时间下降不等于完整调用获益**（R08 核时间降 `12.5%` 但完整调用持平；R07 拆 16 块核时间降 `43%` 但二次发射与临时缓冲使完整调用退化至 `0.52–0.58×`），一律以**同卡 A/A + 三独立进程完整调用配对**（含正常输出分配）为准。
- **TileLang-Hygon 0.1.12 编写与审计红线**：禁写 `from __future__ import annotations`；`T.Parallel` 内所有写入下标必须包含全部并行循环变量；多累加器先在线程内合并成单个 1D/按行片段再做 **1 次** `T.reduce_sum`；MMAC 必须保留 `_GFX936_FP16_MMAC` 兼容宏并核对 `compiled_hip_audit`（真实向量加载 / `AllReduce` 次数 / `v_mmac` 计数）。
- **严禁纸面劝退**：历史负结果只作风险监测项；在正式候选预算用完前，应根据上一轮的 **Profile Diff 卡**切换另一条有硬件依据的纯 TileLang 路线验证后再裁决。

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
