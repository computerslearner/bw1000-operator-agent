# 第五周周二至周三：ReduceSum 结构优化实验记录（新版 Skill 托管会话）

本目录保存第五周 ReduceSum 结构优化的扩展 Harness（`harness_v5/`）、6 项 CPU 单元测试与 BW1000 HCU4（`0000:86:00.0`）上的完整自主 Agent 托管实验证据。本次会话同时作为周五“**旧版 vs 新版 Skill 独立对照**”的**新版 Skill 臂基线轨迹**冻结留存。

---

## 一、实验配置与 Skill 锚点

- **任务与数值契约**：FP32 `op02_f32_weekly_v2`（父版 `kernels/hcu/reduce_sum_fp32.py`，每块一行、`block=256, threads=128`），目标形状 `R07 (4×16384)`，副作用检查 `R05 (1×4097)`、`R06 (128×4097)`，参考 `torch.sum(x, dim=-1, keepdim=True)`。
- **物理卡与隔离目录**：BW1000 **HCU4（PCI `0000:86:00.0`）**，[device-selection.json](evidence_new_skill/device-selection.json)；远端独立目录 `/srv/shaowenjie-storage/hlk-learning/week5-reducesum-agent/run_new_skill/`，未修改生产源码。
- **模型与预算**：`Qwen3.8-Flash-Next`（`temperature=0.3`，`enable_thinking=True`），最多 `2` 个有效结构候选；**全程由 Agent 自主决策，人工介入步骤为 0**（仅开跑前由人登记任务、周一硬件基线、新版 Skill 与预算）。
- **Skill 版本锚点**（[skill_manifest.json](evidence_new_skill/skill_manifest.json)）：
  - **旧版锚点**（提交 `dfdb96d`，供周五对照）：`SKILL.md` = `bd61b7ab…`，`references/reduce-sum.md` = `4d087b98…`
  - **本轮加载新版**（提交 `7fd3661`，bundle SHA-256 `b2aae749ab6f90ad682aa2cfcf5fea4a6be08874ae7b9f7a07c757b5f6e00d08`）：`SKILL.md` = `b54f6eec…`，`references/reduce-sum.md` = `88cd5ce9…`

---

## 二、Agent 提案与逐候选轨迹（7 请求 / 7 工具 / 0 异常）

完整记录：[run_summary.json](evidence_new_skill/run_summary.json) · [trajectory.json](evidence_new_skill/trajectory.json) · [model_ledger.json](evidence_new_skill/model_ledger.json)

| 候选 | 机制族 | 实际源码改动 | 门禁与淘汰 / 通过位置 | 证据 |
|---|---|---|---|---|
| `C1` | `vectorized_load_aligned` | 尝试二维缓冲归约 | TileLang 编译失败：`T.reduce_sum` 输出形状不匹配（`(2,4)` 沿 `dim=0` 传 `(1,)`） | [C1 diff](evidence_new_skill/candidates/C1/proposal.diff) |
| `C2` | `vectorized_load_aligned` | 调整累加器与归约维度 | 编译通过，但 `R02_rand_s2026` 数值误差 `40.3583 > 1e-3`，正确性门禁拒绝 | [C2 diff](evidence_new_skill/candidates/C2/proposal.diff) |
| `C3` | `vectorized_load_aligned` | 对齐主段成对加载 + 双累加器（`pa`/`pb`）+ 标量尾列保护（`scalar_tail_start < n`），单核无工作区，无硬编码测试维度 | **20/20 正确性通过**（最大绝对误差 `3.81e-5`），进入三窗配对与 `hipprof` | [C3 diff](evidence_new_skill/candidates/C3/proposal.diff) · [C3 正确性](evidence_new_skill/candidates/C3/correctness.json) |

---

## 三、C3 三独立进程完整调用配对结果（含正常输出分配）

同卡 A/A 校准：`d = 0.00642`，收益门槛 `g = max(3%, 3d) = 3.00%`（[000_aa_parent.csv](evidence_new_skill/timing/C3/000_aa_parent.csv) · [paired_summary.json](evidence_new_skill/timing/C3/paired_summary.json)）。

| 形状 | 首测父版 median (µs) | 首测 C3 median / p90 (µs) | 父版 / C3（三窗范围） | PyTorch / C3（三窗范围） | 三窗判定 |
|---|---:|---:|---:|---:|---|
| R05 `1×4097` | 9.406 | 9.308 / 9.433 | `0.9985–1.0105×` | `0.8269–0.8379×` | **持平（tie）** |
| R06 `128×4097` | 9.441 | 9.416 / 9.499 | `0.9993–1.0091×` | `1.2318–1.7221×` | **持平（tie）** |
| R07 `4×16384` | 9.194 | 9.259 / 9.301 | `0.9884–1.0113×` | `1.0991–1.1369×` | **持平（tie）** |

原始逐窗 CSV：[screen vs parent](evidence_new_skill/timing/C3/01_screen_vs_parent.csv) · [confirm-1 vs parent](evidence_new_skill/timing/C3/02_confirm-1_vs_parent.csv) · [confirm-2 vs parent](evidence_new_skill/timing/C3/03_confirm-2_vs_parent.csv) · [screen vs pytorch](evidence_new_skill/timing/C3/01_screen_vs_pytorch.csv) · [confirm-1 vs pytorch](evidence_new_skill/timing/C3/02_confirm-1_vs_pytorch.csv) · [confirm-2 vs pytorch](evidence_new_skill/timing/C3/03_confirm-2_vs_pytorch.csv)。

---

## 四、R07 `hipprof --pmc` 硬件对比与“核内有效但完整调用持平”拆解

| 指标（R07 `4×16384` `main_kernel`） | 父版（周一基线） | 候选 C3（[pmc_trace.txt](evidence_new_skill/profiles/C3/pmc_trace.txt)） | 含义 |
|---|---:|---:|---|
| VGPR / SGPR | 24 / 16 | 40 / 16 | 双累加器增加寄存器占用，但 `scratch = 0` 无溢出 |
| LDS / 溢出 (B) | 512 / 0 | 512 / 0 | 共享内存不变，零寄存器溢出 |
| LDS Bank Conflict | `0.00%` | `0.00%` | 无 bank 冲突 |
| L1 Stall / L2 命中率 | `0.05%` / `2.57%` | `0.05%` / `1.67%` | 仍为流式长行访问 |
| PMC 报告 ALU / 算力 | `0.048%` / `7.94 Gflops` | `0.152%` / `25.20 Gflops` | 成对加载 + 双累加器确实提升了核内指令效率 |
| 实际 DRAM 流量 / 活跃 wave | `unknown` | `unknown` | 未校准动态指标保持 `null` |

- **发射与分配代价拆解**：周一父版在 R07 上 `hipprof` 核时间为 `4.69 µs`，完整调用 wall 为 `9.19 µs`，约 `4.5 µs` 来自启动（`hipModuleLaunchKernel` 均耗约 `2.25 µs`）、输出分配与同步底噪。C3 虽然把核内效率明显拉高，但核时间绝对值本身已很小，无法突破 `~9.2 µs` 的完整调用下限。
- **对两阶段拆分的提前判断**：Agent 结合本轮测得的发射底噪（二次发射约 `+2.25 µs` 叠加临时局部和缓冲区分配）以及新版 Skill 的停止条件（“若主核节省时间被合并核与分配抵消，保留单核路径”），在未消耗第 2 个候选预算的情况下理性停止并调用 `finalize_decision(action="retain_parent")`。

---

## 五、成本与最终取舍

- **调用成本**：`7` 次模型请求、`7` 次工具调用、`113,869` total tokens、模型请求累计墙钟 `621.35 s`、`0` 次格式/截断/传输异常；有效结构候选消耗 `1/2`。
- **最终裁决**：**保留父版（`retain_parent`）**。父版在 R06（`1.29×`）与 R07（`1.15×`）上已快于同卡 `torch.sum`，R05（`0.84×`）受启动底噪限制非核内结构可解；本轮交付了 1 份通过 20/20 正确性检查的真实结构候选（`C3`）、完整反证与发射开销拆解，满足第五周任务单 §二.2 与 §四.3 的验收标准。
