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

---

## 六、Round 2（升级底座复跑）：双结构路线实测闭环（`evidence_new_skill_v2/`）

针对 Round 1 暴露的三个短板（`C3` 做了 2–3 次 `tl::AllReduce` 却未反馈给模型、模型只用 `1/2` 候选预算就靠纸面估算放弃多块拆分、缺少 TileLang 语法速查卡），我们在完成 **P1–P5 底座升级**（提交 `8127a76`、`f699d6f`）后，在同一物理卡 **HCU4（`0000:86:00.0`）** 上重新执行了完整自主优化会话（[run_summary.json](evidence_new_skill_v2/run_summary.json) · [trajectory.json](evidence_new_skill_v2/trajectory.json) · [model_ledger.json](evidence_new_skill_v2/model_ledger.json) · [skill_manifest.json](evidence_new_skill_v2/skill_manifest.json)，Skill bundle SHA-256 `87a40385…`）。

- **调用与门禁**：`12` 次模型请求、`14` 次工具调用、`348,721` tokens、模型墙钟 `1394.0 s`、`0` 次异常、`0` 人工介入；用满 **`2/2` 有效结构候选**（`C7`、`C8`），同卡 A/A `d = 0.01274`、门槛 `g = 3.82%`。其中 `C2/C4` 缺少证据字段在 10 ms 内被预检拦截；`C7` 经过 `C1/C3/C5/C6` 调试跑通两阶段拆分核，`C8` 单核双流单次归约**首稿一次通过 20/20 正确性检查**。

### 双路线实测结果对比

| 候选与结构路线 | 正确性与 `hip_audit` | R05 (`1×4097`) 父/候 | R06 (`128×4097`) 父/候 | R07 (`4×16384`) 父/候 & PyTorch/候 | PMC 硬件拆解 |
|---|---|---:|---:|---|---|
| **`C7` (`hybrid_structural`)**<br>R07 两阶段 16 块拆分（grid `4→64` + `merge` 核）；R05/R06 保留父版图 | 20/20（误差 `3.8e-5`）；[C7 diff](evidence_new_skill_v2/candidates/C7/proposal.diff) | `0.993–1.003×`<br>持平 | `1.008–1.010×`<br>持平 | **退化 `0.516–0.522×`**（`9.26 → 17.82 µs`，慢 `1.92×`）；PyTorch/C7 `0.561–0.578×` | [C7 PMC](evidence_new_skill_v2/profiles/C7/pmc_trace.txt)：64 块 `main_part_kernel` 仍耗 `~4 µs`，`main_merge_kernel` 再加 `~4 µs`，叠加第二次 FFI 启动与临时缓冲分配——**实测证伪 R07 的“CU 利用率不足”假设** |
| **`C8` (`register_wave_shuffle`)**<br>单核零分配：双独立寄存器累加流，线程内合并后仅 **1 次** `T.reduce_sum`；R05/R06 保留父版图 | 20/20（误差 `3.8e-5`）；**`allreduce_count = 1`, `syncthreads = 0`, 零告警**；[C8 diff](evidence_new_skill_v2/candidates/C8/proposal.diff) | `0.993–1.004×`<br>持平 | `1.002–1.010×`<br>持平 | **持平 `0.993–1.016×`**（`9.35 → 9.32 µs`）；PyTorch/C8 `1.081–1.101×` | [C8 PMC](evidence_new_skill_v2/profiles/C8/pmc_trace.txt)：`VGPR=24, LDS=512B, scratch=0`，`L1 active` 从 `1.61%` 升至 **`4.90%`**（翻 3 倍），证明双流并行加载确实落地，但核时间与 `7.94 Gflops` 未突破单次派发延迟底噪 |

- **Round 1 vs Round 2 的核心进步**：
  1. **告别纸面猜想**：Round 1 只测了 1 个候选就提前停止；Round 2 实机跑通并测完了**两阶段 64 块拆分（`C7`）**和**单核双流单次归约（`C8`）**两条完全不同的结构路线。
  2. **彻底修掉“假优化”**：`C8` 在 `hip_audit` 下严格做到 `allreduce_count = 1`、`R05/R06` 零副作用，且 `L1 active` 实测提升 3 倍。
  3. **给出不可辩驳的最终硬件结论**：在 `256 KB` 的 `R07 (4×16384)` 上，单次 GPU 派发底噪（`~4 µs`）+ 宿主启动/输出分配底噪（`~4.5 µs`）已占满 `9.2 µs` 墙钟，**任何核内结构重构都已无 >3% 空间，新增阶段只会把耗时翻倍至 `17.8 µs`**；父版已快于 PyTorch `1.08–1.10×`，后续唯一有效方向是优化宿主调用路径（如 `prepared` 启动器）。

---

## 七、Round 3（移植 MMAC 三项架构改革复测：`evidence_reformed/`）

为验证 MMAC 的三项架构改革（编译前资源预估器 `reduce_resource_estimator.py` + 确定性微扫 `micro_sweep_reduce` + 按行规模自动合成器 `reduce_composer.py`）在超短核 ReduceSum 上的效果，在同一物理卡 **HCU4（`0000:86:00.0`）** 上重新执行了完整自主优化会话（[run_summary.json](evidence_reformed/run_summary.json) · [trajectory.json](evidence_reformed/trajectory.json) · [model_ledger.json](evidence_reformed/model_ledger.json) · [device-selection.json](evidence_reformed/device-selection.json)，Skill bundle SHA-256 `87a40385…`）。

- **调用与成本**：`12` 次模型请求、`16` 次工具调用、`516,991` tokens、模型墙钟 `1534.13 s`、`0` 异常、`0` 人工介入；用满 `4/4` 微扫与 `2/2` 有效结构候选（`C1`、`C4`），最终裁决 **`retain_parent`**。

### 7.1 四轮确定性微扫与两候选实测汇总

| 阶段 / 候选 | 覆盖范围与机制 | 正确性与 `hip_audit` | R05 (`1×4097`) | R06 (`128×4097`) | R07 (`4×16384`) | 关键发现 |
|---|---|---|---:|---:|---:|---|
| 4 轮微扫 `S1–S4`（[sweeps/](evidence_reformed/sweeps/)） | `shared_vec`（`t=64/128/256/512/1024 × u=2/4`，10 个编过）+ `reg_unroll`/`two_stage_split`（因模板标量作用域未编过） | 10/10 编过变体 **`global_vec_loads = 0`** | — | `0.793–0.821×`（`11.30–12.24 µs`） | `0.828–0.835×`（`11.60–11.84 µs`） | 即便最轻的 `t=64`（零跨 wave 同步、512 B LDS）也因 LDS 搬运与 `~2 µs` 包装底噪慢于父版 |
| `C1` (`vectorized_load_aligned`) | 2D→1D 累加合并尝试向量化加载（[C1 diff](evidence_reformed/candidates/C1/proposal.diff)） | 20/20 通过（误差 `7.63e-5`）；`global_vec_loads = 0`、触发二次 `AllReduce` | `0.328–0.587×`（`30.39 µs`） | `0.305–0.578×`（`24.04 µs`） | `0.085–0.119×`（`123.65 µs`） | [C1 PMC](evidence_reformed/profiles/C1/pmc_trace.txt)：`L1 stall` 飙升至 `62.4%`，彻底证伪该写法 |
| **`C4` (`multi_block_split`)** | R07 两阶段 16 块拆分（grid `512 → 16384` 线程）+ R05/R06 回退父版图（[C4 diff](evidence_reformed/candidates/C4/proposal.diff)） | 20/20 通过（误差 `3.81e-5`） | `0.843–0.854×`（`11.20 vs 9.44 µs`） | `0.813–0.822×`（`11.71 vs 9.54 µs`） | **`0.573–0.579×`**（`16.21 vs 9.39 µs`） | [C4 PMC](evidence_reformed/profiles/C4/pmc_trace.txt)：阶段 1 核时间 `7→4 µs`、L2 命中 `2.57%→24.4%`、`7.9→141 Gflops`，但第二阶段 `merge` 核派发底噪 `~4 µs` + 宿主 `1.95 µs` 彻底吃光收益 |

### 7.2 Round 3 额外暴露的两项高价值工程事实

1. **MMAC 与 ReduceSum 收益差异的物理根因**：MMAC `2048³` 是 `190 µs` 级计算/访存密集核，架构改革直接兑现 **`+14.8%`**（`1024³` **`+7.0%`**）双形状晋升；而 ReduceSum R07 是 **`9.3 µs` 级发射/分配底噪受限超短核**（单次 GPU 派发底噪 `~4 µs` ≈ 父版全核 `4.69 µs`），不仅两阶段拆分在算术上不可能回本，连 `C4` 中字节完全相同的 `R05/R06` 路径仅因多一层 Python 包装就额外引入 `~1.8–2.2 µs` 开销（`11.20/11.71 vs 9.44/9.54 µs`）。
2. **模板作用域缺陷已修复**：本轮微扫暴露了 `reduce_composer.py` 中 `reg_unroll` 与 `two_stage_split` 模板使用局部标量累加变量触发 TileLang 0.1.12 `Immutable variable used outside its defining region` 的问题；现已将两模板统一改为 1D fragment `partial[lane]` 下标累加，并通过全部 15/15 项单元测试。
3. **本轮计时环境备注**：`C1` 阶段 A/A 校准期间出现瞬时抖动（`aa_d = 2.439`，`C1` 三窗均标记 `unstable`），到 `C4` 阶段父版恢复稳定（`9.39–9.54 µs`），所有原始 CSV 均完整保留在 [evidence_reformed/timing/](evidence_reformed/timing/)。

---

## 八、Round 4（`opt_engine` 双后端 + 10 形状分层套件 `layered10` 全量晋升：`evidence_layered10/`）

在完成通用双后端优化底座 [opt_engine](../opt_engine/README.md)（`bottleneck_analyzer` + `aa_guard` + `hip_direct_vec4` 零包装原生 HIP 后端）并将测评集升级为 **10 形状分层基准 `layered10`**（2 小 + 4 中 + 4 大，兼顾方形、宽扁长条、高瘦长条与非对齐尾列）后，在 **BW1000 HCU4（`0000:86:00.0`）** 上运行了完整自主优化一轮（[run_summary.json](evidence_layered10/run_summary.json) · [trajectory.json](evidence_layered10/trajectory.json) · [model_ledger.json](evidence_layered10/model_ledger.json) · [device-selection.json](evidence_layered10/device-selection.json)）。

- **调用与门禁**：`8` 次模型请求、`12` 次工具调用、`330,989` tokens、模型墙钟 `760.01 s`、`0` 异常、`0` 人工介入；用完 `6/6` 跨形态微扫，仅消耗 `1/2` 正式候选预算即以 `C1` 实现 **`archive_candidate`** 正式晋升。
- **抗噪声 A/A 校准**：首轮一次通过（`attempts = 1`、`aa_d = 0.01735`、门槛 `g = 5.21%`）。
- **正确性与指令审计**：**`30/30` 项检查一次通过**（`max_abs_err = 9.16e-5 < 1e-3`，[correctness.json](evidence_layered10/candidates/C1/correctness.json)）；`compiled_hip_audit` 确认全部形状 **`global_vec_load_count = 1`**、**`wave_shfl_count = 6`**、`allreduce_count = 0`、`syncthreads = 1`；`hipprof` 证实单次调用仅 1 次 launch、`VGPR = 24`、`LDS` 由 `512 B` 降至 **`32 B`**、`scratch = 0`、`bank conflict = 0.00%`、算力由 `7.94 → 29.56 Gflops`（`3.72×`）。
- **C1 几何自适应纯 C++ 分派**（无硬编码测试维度，[candidate.py](evidence_layered10/candidates/C1/candidate.py)）：
  - `short_col`（`n <= 512`）：`hip_direct_vec4`, `t=64, u=4`（单 wave64 零跨 wave 屏障）
  - `low_m`（`m < 80`）：`hip_direct_vec4`, `t=512, u=4`
  - `high_m`（`m >= 80, n < 8192`）：`hip_direct_vec4`, `t=128, u=4`
  - `high_m_long`（`m >= 80, n >= 8192`）：`hip_direct_vec4`, `t=1024, u=4`

### 10 形状分层三独立进程配对结果（7 胜 / 3 平 / 0 退化）

| 分档 | 形状 ID `(M×N)` | 形态特征 | 首测父版 (µs) | 首测 C1 (µs) | 父版 / C1（3 窗范围） | PyTorch / C1（3 窗范围） | 三窗裁决 |
|---|---|---|---:|---:|---:|---:|---|
| 小 | `S1_sq (256×256)` | 小方形 | 9.753 | **5.800** | **`1.682–1.707×`** | **`1.301–1.639×`** | **gain** |
| 小 | `S2_narrow (1×4097)` | 极少行非对齐 | 9.780 | **5.714** | **`1.712–1.738×`** | **`1.397–2.514×`** | **gain** |
| 中 | `M1_sq (1024×1024)` | 中方形 | 9.725 | **6.417** | **`1.514–1.552×`** | **`1.556–1.932×`** | **gain** |
| 中 | `M2_wide (4×16384)` | 少行极宽 | 9.669 | **5.675** | **`1.704–1.750×`** | **`1.837–2.067×`** | **gain** |
| 中 | `M3_med_odd (128×4097)` | 中宽非对齐 | 9.853 | **5.797** | **`1.700–1.776×`** | **`2.017–2.112×`** | **gain** |
| 中 | `M4_tall (8192×128)` | 高窄短列 | 28.323 | 28.298 | `0.999–1.001×` | `1.003–1.163×` | tie |
| 大 | `L1_sq (4096×4096)` | 大方形（64 MB） | 57.061 | 56.561 | `1.005–1.009×` | `1.054–1.237×` | tie |
| 大 | `L2_wide (256×32768)` | 大宽长条（32 MB） | 39.038 | **31.382** | **`1.244–1.248×`** | **`1.292–1.318×`** | **gain** |
| 大 | `L3_tall (32768×256)` | 超高窄（32 MB） | 107.076 | 107.026 | `1.001–1.004×` | `0.467–0.700×` | tie |
| 大 | `L4_odd (1024×16387)` | 大宽非对齐（64 MB） | 75.380 | **54.068** | **`1.394–1.398×`** | **`1.090–1.181×`** | **gain** |

- **残余机会洞察（Agent 自主提出）**：`L3_tall (32768×256)` 上 `torch.sum` 快 `1.4–2.1×`，因为当前 1 block/row 映射每块仅处理 `1 KB`（共 `32768` 块，调度开销占比高）；后续只需在 `hip_direct_backend.py` 中为高窄长条引入**多行合并块（如 `8 rows/block`、每 wave64 负责 1 行）**即可进一步攻克 `L3_tall` 与 `M4_tall`。

---

## 九、Round 5（满血硬件感知 + Multi-Row-Per-Block MLP：`evidence_layered10_hwperc/`，10/10 全线反超 PyTorch）

在为 `opt_engine` 接入 **4 项高信噪比硬件感知增强**（`gfx936` 微架构卡 + 真实 ISA 汇编剖析器 + 三联 PMC 含 L2 读放大比 + 父/候差分诊断卡）并在 [hip_direct_backend.py](../opt_engine/hip_direct_backend.py) 中落地针对高窄矩阵的 **`hip_reduce_sum_fp32_multirow_kernel`**（`m >= 80 * ROWS_PER_BLOCK` 时自动启用 `sub-wave32` / `wave64` 多行合并块 + 多行预取 MLP，零 LDS、零 `__syncthreads()`）后，在 **BW1000 HCU4（`0000:86:00.0`）** 上完成了新一轮完整自主优化（[run_summary.json](evidence_layered10_hwperc/run_summary.json) · [model_ledger.json](evidence_layered10_hwperc/model_ledger.json) · [device-selection.json](evidence_layered10_hwperc/device-selection.json) · [C1 candidate.py](evidence_layered10_hwperc/candidates/C1/candidate.py)）。

- **调用与门禁**：`9` 次模型请求、`12` 次工具调用、`375,089` tokens、模型墙钟 `876.98 s`、`0` 异常、`0` 人工介入；`6/6` 微扫 + `1/2` 有效候选即以 `C1` 正式晋升（**`archive_candidate`**）。
- **抗噪声 A/A 校准**：一次通过（`attempts = 1`、`aa_d = 0.01728`、`max_rel_iqr = 0.024`、门槛 `g = 5.18%`）。
- **正确性、ISA 汇编与三联 PMC 实证**：
  - **`30/30` 项正确性检查一次通过**（`max_abs_err = 9.16e-5 < 1e-3`）。
  - 真实 `gfx936` ISA：`VGPR = 28`、`SGPR = 31`、`AGPR = 0`、`scratch = 0`、`LDS = 64 B`；全局读 **5× `dwordx4`（128-bit）+ 2× 标量**（`wide_ratio = 0.7143`）；**12 条硬件 `wave64` shuffle**、仅 1 次 `s_barrier`、`0` 告警。
  - 三联 PMC：`1` 次 launch/调用、**`L2 read amplification = 1.007×`**、`bank conflict = 0.00%`。

### 10 形状分层三独立进程配对结果（10/10 全线领先父版且 10/10 全面反超 PyTorch `torch.sum`，0 退化）

| 分档 | 形状 ID `(M×N)` | 首测父版 (µs) | Round 4 旧 C1 (µs) | **Round 5 新 C1 (µs)** | **父版 / 新 C1（3 窗范围）** | **PyTorch / 新 C1（3 窗范围）** | 有效带宽 / 裁决 |
|---|---|---:|---:|---:|---:|---:|---|
| 小 | `S1_sq (256×256)` | 9.73 | 5.80 | **5.81** | **`1.675–1.717×`** | **`1.683–1.731×`** | **gain** |
| 小 | `S2_narrow (1×4097)` | 9.98 | 5.71 | **5.76** | **`1.685–1.760×`** | **`1.369–1.408×`** | **gain** |
| 中 | `M1_sq (1024×1024)` | 9.80 | 6.42 | **8.28** | **`1.182–1.186×`** | **`1.475–1.505×`** | `506.5 GB/s` · **gain** |
| 中 | `M2_wide (4×16384)` | 9.73 | 5.68 | **5.66** | **`1.695–1.728×`** | **`1.826–1.874×`** | **gain** |
| 中 | `M3_med_odd (128×4097)` | 9.86 | 5.80 | **5.68** | **`1.737–1.775×`** | **`2.077–2.085×`** | `369.3 GB/s` · **gain** |
| 中 | `M4_tall (8192×128)` | 28.31 | 28.30 | **5.75** | **`4.843–4.956×`** | **`4.882–4.916×`** | **`729.4 GB/s` · gain** |
| 大 | `L1_sq (4096×4096)` | 56.90 | 56.56 | **50.73** | **`1.120–1.123×`** | **`1.179–1.182×`** | **`1322.9 GB/s` · gain** |
| 大 | `L2_wide (256×32768)` | 38.90 | 31.38 | **31.36** | **`1.240–1.249×`** | **`1.284–1.295×`** | **`1069.9 GB/s` · gain** |
| 大 | `L3_tall (32768×256)` | 106.95 | 107.03 | **38.22** | **`2.444–2.798×`** | **`1.128–1.203×`** | **`878.0 GB/s` · mixed（全窗大胜）** |
| 大 | `L4_odd (1024×16387)` | 75.69 | 54.07 | **53.99** | **`1.394–1.402×`** | **`1.175–1.182×`** | **`1243.2 GB/s` · gain** |

- **相较 Round 4 的核心突破**：此前唯三持平的大/高窄形状全部实现大跨越——`M4_tall` **`28.30 → 5.75 µs`（`4.84–4.96×`）**、`L3_tall` **`107.03 → 38.22 µs`（`2.44–2.80×` 并彻底反超 PyTorch `1.13–1.20×`）**、`L1_sq` **`56.56 → 50.73 µs`（`1.12×`，逼近同卡带宽上限 `1322.9 GB/s`）**。

---

## 十、周五新旧 Skill 独立对照（旧版 `dfdb96d` 控制臂：`evidence_old_skill_layered10_ab/`）

在同一套现行工具链、初始源码、模型与 2 候选预算下，将 `--skill-dir` 切换为旧版提交 `dfdb96d`（`SKILL.md` SHA-256 `bd61b7ab…`），在空闲物理卡 **`HCU[7]`（`0000:9e:00.0`）** 上独立跑完对照会话（[run_summary.json](evidence_old_skill_layered10_ab/run_summary.json) · [device-selection.json](evidence_old_skill_layered10_ab/device-selection.json)）：

- **成本与门禁**：`7` 次模型请求、`12` 次工具调用、`264,294` tokens、模型墙钟 `727.94 s`、`0` 异常；同卡 A/A 校准 `aa_d = 0.01328`、门槛 `g = 3.98%`，`30/30` 正确性通过（`max_abs_err = 9.16e-5`），以 `C1` 实现 `archive_candidate`（`10/10` 胜父版且 `10/10` 胜 PyTorch，0 退化：`R07 1.70–1.72×`、`M4_tall 4.86–4.94×`、`L3_tall 43.75 µs / p90 49.64 µs`、`L1_sq 1.12×`）。
- **与新版 Skill 臂（第九节）的完整一页复盘**：见 [韩灵康_第五周新旧Skill对比复盘.md](../韩灵康_第五周新旧Skill对比复盘.md)。



