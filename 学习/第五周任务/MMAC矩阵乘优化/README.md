# 第五周周三至周四：MMAC 矩阵乘优化实验记录（P1–P5 升级底座实测）

本目录保存第五周 MMAC FP16→FP32→FP16 矩阵乘优化的父版基线（`parent_mmac.py`）、升级后的 Harness（`harness_mmac/`，集成 P1–P5 预检、编译 HIP 审计、TileLang 速查卡与预算探索门禁）、单元测试与 BW1000 HCU4（`0000:86:00.0`）上的完整自主 Agent 实验证据。

---

## 一、实验配置与 P1–P5 底座升级验证

- **任务与数值契约**：FP16 输入、FP32 累加、FP16 输出；正确性参考 `(A.float() @ B.float()).half()`（`atol = rtol = 5e-3`），性能对照同时比较**各形状较快既有 MMAC 父版**（`1024³` 用 `MMAC64`，`2048³` 用 `MMAC128`，见 [parent_mmac.py](harness_mmac/parent_mmac.py)）与**同卡 FP16 `torch.mm`**。
- **非 32 整除 `K` 尾块门禁**：每次候选提交必须通过 `1024³`（2 种子）、`2048³`（2 种子）、`256×270×256`、`512×530×512`、`1024×1040×1024`（`K % 32 != 0`）及生命周期共 **8 项检查**，并通过 `compiled_hip_audit` 确认生成代码包含合法 `v_mmac` 调用（防止静默退回标量）。
- **物理卡与成本**：BW1000 **HCU4（PCI `0000:86:00.0`）**，[device-selection-mmac.json](evidence_mmac_opt/device-selection-mmac.json)；`Qwen3.8-Flash-Next`，**`6` 次模型请求、`8` 次工具调用、`141,348` tokens、模型墙钟 `587.93 s`、`0` 次异常、`0` 人工介入**；新版 Skill bundle SHA-256 `d8020481d198210872fa59cd6614eb1188521327dce571e89bcbe34915283c10`（[skill_manifest.json](evidence_mmac_opt/skill_manifest.json)）。
- **P1–P5 升级直接成效**：**首稿正确率 `2/2 = 100%`**（`C1` 与 `C2` 均一次编译通过、8/8 正确性全过、最大误差 `9.77e-4`、`v_mmac` 完好），且完整用满 `2/2` 候选预算验证了两条不同结构机制，彻底消除了此前多轮试错才写对源码的浪费。

---

## 二、1024³ / 2048³ 分块反转解释与逐候选结果

完整记录：[run_summary.json](evidence_mmac_opt/run_summary.json) · [trajectory.json](evidence_mmac_opt/trajectory.json) · [model_ledger.json](evidence_mmac_opt/model_ledger.json)

- **分块反转原因（Agent 结合周一硬件快照给出）**：BW1000 有 `80 CU`；在 `1024³` 上，`MMAC128` 仅发射 `8×8 = 64` 个 block（填不满 80 CU，16 个 CU 空转），而 `MMAC64` 发射 `16×16 = 256` 块（每 CU 3.2 块），因此 `MMAC64`（`44.86 µs`）快于 `MMAC128`（`51.16 µs`）；到 `2048³` 时 `MMAC128` 发射 `16×16 = 256` 块填满 80 CU，且更大 tile 降低了 A/B 重复读取，反超 `MMAC64`（`183.82` vs `234.96 µs`）。

| 候选 | 机制族 | 实际源码改动 | 正确性与 `v_mmac` 审计 | 证据 |
|---|---|---|---|---|
| `C1` | `mmac_pipeline` | 将主循环 `T.serial` 改为 `T.Pipelined(num_stages=2)` 软件流水/双缓冲 | **首稿 8/8 通过**（最大误差 `9.77e-4`）；`1024³`/`2048³` 均含 `mmac_call_count = 6` | [C1 diff](evidence_mmac_opt/candidates/C1/proposal.diff) · [C1 正确性](evidence_mmac_opt/candidates/C1/correctness.json) |
| `C2` | `mmac_shape_dispatch` | 将大分派 tile 从 `128×128×32` 改为 `128×64×32`（同 256 线程、swizzle、串行 K），并将 `1024³` 纳入该分派 | **首稿 8/8 通过**（最大误差 `9.77e-4`）；`1024³`/`2048³` 均含 `mmac_call_count = 5` | [C2 diff](evidence_mmac_opt/candidates/C2/proposal.diff) · [C2 正确性](evidence_mmac_opt/candidates/C2/correctness.json) |

---

## 三、三独立进程完整调用配对结果（含正常输出分配）

同卡 A/A 校准：`d = 0.01025`，收益门槛 `g = max(3%, 3d) = 3.08%`（[000_aa_parent.csv](evidence_mmac_opt/timing/C1/000_aa_parent.csv)）。

| 候选与形状 | 首测父版 median (µs) | 首测候选 median / p90 (µs) | 父版 / 候选（三窗范围） | PyTorch / 候选（三窗范围） | 三窗判定 |
|---|---:|---:|---:|---:|---|
| `C1` · `1024³` | 45.185 | 44.408 / 44.532 | `1.0157–1.0200×` | `0.3775–0.6498×` | 持平（tie） |
| `C1` · `2048³` | 189.898 | 333.641 / 333.847 | `0.5692–0.5715×` | `0.1755–0.1764×` | **退化（regression）** |
| **`C2` · `1024³`** | **45.247** | **42.603 / 42.722** | **`1.0614–1.0624×`** | **`0.3973–0.3985×`** | **稳定获益（gain）** |
| `C2` · `2048³` | 189.583 | 353.796 / 362.854 | `0.5359–0.5385×` | `0.1813–0.2645×` | **退化（regression）** |

原始配对摘要与 CSV：[C1 paired_summary.json](evidence_mmac_opt/timing/C1/paired_summary.json) · [C2 paired_summary.json](evidence_mmac_opt/timing/C2/paired_summary.json)。

---

## 四、`hipprof --pmc` 硬件机理拆解与最终取舍

| 候选与形状 | VGPR / LDS / 溢出 | LDS Bank Conflict | L1 Stall | L1 Active | 机理结论 | 原始记录 |
|---|---|---:|---:|---:|---|---|
| 父版 `MMAC128` `2048³` | 136 / 16 KiB / 0 B | `8.57%` | `14.52%` | `52.89%` | 基线参照 | [周一 PMC](../设备与环境基线/raw_records/hipprof_mmac128_2048_pmc_trace.txt) |
| `C1`（2 级流水）`2048³` | 108 / **32 KiB** / 0 B | `4.71%` | `8.42%` | **`30.22%`** | 虽然降低了 L1 stall 和 bank conflict，但 LDS 翻倍至 32 KiB 把 64 KiB/CU 的驻留块数从 4 块砍到 2 块，导致活跃度暴跌、整体退化 `0.569×` | [C1 M2048 PMC](evidence_mmac_opt/profiles/C1/M2048_pmc_trace.txt) |
| `C2`（`128×64`）`1024³` | 64 / 12 KiB / 0 B | — | — | **`73.8%`** | 低资源 + 更高并行度，在 `1024³` 上稳定加速 **`1.062×`**，同时击败 `MMAC64` 和 `MMAC128` | [C2 M1024 PMC](evidence_mmac_opt/profiles/C2/M1024_pmc_trace.txt) |
| `C2`（`128×64`）`2048³` | 64 / 12 KiB / 0 B | `11.57%` | — | — | `tile_n` 减半使 A 矩阵 L2/DRAM 重读翻倍（`N/64` vs `N/128`）、LDS 操作数增至 `3.01M`，导致 `2048³` 退化 `0.537×` | [C2 M2048 PMC](evidence_mmac_opt/profiles/C2/M2048_pmc_trace.txt) |

- **最终裁决**：**保留父版（`retain_parent`）**。因为 `C1` 与 `C2` 均在 `2048³` 上三窗退化，按“零退化”硬门槛不可替换父版；但本轮通过 100% 首稿正确率与真实 PMC 数据，精准定位了 BW1000 上两个关键硬件规律：① `MMAC128` 双缓冲 LDS 翻倍会砍半驻留块数（高价值反例，可写回 `matmul.md`）；② `128×64` 在 `1024³` 上稳定胜过 `MMAC64`（`1.062×`），下一轮只需将 `128×64` 仅分派给中等规模、在 `2048³` 保留 `128×128` 即可在不退化前提下兑现加速。

---

## 五、三项架构改革后的自主优化复测（双形状零回退确认晋升）

针对 Round 1“首稿全对但因单模板覆盖和手工猜参导致 0 晋升”的根因，在 `harness_mmac/` 落地三项架构改革并更新 `matmul.md`：
1. **编译前硬件资源预估器**（[resource_estimator.py](harness_mmac/resource_estimator.py) / `estimate_mmac_config`）：零 GPU 开销预筛 LDS 字节、每 CU 驻留块数、grid 块数与 80 CU 填充率，编译前直接拦截超限或驻留砍半风险；
2. **确定性微扫工具**（`micro_sweep_mmac`）：由 LLM 提出配置批次，经预估器过滤后在 HCU4 上批量完成 `v_mmac` 审计 + 单种子正确性 + 快速同卡配对排序，不消耗正式候选预算；
3. **按形状最优自动分派合成器**（[dispatch_composer.py](harness_mmac/dispatch_composer.py) / `compose_and_verify_dispatch`）：将微扫选出的 `mid_cfg` 与 `large_cfg` 合成为单一无硬编码 `build(m, k, n)`（自带 `K % tile_k != 0` 尾块守卫与 `_GFX936_FP16_MMAC`），再送入 8 项完整正确性门禁与 3 独立进程配对验证。

### 5.1 改革后实机运行概况与微扫探索轨迹

- **物理卡与成本**：BW1000 **HCU4（PCI `0000:86:00.0`）**，[device-selection.json](evidence_mmac_reformed/device-selection.json)；`Qwen3.8-Flash-Next`，**`7` 次模型请求、`10` 次工具调用、`236,216` tokens、模型墙钟 `660.39 s`、`0` 次异常、`0` 人工介入**；更新后 Skill bundle SHA-256 `b46559860e09f34c5a01a8c91efbe96d3794279c177908e8d2396e4d8014e99e`（[skill_manifest.json](evidence_mmac_reformed/skill_manifest.json)）。
- **4 轮确定性微扫发现**（原始记录见 [sweeps/](evidence_mmac_reformed/sweeps/)）：
  - `S1_M1024` / `S4_M1024`：`64×64×32 / threads=128 / swizzle=True` 两轮独立微扫均列第一（`1.0613×`、`1.0697×`），而不加 `swizzle` 的同配置仅 `0.9896× / 1.0004×`，精准验证 `swizzle` 为唯一因果；
  - `S2_M2048`：批量证伪 `num_stages=2` 软件流水变体（`tile_k=32 s2 = 0.5556×`，`128×128×16 s2 = 0.4469×`，`tile_k=64 = 0.5787×`）；
  - `S3_M2048`：Agent 依据 `S2` 负结果自主转向大输出 tile 复用，发掘 **`128×256×32 / threads=256 / swizzle=True`**（微扫 `1.1112×`，显著优于 `128×128×32` 基线）。
- **自动合成的统一候选 `C1`**（[candidate.py](evidence_mmac_reformed/candidates/C1/candidate.py) · [proposal.diff](evidence_mmac_reformed/candidates/C1/proposal.diff)）：
  - `mid_cfg`：`64×64×32, threads=128, stages=1, swizzle=True`（`blocks_128 < 160`）
  - `large_cfg`：`128×256×32, threads=256, stages=1, swizzle=True`（`blocks_128 >= 160`，Agent 自主将阈值从 `80` 调至 `160`，因为 `tile_n=256` 需要约 2 倍 `blocks_128` 才能填满 80 CU）
  - **正确性与指令审计**：`1024³`、`2048³`、`K=270/530/1040` 及生命周期 **8/8 一次通过**，`max_abs_err = 9.77e-4`（`< 5e-3`），全部 5 形状 `mmac_call_count = 5`、`allreduce_count = 0`（[correctness.json](evidence_mmac_reformed/candidates/C1/correctness.json)）。

### 5.2 三独立进程完整调用配对与架构改革前后对比

同卡 A/A 校准：`d = 0.00132`（`0.132%`），收益门槛 `g = 3.00%`（[000_aa_parent.csv](evidence_mmac_reformed/timing/C1/000_aa_parent.csv)）。

| 轮次 / 候选与形状 | 首测父版 median (µs) | 首测候选 median / p90 (µs) | 父版 / 候选（三窗范围） | PyTorch / 候选（三窗范围） | 三窗判定与最终裁决 |
|---|---:|---:|---:|---:|---|
| 改革前最优（Round 1 `C2` · `1024³`） | 45.247 | 42.603 / 42.722 | `1.0614–1.0624×` | `0.3973–0.3985×` | gain（但 `2048³` `0.537×` 退化 → `retain_parent`） |
| **改革后 `C1` · `1024³`** | **45.246** | **42.288 / 42.560** | **`1.0678–1.0729×`** | **`0.3964–0.3984×`** | **稳定获益（3/3 gain）** |
| **改革后 `C1` · `2048³`** | **190.089** | **165.569 / 165.838** | **`1.1477–1.1481×`** | **`0.3534–0.3540×`** | **稳定获益（3/3 gain）→ `archive_candidate`** |

原始配对摘要与 `hipprof` 记录：[paired_summary.json](evidence_mmac_reformed/timing/C1/paired_summary.json) · [run_summary.json](evidence_mmac_reformed/run_summary.json) · [M1024 PMC](evidence_mmac_reformed/profiles/C1/M1024/pmc/trace.txt) · [M2048 PMC](evidence_mmac_reformed/profiles/C1/M2048/pmc/trace.txt)。

### 5.3 `hipprof --pmc` 机理核验与科学诚实边界

- **`1024³` 分支**：`VGPR = 88`、`LDS = 8 KiB`（8 blocks/CU）、`scratch = 0`、`LDS bank conflict = 3.74%`，单纯通过 swizzled LDS 布局兑现 **`+6.8% ~ +7.3%`** 加速。
- **`2048³` 分支**：`128×256×32` 将 A 矩阵跨 N 维重读减半（`16 → 8`），`LDS bank conflict` 从父版 **`8.57%` 降至 `4.77%`**，`VGPR = 224`（`< 255` 上限，`scratch = 0`），兑现 **`+14.8%`** 实机加速。
- **诚实保留的边界与反证**：
  1. Agent 主动报告其初始“降低 L1 stall”的预测被 `hipprof` **证伪**（`L1 stall` 实际从 `14.52% → 18.64%`，`L2 hit` `90.74% → 88.91%`），`2048³` 增益真实源于 A 重读减半与 LDS bank conflict 减半；
  2. 同卡 `torch.mm` 仍显著快于自研内核（`PyTorch / C1 ≈ 0.354×` on `2048³`、`0.397×` on `1024³`），与厂商闭源汇编库的差距仍待后续多级寄存器分块/指令调度研究缩小；
  3. `VGPR = 224` 接近上限，且分派阈值 `160` 仅在 `blocks_128 = 64` 与 `256` 实测，中间区间 `[80, 160)` 待后续多形状验证；`measured_dram_bytes` 与 `measured_occupancy` 仍严格保持未观测/仅计有效带宽。

---

## 六、10 形状分层工程基准 `layered10` 完整一轮实测（`evidence_layered10/`）

为覆盖小/中/大三档（2 小 + 4 中 + 4 大）以及方形、宽扁预填充、高瘦长窄和非 32 整除 `K` 尾块，使用 `opt_engine` 升级后的底座（`aa_guard` + `bottleneck_analyzer` + `panel_size / warp_policy / k_pack / vec_epilogue`）在 **BW1000 HCU4（`0000:86:00.0`）** 上完成了 `layered10` 完整自主优化一轮（[run_summary.json](evidence_layered10/run_summary.json) · [trajectory.json](evidence_layered10/trajectory.json) · [model_ledger.json](evidence_layered10/model_ledger.json) · [device-selection.json](evidence_layered10/device-selection.json)）。

- **调用与抗噪声 A/A**：`11` 次模型请求、`16` 次工具调用、`476,414` tokens、模型墙钟 `1052.91 s`、`0` 异常、`0` 人工介入；用满 `6/6` 跨形态微扫与 `2/2` 正式候选（`C1`、`C3`）。**`aa_guard` 在本轮实战立功**：第 1 次 A/A 出现抖动被自动拦截冷却重试，第 2 次取得 `aa_d = 0.00268 (0.27%)`、`gate_g = 3.00%` 的干净校准。
- **正确性**：`C1` 与 `C3` 均一次通过 **14/14** 正确性检查（涵盖 10 形状 + `K270/K530/K1040` 非 32 整除尾块 + 生命周期，`max_abs_err = 1.95e-3 < 5e-3`，全部形状 `v_mmac` 完好）。

### `C1 → C3` 10 形状分层三独立进程配对对比

| 分档 | 形状 ID `(M×K×N)` | 形态特征 | 首测父版 (µs) | C1 (µs / 3 窗) | **C3 (µs / 3 窗)** | PyTorch / C3（3 窗） | C3 三窗状态 |
|---|---|---|---:|---:|---:|---:|---|
| 小 | `S1_sq (256³)` | 小方形 | 21.564 | 15.552 (`1.38–1.40×`) | **15.552 (`1.39–1.53×`)** | `0.453–0.463×` | mixed (1 gain, 2 unstable) |
| 小 | `S2_narrow (64×1024×512)` | 小窄扁 | 30.461 | 40.026 (`0.76×` 退化) | **28.946 (`1.048–1.052×`)** | `0.267–0.274×` | **3/3 gain（修复退化）** |
| 中 | `M1_sq (1024³)` | 中方形 | 45.777 | 45.742 (`1.00–1.01×`) | 45.602 (`0.994–1.004×`) | `0.369–0.372×` | tie |
| 中 | `M2_wide (128×2048×4096)` | 宽扁预填充 | 73.038 | 72.228 (`1.01–1.02×`) | 71.766 (`0.991–1.018×`) | `0.310–0.310×` | tie |
| 中 | `M3_tall (4096×1024×256)` | 高瘦长窄 | 47.028 | 47.718 (`0.990–0.991×`) | 47.742 (`0.970–0.993×`) | **`1.133–1.147×`** | mixed (2 tie, 1 reg) |
| 中 | `M4_oddK (512×1040×512)` | 非 32 整除 K | 32.894 | 50.966 (`0.65×` 退化) | **32.928 (`0.999–1.005×`)** | `0.344–0.348×` | **tie（修复退化）** |
| 大 | `L1_sq (2048³)` | 大方形 | 188.939 | **179.473 (`1.053–1.062×`)** | **180.111 (`0.971–1.057×`)** | `0.340–0.340×` | mixed (2 gain, 1 unstable) |
| 大 | `L2_wide (128×3584×18944)` | LLM 超宽投影 | 182.226 | 184.944 (`0.988–0.990×`) | 184.463 (`0.988–1.119×`) | `0.608–0.609×` | mixed (2 tie, 1 unstable) |
| 大 | `L3_tall (8192×1024×512)` | 超高窄 | 116.237 | 119.064 (`0.977–0.979×`) | 118.499 (`0.978–0.987×`) | `0.337–0.342×` | tie |
| 大 | `L4_large_rect (2048×4096×2048)` | 深 K 大方阵 | 324.473 | 319.621 (`1.015–1.019×`) | **319.336 (`1.016–1.047×`)** | **`1.219–1.224×`** | mixed (2 tie, 1 gain) |

- **10 形状压力测试的关键收获**：
  1. **长窄与尾块守卫不可或缺**：`C1` 在 `S2_narrow`（`0.76×`）和 `M4_oddK`（`0.65×`）暴露了宽 tile 误入窄行/尾块路径的退化；`C3`（[candidate.py](evidence_layered10/candidates/C3/candidate.py)）通过路径守卫分派（仅整除且 `M >= 128` 启用宽 tile + `panel_size=8`，尾块与窄行固定回落 `64×64×32 th128`）彻底消除两处退化并使 `S2_narrow` 转为 **`1.05×` 三窗稳定获益**；
  2. **高瘦与深 K 大方阵上已反超 `torch.mm`**：在 `M3_tall (4096×1024×256)` 与 `L4_large_rect (2048×4096×2048)` 上，自研 MMAC 比同卡 `torch.mm` 分别快 **`1.14×`** 和 **`1.22×`**；
  3. **资源干净与保守裁决**：`C3` 在 `2048³` 上 `VGPR = 132`（低于父版 `136`）、`LDS = 16 KiB`、`scratch = 0`、`bank conflict = 8.43%`；仅因 `M3_tall` 第 3 窗出现边缘 `0.970×` 与 `L1_sq`/`L2_wide` 出现瞬时抖动窗口，按零退化硬门槛保守裁决 **`retain_parent`**。

---

## 七、满血硬件感知 + 3 分段快尾 + XOR-Swizzled HIP-Direct 实测（`evidence_layered10_hwperc/`）

在为 `opt_engine` 接入 **4 项高信噪比硬件感知增强**（`gfx936` 微架构卡 + 真实 ISA 汇编剖析器 + 三联 PMC 含 L2 读放大比 + 父/候差分诊断卡）、为 [dispatch_composer.py](harness_mmac/dispatch_composer.py) 升级 **3 分段分派（`small_cfg`）+ 快路径 `gemm_k_tail`**、并为 [hip_direct_backend.py](../opt_engine/hip_direct_backend.py) 实现 **XOR-swizzled `half4_t B_lds`（100% `ds_read_b64`）+ `union` 复用 128-bit `uint4` 向量化 `C_epi` 写回**后，在 **BW1000 HCU4（`0000:86:00.0`）** 上完成了新一轮 `layered10` 完整自主 Agent 实测（[run_summary.json](evidence_layered10_hwperc/run_summary.json) · [model_ledger.json](evidence_layered10_hwperc/model_ledger.json) · [device-selection.json](evidence_layered10_hwperc/device-selection.json) · [C2 candidate.py](evidence_layered10_hwperc/candidates/C2/candidate.py)）。

### 7.1 自主 Agent 首次在 10 形状全集实现正式晋升（`archive_candidate: C2`，7 胜 / 3 平 / 0 退化）

- **调用与门禁**：`11` 次模型请求、`14` 次工具调用、`554,047` tokens、模型墙钟 `1303.22 s`、`0` 异常、`0` 人工介入；用满 `6/6` 微扫与 `2/2` 候选，最终晋升 **`C2`**（`14/14` 正确性检查通过，A/A 一次通过：`aa_d = 0.01707`、`gate_g = 5.12%`）。
- **硬指标实证**：
  - 小/中档（`64×64×32 th128 + swizzle` + 快路径 `gemm_k_tail`）：`M1024` 上 `LDS bank conflict` 由 **`8.57% → 3.64%`**（`VGPR = 88`、`LDS = 8 KiB`、`l2_read_amplification = 1.001×`、`scratch = 0`）；
  - 大档（`128×128×32 th256 + panel_size=8`）：`M2048` 上三联 PMC 的 **`l2_read_amplification` 由 `1.392× → 1.341×`**（`22800 → 21969 KB`）、`L1 stall` 由 `14.37% → 13.82%`（`VGPR = 132`、`LDS = 16 KiB`、`scratch = 0`）。

| 分档 | 形状 ID `(M×K×N)` | 首测父版 (µs) | **自主晋升 C2 (µs)** | **父版 / C2（3 窗范围）** | PyTorch / C2（3 窗） | C2 三窗裁决 | **修复版 HIP-Direct（单窗对照 µs / vs 父版）** |
|---|---|---:|---:|---:|---:|---|---:|
| 小 | `S1_sq (256³)` | 21.71 | **11.93** | **`1.803–1.819×`** | `0.586–0.606×` | **gain** | `13.01 µs` (`1.803×`) |
| 小 | `S2_narrow (64×1024×512)` | 30.65 | **27.38** | **`1.117–1.120×`** | `0.281–0.288×` | **gain** | `32.00 µs` (`0.951×`) |
| 中 | `M1_sq (1024³)` | 45.72 | **42.79** | **`1.069–1.073×`** | `0.396–0.398×` | **gain** | `44.36 µs` (`1.025×`) |
| 中 | `M2_wide (128×2048×4096)` | 73.28 | **66.21** | **`1.106–1.107×`** | `0.336–0.339×` | **gain** | `82.07 µs` (`0.888×`) |
| 中 | `M3_tall (4096×1024×256)` | 47.19 | **44.61** | **`1.058–1.065×`** | **`1.221–1.226×`** | **gain** | `49.90 µs` (`0.935×`) |
| 中 | `M4_oddK (512×1040×512)` | 32.94 | **27.83** | **`1.182–1.186×`** | `0.403–0.408×` | **gain** | `80.70 µs` (`0.403×`) |
| 大 | `L1_sq (2048³)` | 189.53 | **179.85** | **`1.053–1.056×`** | `0.340–0.341×` | **gain** | **`142.80 µs` (`1.324×` · `120.3 TF`)** |
| 大 | `L2_wide (128×3584×18944)` | 182.31 | 184.49 | `0.988–0.991×` | `0.599–0.609×` | tie | `214.74 µs` (`0.832×`) |
| 大 | `L3_tall (8192×1024×512)` | 116.44 | 118.88 | `0.978–0.981×` | `0.339–0.345×` | tie | **`90.88 µs` (`1.253×`)** |
| 大 | `L4_large_rect (2048×4096×2048)` | 324.42 | 319.33 | `1.016–1.017×` | **`1.219–1.221×`** | tie | **`254.49 µs` (`1.267×` · `1.527× vs torch`)** |

### 7.2 修复版 XOR-Swizzled HIP-Direct MMAC 的 ISA 突破与双后端互补边界

- **Sweep 故障定位与修复**：Agent 运行期间诚实报告 `hip_direct` 扩展编译失败；赛后定位为 `hip_mmac_gemm_tail_kernel` 新增快路径中对 `const __half` 直接 `static_cast<_Float16>`（HIP 需 `reinterpret_cast<const _Float16*>`）。修复后在 HCU4 一次通过 **`14/14` 全量正确性门禁**（`max_abs_err = 1.95e-3`）。
- **ISA 级彻底清零三项告警**：对比 TileLang `C2`（`VGPR=132`、`lds_r_wide=0.111` 32/36 窄读、`gstore_wide=0.0` 64 标量写），修复版 HIP-Direct `128×256×32 (w2x4, db0)` 在 `gfx936` 真实汇编中取得 **`VGPR = 120`（`<=128`）、`SGPR = 19`、`scratch = 0`、`lds_r_wide = 1.000`（0 条 `ds_read_u16`）、`gstore_wide = 1.000`（100% 128-bit `global_store_dwordx4`）**。
- **双后端黄金互补边界**：TileLang `C2` 统治小/中/奇 K 与超宽浅 M 形状（7/10 三窗确认胜出）；HIP-Direct `128×256×32` 统治大计算密集方阵与深 K 矩阵（`L1_sq 142.80 µs / 1.324×`、`L3_tall 90.88 µs / 1.253×`、`L4_large_rect 254.49 µs / 1.267×` 且领先 `torch.mm` **`1.527×`**），为后续“单模块内 TileLang + HIP-Direct 混合分派”奠定了直接实证基础。

---

## 八、混合双后端融合 MMAC 深度优化实测（`evidence_hybrid_dual_backend/`，10/10 全线加速）

针对第七节暴露的两项剩余微架构机会，在 [hip_direct_backend.py](../opt_engine/hip_direct_backend.py) 落地了 **`A_lds` 零读冲突步长（`A_STRIDE_H4 = BK/4 + 1`、`gcd(9,16)=1`，`2048³` 单项再提速 `+10.2%`）** 与 **单缓冲 LDS + 寄存器级软件预取（`REG_PF`，不翻倍 LDS，攻克 `L2_wide` 浅 M 流式瓶颈）**，并在 [dispatch_composer.py](harness_mmac/dispatch_composer.py) 新增零硬编码混合双后端生成器 `compose_hybrid_mmac_source`（按纯硬件网格规则分派：大 2D 密集 `grid_m>=2 && grid_n>=2 && blocks>=80` 走 HIP-Direct `128×256×32`，大 1D 超宽流式 `grid_m==1 && blocks_128>=80` 走 HIP-Direct `128×128×32 REG_PF`，小/中/窄/奇 K 走 TileLang `C2` 64×64 swizzled + 快 `gemm_k_tail`）。

在 **BW1000 HCU4（`0000:86:00.0`）** 上按完整同卡协议完成验收（[hybrid_summary.json](evidence_hybrid_dual_backend/hybrid_summary.json) · [device-selection.json](evidence_hybrid_dual_backend/device-selection.json) · [H1 candidate.py](evidence_hybrid_dual_backend/candidates/H1/candidate.py) · [correctness.json](evidence_hybrid_dual_backend/candidates/H1/correctness.json)）：

- **门禁与校准**：**`14/14` 全量正确性一次通过**（含 `K270/K530/K1040` 非 32 整除尾块与生命周期，`max_abs_err = 1.953e-3 < 5e-3`）；抗噪声 A/A 一次通过（`attempts = 1`、`aa_d = 0.00611`、`max_rel_iqr = 0.0174`、门槛 `g = 3.00%`），最终 **`promotion_eligible = True`**。
- **`2048³` 真实 ISA + 三联 PMC 跨越**：
  - `kernel_us`：`180.0 → 129.0 µs`（**`1.40×` 核时加速**）、`ALU` 活跃率 **`37.26%`**；
  - 寄存器驻留阶跃：**`VGPR 136 (4w/CU) → 124 (8w/CU)`**、`SGPR = 32`、`AGPR = 0`、`scratch = 0`、`LDS = 25,600 B`；
  - 访存彻底对齐：**`L1 stall` 由 `14.52% → 0.343%`（降幅 42×）**、**`L2 read amplification` 由 `1.392× → 1.000×`（精确 `16,388 KB = 16 MiB`）**、**`L2 write amplification = 1.000×`（精确 `8,192 KB = 8 MiB`）**；ISA 宽指令比 `global_load = 1.00`、`lds_read = 1.00`、`global_store = 1.00`。
  - 诚实记录残余机会：`hipprof` 观测到 `lds_bank_conflict_pct = 13.69%`（主要来自 `A_lds` 写侧与 `C_epi` 16-bit 写侧，为后续进一步冲击 `<100 µs` 留下明确靶点）。

### 10 形状分层三独立进程配对结果（10/10 全线加速、0 持平、0 退化）

| 分档 | 形状 ID `(M×K×N)` | 父版 (µs) | **混合双后端 H1 (µs)** | **父版 / H1（3 窗范围）** | **PyTorch / H1（3 窗）** | 实测算力 | 三窗状态与命中后端 |
|---|---|---:|---:|---:|---:|---:|---|
| 小 | `S1_sq (256³)` | 21.59 | **11.96** | **`1.805–1.823×`** | `0.580–0.593×` | 2.8 TF | mixed (`2 gain + 1 unstable`，全窗 >1.8×) · TileLang `64×64` swz |
| 小 | `S2_narrow (64×1024×512)` | 30.55 | **27.30** | **`1.116–1.120×`** | `0.282–0.288×` | 2.5 TF | **3/3 gain** · TileLang `64×64` swz |
| 中 | `M1_sq (1024³)` | 45.65 | **42.84** | **`1.066–1.069×`** | `0.398–0.399×` | 50.1 TF | **3/3 gain** · TileLang `64×64` swz |
| 中 | `M2_wide (128×2048×4096)` | 72.97 | **65.99** | **`1.106–1.109×`** | `0.337–0.341×` | 32.5 TF | **3/3 gain** · TileLang `64×64` swz |
| 中 | `M3_tall (4096×1024×256)` | 47.18 | **44.39** | **`1.062–1.064×`** | **`1.222–1.227×`** | 48.4 TF | **3/3 gain** · TileLang `64×64` swz |
| 中 | `M4_oddK (512×1040×512)` | 32.87 | **27.80** | **`1.182–1.183×`** | `0.404–0.405×` | 19.6 TF | **3/3 gain** · TileLang 快 `gemm_k_tail` |
| 大 | `L1_sq (2048³)` | 190.85 | **133.38** | **`1.423–1.431×`** | `0.457–0.460×` | **`128.8 TF`** | **3/3 gain** · HIP-Direct `128×256×32` |
| 大 | `L2_wide (128×3584×18944)` | 182.86 | **157.80** | **`1.156–1.160×`** | `0.712–0.714×` | **`110.1 TF`** | **3/3 gain** · HIP-Direct `128×128×32 (REG_PF)` |
| 大 | `L3_tall (8192×1024×512)` | 116.53 | **86.20** | **`1.352–1.359×`** | `0.463–0.468×` | **`99.7 TF`** | **3/3 gain** · HIP-Direct `128×256×32` |
| 大 | `L4_large_rect (2048×4096×2048)` | 325.71 | **231.77** | **`1.402–1.405×`** | **`1.678–1.686×`** | **`148.2 TF`** | **3/3 gain** · HIP-Direct `128×256×32` |

---

## 九、Agent v2 自由 HIP C++ 源码演化实测（突破模板天花板 + 4.5× 延迟提速）

为解决“此前 Agent 仅在人工模板上调参/分派、难以产生纯算法级跃迁”的根本瓶颈，在 [opt_engine/](../opt_engine/) 上构建了四支柱自由源码演化引擎（Roofline 路由 + 按需 `gfx936` 算法模式卡 + 自由 HIP 沙箱自修复 + 多代精英池），并在 BW1000 上完成了两个互补典型形状的端到端实测：

### 9.1 Pilot 1 v2：`S2_narrow (64×1024×512)` — 零模板自主写出 2-Kernel Split-K（`2.26–2.31×` 晋升）

- **设备绑定与证据**：BW1000 **`HCU[6]`（`0000:bf:00.0`）**，[run_summary.json](evidence_v2_pilot1_s2_splitk/run_summary.json) · [device-selection.json](evidence_v2_pilot1_s2_splitk/device-selection.json) · [自主合成 N1 源码](evidence_v2_pilot1_s2_splitk/nodes/N1/kernel.hip)。
- **路由与自主合成**：Roofline Router 诊断出 `8 blocks << 80 CU`、`gap_to_library = 4.06×` → 判定 `ALGO_REWRITE_REQUIRED` 并召回 `split_k_gemm`（含 AMD `gfx936` `vL1D` 跨 CU 非一致性规则）。Agent **无任何预设 Split-K 模板，第 1 代（`N1`）即自主写出完整两阶段 Split-K HIP C++ 内核**（Stage 1：`BM=64, BN=32, BK=32, SPLIT_K=8` 将网格从 `8 → 128 blocks` 填满 80 CU，写入 L2 驻留 FP32 workspace；Stage 2：向量化 FP32→FP16 归约合并）。
- **一次通过与三窗口正式晋升**：`N1` **一次编译通过、一次正确性通过**（多 seed + 生命周期，`max_abs_err = 2.44e-4`），A/A 校准 `aa_d = 0.00237, gate_g = 3.00%`，三独立进程配对 **`['gain', 'gain', 'gain']`**，9 次模型请求、0 异常：
  - **端到端墙钟**：`30.963 µs → 13.421 µs`（**`2.259–2.307×` vs base**，较第八节 TileLang `C2` `27.30 µs` 再快 **`2.03×`**，与同卡 `torch.mm = 7.254 µs` 差距从 `4.27×` 收窄至 `1.85×`）；
  - **三联 PMC 与真实 ISA**：`kernel_us 41.0 → 12.0 µs`（**`3.42×`**）、`GFLOPS 78.55 → 428.96`（**`5.46×`**）、`L2 hit 52.89% → 70.06%`、`VGPR = 39`、`SGPR = 20`、`scratch = 0`、**`0` 条 ISA 告警**。
  - **第 2 代安全止损**：Agent 读取 `N1` 三联 PMC 后精准发现 `l2_write_amplification = 16.0` 与 Stage 2 发射底噪，自主尝试单核融合（`N2–N5`），受 DTK 25.04 缺少 `__ldcg` 与向量 `__shfl_xor` 重载限制未通过编译，门禁安全保留已验证冠军 `N1`。

### 9.2 Pilot 2：`L1_sq (2048³)` 强手写基线边界 & Agent 4.5× 延迟提速对比

- **设备绑定与证据**：BW1000 **`HCU[7]`（`0000:9e:00.0`）**，第一轮（提速前）[evidence_v2_pilot2_2048/run_summary.json](evidence_v2_pilot2_2048/run_summary.json)，第二轮（提速 + 护栏升级后）[evidence_v2_pilot2_2048_v2/run_summary.json](evidence_v2_pilot2_2048_v2/run_summary.json)。
- **强基线诚实边界（`N0 = 130.5 µs / 131.5 TF`）**：在已手工优化至 `VGPR=121`、`L1 stall=0.23%`、`L2 read/write amp=1.000×` 的计算密集强基线上，Agent 通过 PMC 与 ISA 准确识别了 `128 blocks / 80 CU = 1.6 waves` 尾波量化、`13.86% LDS conflict` 与 `64× ds_write_b16` epilogue，并在两轮尝试中分别探索了无 LDS `warp_shuffle_epilogue` 与 `128×128` 3.2-wave tile；受沙盒次数限制未产出通过数值正确性的新核，门禁严格回退至 `N0`（`0` 误晋升、`aa_d = 1.0e-5`）。
- **Agent 延迟提速改造实测（`4.51×` 模型提速）**：针对第一轮每次演化耗时 ~35 min 的工程痛点，落地了**补丁优先 `edits`、自适应 `thinking_token_budget`（`1024 → 512`）与 `max_tokens`（`8192 → 4096`）、DTK 25.04 HIP API 预检护栏及 `runtime/sysroot` 头文件自动注入**：

| 指标 | Pilot 2 第一轮（改造前） | **Pilot 2 v2（改造后）** | 变化 |
|---|---:|---:|---:|
| 绑定设备与形状 | `HCU[7] 0000:9e:00.0` · `2048³` | `HCU[7] 0000:9e:00.0` · `2048³` | 同卡同形状 |
| 模型请求数 / 沙盒迭代 | `9 reqs` / `6 iters` | `8 reqs` / `4 iters` | 紧凑收敛 |
| 总 Token 消耗 | `256,606` | **`103,882`** | **`-59.5%`** |
| **LLM 累计等待耗时** | **`2076.88 s (34.6 min)`** | **`460.27 s (7.67 min)`** | **`4.51× 加速`** |
| 异常次数 / 门禁结论 | `0` / 安全保留 `N0` | `0` / 安全保留 `N0` | 零异常、零误晋升 |

---

## 十、H2 统一纯 HIP 后端深化与 Agent v3 实测（2026-12-18，HCU4）

针对 H1 在 6 个中小形状未并入 Split-K、且 `2048³` 停留在 `512T 1 Block/CU` + `13.9%` LDS Bank Conflict + `8` 次 Epilogue 屏障的问题，完成了全形状纯 HIP **H2** 后端重构与 **Agent v3** 升级，全部绑定 **`HCU[4]` (`0000:86:00.0`)** 验证：

### 10.1 2048³ 单轴微架构消融与关键硬件边界

- **核心突破（`T1`：`128×128×32`, `256T`, `VGPR=128`, `0 B` spill, `2 Block/CU`）**：
  - 将 `C_epi`（8 次 `__syncthreads()` + 64 条 16-bit 写 LDS）替换为 3-shuffle `warp_shuffle_store_c_fp16`：单项 `130.23 → 120.21 µs`（**+8.3%**）；
  - 改用 256 线程 `128×128×32`（2 Block/CU、256 块 = 3.2 wave）+ Split-Role 128-bit `uint4` A/B 加载 + 零填充零冲突布局 `a_phys_bk32_0bc` / `b_swizzle_0bc` + 单缓冲 `REG_PF`：`2048³` 压至 **`110.67 µs`（155.2 TF，相对 H1 提速 1.18×）**，`hipprof --pmc` 实测 **LDS Bank Conflict = 0.0000000000%**、**L2 命中率 89.16%**（高于同卡 `torch.mm` 的 82.21%）、**`scratch = 0 B`**。
- **与 `torch.mm` 剩余差距的硬件归因**：同卡 `hipprof` 显示 `torch.mm` 在 `2048³` 调用 Tensile 汇编核 `MT256×256`（`512T`, `212 VGPR`, `65536 B` LDS, `58.86 µs / 292 TF`），而 `hipcc` C++ 层 `__launch_bounds__(512)` 强制将 VGPR 截断至 `128`（大累加器直接触发 424–688 B 溢出），说明剩余 ~1.88× 差距属于纯汇编级寄存器/指令排程边界。

### 10.2 统一纯 HIP 后端 H2：10 形状三独立进程配对（10/10 胜 H1）

- **证据**：[evidence_h2_pure_hip/h2_3win_summary.json](evidence_h2_pure_hip/h2_3win_summary.json) · 源码入口：[opt_engine/hip_direct_backend.py](../opt_engine/hip_direct_backend.py)（`generate_hip_mmac_h2_source`）· 可组合原语：[opt_engine/hip_primitives.cuh](../opt_engine/hip_primitives.cuh)。
- **门禁**：14/14 正确性全过（含 `K=270/530`、奇 `M/N` 与输入不变性）、A/A 噪声 `max aa_d = 0.00237`、3 独立进程配对 10/10 全胜 H1：

| 分档 | 形状 ID `(M×K×N)` | H1 (µs) | **H2 (µs)** | `torch.mm` (µs) | **H1 / H2（3 窗）** | **PyTorch / H2（3 窗）** | **H2 算力** | 命中 H2 路径 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| 小 | `S1_sq (256³)` | 11.03 | **8.39** | 6.56 | **1.307–1.317×** | 0.767–0.783× | 4.0 TF | Split-K=4 (`32×64×32`) |
| 小 | `S2_narrow (64×1024×512)` | 29.84 | **9.93** | 7.16 | **3.003–3.008×** | 0.708–0.730× | 6.8 TF | Split-K=8 (`32×64×32`) |
| 中 | `M1_sq (1024³)` | 49.08 | **28.98** | 16.62 | **1.691–1.693×** | 0.572–0.577× | 74.1 TF | `64×64×64` (4 blk/CU, 64 VGPR) |
| 中 | `M2_wide (128×2048×4096)` | 85.46 | **41.50** | 21.44 | **2.058–2.062×** | 0.512–0.519× | 51.7 TF | Split-K=4 (`128×128×32`) |
| 中 | `M3_tall (4096×1024×256)` | 51.82 | **29.98** | 53.87 | **1.726–1.734×** | **1.796–1.800×** | 71.6 TF | `64×64×64` (4 blk/CU) |
| 中 | `M4_oddK (512×1040×512)` | 79.58 | **20.15** | 11.00 | **3.941–3.974×** | 0.546–0.550× | 27.1 TF | Split-K=2 + 零分支 `BK=16` 尾步 |
| 大 | `L1_sq (2048³)` | 130.91 | **110.67** | 58.86 | **1.182–1.183×** | 0.532× | **155.2 TF** | `128×128×32 REG_PF` (2 blk/CU, 0% BC) |
| 大 | `L2_wide (128×3584×18944)` | 155.80 | **147.50** | 110.58 | **1.056–1.057×** | 0.749–0.751× | **117.8 TF** | `128×128×32 REG_PF` (2 blk/CU) |
| 大 | `L3_tall (8192×1024×512)` | 84.28 | **64.23** | 38.41 | **1.312–1.314×** | 0.597–0.599× | **133.7 TF** | `128×128×32 REG_PF` (2 blk/CU) |
| 大 | `L4_large_rect (2048×4096×2048)` | 229.19 | **208.18** | 387.70 | **1.100–1.101×** | **1.861–1.864×** | **165.1 TF** | `128×128×32 REG_PF` (2 blk/CU) |

### 10.3 Agent v3 在 `2048³` 强基线上实现首次正收益晋升

- **证据**：[evidence_v3_pilot2_2048/run_summary.json](evidence_v3_pilot2_2048/run_summary.json) · [自主演化冠军 N1](evidence_v3_pilot2_2048/N1_kernel.hip)。
- **升级效果对比（同基线 `mmac_2048_base.hip` ~131 µs，4 沙盒预算）**：
  - **Agent v2（此前）**：0/6 与 0/4 通过数值检查，安全回退 `N0`（0 正收益）；
  - **Agent v3（引入 `hip_primitives.cuh` + `blocks_per_cu`/交错 ISA 审计 + `16×16` 坐标/Tail-K 探针 + 首代单机制补丁护栏）**：
    - **Gen 1 (`N1`) 一次编译通过、一次验对通过（`max_abs_err = 9.77e-4`）**：自主用局部 `edits` 补丁替换 `C_epi` 为 `hlk_gfx936::warp_shuffle_store_c_fp16`，端到端 **`131.11 → 120.34 µs`（131.0 → 142.8 TF，+8.95%）**，三联 PMC 验证 **LDS Bank Conflict `13.80% → 3.11%`**、`ALU% 37.55% → 43.05%`、`kernel_us 128 → 117 µs`、`VGPR 124 → 120`、`scratch = 0 B`；
    - **Gen 2 (`N2–N4`)**：沙箱 `tail_k16_probe` 精准定位出预取双倍累加根因（`tail_k16_probe = 2.0000`），受 4 轮预算限制未及第 4 次修复，门禁安全晋升已验证冠军 `N1`（8 请求、0 异常；终验第 2–3 窗出现瞬时波动 `mixed`，首窗 clean `gain` `131.07 → 119.96 µs`）。





> **范围声明（2026-12-18 重审）**：本目录中的 `HIP-Direct`、Hybrid、H2 和自由 HIP 源码属于第五周的扩展研究，用于观察绕过 TileLang 编译器后的上限与硬件反例。它们不替代 `kernels/hcu` 的 TileLang/HCU 主线，不与主线候选混合排名，也不自动进入毕设正式版本。主线验收只看任务单规定的后端、形状、正确性和完整调用协议。