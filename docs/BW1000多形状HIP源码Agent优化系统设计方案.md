# BW1000 多形状原生 HIP 源码 Agent 优化系统设计方案（HIP-Forge）

## 1. 问题定位与 `2b1d4ef`（93/100）基线承接

本方案以毕设主线在 2026-12-15 完成冻结的六窗同卡验收版本（代码提交 `d484825`，结论登记 `2b1d4ef`，本地归档 `acceptance-evidence.tar.gz`）为锚点。该版本在 BW1000_H 6 号卡（`PCI 0000:bf:00.0`）上完成了 10 算子 × 10 形状（100 项）的严格六窗全量验收，达标率为 **93/100**（对 PyTorch 中位数几何平均 `4.681×`），并验证了两大关键事实：

1. **TileLang 前端适合生成高正确率 `G0`**：冻结 `G0` 在 100 项任务上的编译与数值稳定性高，能够守住复杂的 FP16 中间舍入（`matmul_bias_silu_v1` 的 C/D 双次舍入、`residual_rmsnorm_v1` 的 U 舍入）与奇质数边界契约。
2. **在 TileLang Python 层继续多轮 Agent 优化很快触顶**：93 项达标中 `38` 项沿用 `G0`、`59` 项来自预置模板菜单、仅 `3` 项来自模型核体改写；6 个硬未达标项全部集中在矩阵与融合矩阵（`M03/M04/L01/L02/L04`），且 `2b1d4ef` 交付模块采用精确元组字典查表（`if dims == (257, 1025, 513):`），缺乏面向未见形状（Holdout/Transfer）的泛化能力。

因此，本系统保留 `2b1d4ef` 冻结 `G0` 生成与可信 `runner.evaluate` / `runner.compare` 评测底座，**将优化对象从 TileLang Python 源码下沉为 `G0` 编译后的原生 HIP 源码（`.hip`）**，并以 **多形状算子优化（Multi-Shape Regime Optimization）** 为核心特色。

---

## 2. 文献融合与面向 BW1000（`gfx936`）的架构设计

本系统综合吸收 2024–2026 年顶会及前沿算子优化框架的成熟机制，并严格消除 CUDA（`nvcc`/`ncu`/Warp32/`wmma`）与 AMD CDNA（`gfx90a`/`gfx942` 的 `v_mfma` + 独立 AGPR）的跨平台混淆：

| 借鉴工作 | 吸收的核心思想 | 针对 BW1000（`gfx936`, DTK 25.04.2）的改造 |
|---|---|---|
| **KernelBench** (ICML 2025) / **Contract_Verifier** | 严格正确性优先与防作弊验证 | 零侵入对接既有 `HCU_DEVICE_PACKAGE` 与 `runner.evaluate` 22–36 项数值/生命周期检查 |
| **Ansor / Welder** (OSDI) | 硬件层次对齐分块与形状空间划分 | 按 BW1000 80 CU / Wave64 / 64 KiB LDS / 对齐余数构建多形状几何族（Regimes） |
| **CudaForge** (2025) | 轻量 `Judge + Coder`、精选关键指标而非倾倒日志 | 以 **静态 `gfx936` ISA 资源账本 + `hipprof` 三路 PMC 父子差分** 替代缺失的 `ncu` |
| **EGG** (2026) | 角色上下文隔离，防止报错日志污染主优化对话 | 改为**按需唤醒 `Debugger`**（无错零成本；出错独立短上下文最多修 2 次，修完归档不污染主线） |
| **QiMeng 启蒙** (NeurIPS/ICLR/AAAI) | 宏思微编（Macro-Thinking, Micro-Coding） | `Judge` 只开具单轴 `gfx936` 微架构处方 JSON，`Coder` 按处方编写宏参数化 `.hip` |
| **AgentCompile / GEAK v4** | 确定性控制平面 + 编译期事实门控 | Gate 0 拦截 Warp32/CUDA/CDNA 幻觉与 ABI 破坏；Gate 1 审计 VGPR/Scratch Spill 溢出 |

### 系统总体架构图

```mermaid
graph TD
    subgraph "1. 冻结 G0 锚定层 (保留 2b1d4ef)"
        A[acceptance-evidence.tar.gz 冻结 G0] --> B[optimization/hip_seed_extractor.py]
        B --> C[MultiShapePortfolio 初始组合 + ABIContract]
    end

    subgraph "2. 轻量按需三角色 Agent (agent/hip_roles.py & hip_campaign.py)"
        C --> D[MultiShapeJudgeAgent<br/>多形状计分板 + ISA + PMC 差分]
        D -->|RegimePrescription JSON| E[HIPMicroCoderAgent<br/>宏参数化 regime.hip + launch_spec]
        E --> F[Gate 0: hip_verifier.py<br/>ABI/gfx936方言/多形状发射预检]
        F -->|失败| DBG[HIPContractDebuggerAgent<br/>独立短上下文, 最多修2次]
        DBG -->|修复后重验| F
    end

    subgraph "3. BW1000 gfx936 确定性编译与可信评测闭环"
        F -->|通过| G[Gate 1: hip_compiler.py + hip_isa_pmc.py<br/>hipcc --genco + -S ISA审计 -> HCU_DEVICE_PACKAGE]
        G -->|编译失败| DBG
        G -->|通过| H[Gate 2: runner.evaluate<br/>全形状 22-36 项数值/尾块/舍入/生命周期]
        H -->|数值失败| DBG
        H -->|通过| I[Gate 3: runner.compare + hipprof Triple-PMC<br/>同卡 2 A/A + 3 A/B + 父子差分]
        I --> J[hip_multishape_gate.py<br/>promote_regime / split_candidate / reject]
        J -->|更新组合或记录差分| D
        J -->|落盘| K[CandidateStore 源码包 + analysis/hip_multishape_audit.py]
    end
```

---

## 3. 核心工程机制

### 3.1 多形状宏参数化 ABI 契约（100% 兼容 `_hip_launch` 与未见形状泛化）

仓库既有高速启动器 `runner/device_package.py`（`LaunchGraph`）与 `runner/native/hip_launch.cpp`（`_hip_launch`）在发射时**仅打包张量设备指针 `tensor.data_ptr()`**，不传递运行时整型维度标量。因此本系统采用 **编译期形状宏注入 + 符号化发射配置**：

- 每个形状族对应一份宏参数化 `.hip` 文件（如 `kernels/tall_long_k.hip`），通过只读头文件 `include/hip_shape_abi.h` 与编译期宏 `-DHIP_DIM_M=... -DHIP_DIM_N=... -DHIP_DIM_K=...`（以及 `HIP_NUMEL`）获取维度常量。
- 配套的 `HIPLaunchSpec` 用 AST 白名单安全表达式描述发射几何（如 `grid_expr = ["ceildiv(N, 64)", "ceildiv(M, 32)", 1]`、`block = [128, 1, 1]`），自动适配族内全部已知形状及未见留出形状（`paired_agent_holdout_v1.json` 等）。
- 合成的 `CandidateStore` 源码包严格仅包含 `.py`（`generated.py`、`g0_fallback.py`、`hip_portfolio_config.py`）、`.h`（`include/hip_shape_abi.h`）和 `.hip`（`kernels/<regime_id>.hip`），**零修改**复用 `optimization/candidates.py` 与 `runner/device_package.py`。

### 3.2 四道确定性门禁（杜绝修改 HIP 后破坏正确性检验）

1. **Gate 0（`optimization/hip_verifier.py`）**：CPU 毫秒级拦截 `extern "C"` 签名/参数数量不匹配、非法标量参数、写只读 `const` 输入指针、CUDA 残留（`wmma`、`cp.async`、`__shfl_*_sync`、`0xffffffff`）、Wave32 半波归约漏 `offset=32`、AMD CDNA `__builtin_amdgcn_mfma_*`、多形状族内硬编码单形状尺寸以及非法 `grid/block/LDS` 配置。
2. **Gate 1（`optimization/hip_compiler.py` & `optimization/hip_isa_pmc.py`）**：调用 DTK `hipcc --genco -O3 --offload-arch=gfx936` 编译各形状 `.hsaco` 并经 `checked_graph` 校验，未触及形状族直接复用冻结 `G0` 设备图；同时运行 `hipcc -S` 提取 `gfx936` 8 项静态 ISA 事实（VGPR/SGPR/`AGPR=0`/Scratch Spill 溢出/理论 Waves-per-CU 阶梯/`dwordx4` 向量化率/`v_mmac` 数/`s_barrier` 密度）。
3. **Gate 2（原生 `runner.evaluate`）**：将完整多形状 `HCU_DEVICE_PACKAGE` 送入 `runner.evaluate --scope all`，执行全部 22–36 项数值与生命周期校验。
4. **Gate 3（`optimization/hip_multishape_gate.py`）**：基于 `2 A/A + 3 A/B`（`IQR <= 10%`，`1 + max(3%, 3d)`）执行多形状零回退晋升；当同族内出现“大形状获益、小形状退化”的结构冲突时，返回 `split_candidate` 与合法的单调几何分裂阈值（严禁单点相等匹配）。

---

## 4. 毕设消融实验矩阵与实机运行入口

系统原生支持 4 组同预算消融臂（由 `analysis/hip_multishape_audit.py` 做 fail-closed 防泄露审计）：

- `full_isa_pmc`（完整版）：多形状计分板 + `gfx936` 静态 ISA + `hipprof` 三路 PMC 差分 + 按需隔离 `Debugger`；
- `wall_only`：仅可见多形状 wall 时延与加速比，剥离所有 ISA 与 PMC 字段；
- `blind_hip`：仅可见已尝试原语与编译/正确性状态，剥离所有性能/硬件观测；
- `single_agent`：单滚动上下文对照（合并诊断、编码与报错），验证角色上下文隔离的净收益。

### CLI 常用入口

```bash
# 1. 查看某算子的 BW1000 多形状几何族划分与 2b1d4ef 冻结 G0 锚点
python -m agent.hip_campaign inspect-regimes --task matmul_bias_silu_v1

# 2. 提取 2b1d4ef 冻结 G0 组合（在 BW1000 服务器加 --live-compile 同时导出各形状 .hip 与 .hsaco）
python -m agent.hip_campaign extract-seeds --task matmul_bias_silu_v1 --out temp/hip_seeds

# 3. 离线运行 Gate 0 静态 gfx936 方言、ABI 与多形状发射预检
python -m agent.hip_campaign preflight --task matmul_bias_silu_v1 --regime tall_long_k \
  --hip-file path/to/kernel.hip --launch-json path/to/launch.json

# 4. 启动多形状 HIP 优化与独立审计（BW1000 实机仅允许 4-7 号卡，严禁 0-3 号卡）
python -m agent.hip_campaign run --task matmul_bias_silu_v1 --arm full_isa_pmc --rounds 2 --card 6 --model-url http://127.0.0.1:8003/v1 --out temp/hip_run_01
python -m analysis.hip_multishape_audit temp/hip_run_01 --output temp/hip_run_01/audit.json
```

---

## 5. BW1000 实机闭环验证与首轮三算子 Pilot 结果（2026-12-22）

### 5.1 实机部署与硬件安全边界

- **隔离部署目录**：`dcu-hlk:/home/ubuntu/tmp/hip-multishape-agent-20261222/`（完全隔离，未覆盖或修改正式目录 `/srv/shaowenjie-storage/hlk`）。
- **物理卡硬约束**：在 `optimization/hip_live_runner.py` 中以代码级 `PermissionError` 严禁访问部署了 `Qwen3.8-Flash-Next` 的 **0–3 号卡**（`0000:05:00.0`、`0000:2b:00.0`、`0000:14:00.0`、`0000:1c:00.0`），仅允许从 **4–7 号卡**准入空闲设备。实测前八卡扫描确认 4–7 号卡均 `0%` 负载、`63.97 GiB` 空闲显存。
- **推理服务与 Schema 兼容性**：`agent/hip_roles.py` 全部 6 个 JSON Schema 通过 `validate_xgrammar_json_schema` 校验，在 `Qwen3.8-Flash-Next`（`http://127.0.0.1:8003/v1`）结构化输出实测一次通过。
- **验收声明**：本批三算子 Pilot 均为开发验证证据（`formal_performance_eligible=false`），所有同卡 `2 A/A + 3 A/B` 配对收益均分别注明 `vs 2b1d4ef G0` 与 `vs PyTorch` 两个分母，不混用口径。

### 5.2 三算子实机 Pilot 汇总（`--arm full_isa_pmc --rounds 2 --max-repairs 2`）

| 算子任务 (`task_key`) | 绑定物理卡 (`runtime / PCI`) | 总请求 / Token | Round 1 结局 | Round 2 结局 | 晋升形状族 | 审计结果 (`hip_multishape_audit`) |
|---|---|---|---|---|---|---|
| `reduce_sum_v1` | Card 6 (`0000:bf:00.0`) | 7 次 / 31,165 | `wide_aligned` (`vec128_uint4_main_scalar_tail`) **晋升**（隔离 Debugger 修复 2 次，保守几何平均 `1.579x vs G0`） | `wide_aligned` (`multi_row_wave_group`) **晋升**（隔离 Debugger 修复 1 次，叠加 `1.018x`） | `wide_aligned` (`M02, L01, L02, L04`) | **PASS**（7/7 回执校验，0 泄露，2/2 留出泛化） |
| `layernorm_compat_v1` | Card 6 (`0000:bf:00.0`) | 8 次 / 57,281 | `wide_aligned` (`vec128_uint4_main_scalar_tail`) 在 `gate1_compile` 安全拦截（修复 2 次） | `wide_aligned` (`vec128_uint4_main_scalar_tail`) 通过编译并在 `gate2_correctness` 安全拦截（修复 2 次） | 无（保留 `G0`） | **PASS**（8/8 回执校验，0 泄露） |
| `matmul_bias_silu_v1` | Card 5 (`0000:b8:00.0`) | 8 次 / 54,578 | `tall_long_k` (`mmac_f16_in_f32_acc_dual_round_epilogue`) 在 `gate1_compile` 安全拦截（修复 2 次） | `wide_long_k` (`l2_tile_swizzle_group`) 在 `gate0_preflight` 安全拦截（修复 2 次） | 无（保留 `G0`） | **PASS**（8/8 回执校验，0 泄露） |

### 5.3 `reduce_sum_v1` 同卡十形状完整对照（Card 6 `0000:bf:00.0`）

同一物理卡（与 `2b1d4ef` 冻结验收一致的 `0000:bf:00.0`）上，Round 0 冻结 `G0` 基线与 Round 2 晋升后最终组合（`4613da10b402...`）的完整十形状 `wall_group_mean_us` 中位数对比如下：

| 形状 | 维度 (`M×N`) | 所属形状族 | 冻结 `G0` (`us` / `vs PyTorch`) | 原生 HIP 终版 (`us` / `vs PyTorch`) | `vs G0` 实测比值 | 同卡 `2 A/A + 3 A/B` 结论 |
|---|---:|---|---:|---:|---:|---|
| `S01` | `1×128` | `decode_short` (未改) | `12.385` (`0.731x`) | `12.531` (`0.726x`) | `0.988x` | 未触碰，保持 `G0` 图字节一致 |
| `S02` | `16×256` | `decode_short` (未改) | `12.149` (`0.692x`) | `12.202` (`0.687x`) | `0.996x` | 未触碰，保持 `G0` 图字节一致 |
| `M01` | `128×1024` | `balanced_aligned` (未改) | `12.214` (`0.835x`) | `12.272` (`0.838x`) | `0.995x` | 未触碰，保持 `G0` 图字节一致 |
| **`M02`** | **`256×2048`** | **`wide_aligned` (晋升)** | `12.146` (`1.043x`) | **`4.316` (`2.943x`)** | **`2.814x`** | **R1 `2.875x` × R2 `1.000x`，大幅突破 `1.5x`** |
| `M03` | `1024×256` | `tall_narrow` (未改) | `12.205` (`1.286x`) | `12.364` (`1.274x`) | `0.987x` | 未触碰，保持 `G0` 图字节一致 |
| `M04` | `257×1003` | `irregular_row_tail` (未改) | `12.209` (`0.981x`) | `12.237` (`0.977x`) | `0.998x` | 未触碰，保持 `G0` 图字节一致 |
| **`L01`** | **`512×4096`** | **`wide_aligned` (晋升)** | `12.310` (`1.442x`) | **`5.387` (`3.284x`)** | **`2.285x`** | **R1 `2.157x` × R2 `1.058x`，大幅突破 `1.5x`** |
| **`L02`** | **`2048×4096`** | **`wide_aligned` (晋升)** | `15.743` (`1.747x`) | **`15.802` (`1.741x`)** | `0.996x` | **零退化（保持 `1.74x vs PyTorch`）** |
| `L03` | `4096×1024` | `tall_narrow` (未改) | `15.278` (`1.326x`) | `15.312` (`1.326x`) | `0.998x` | 未触碰，保持 `G0` 图字节一致 |
| **`L04`** | **`2048×8192`** | **`wide_aligned` (晋升)** | `29.238` (`1.481x`) | **`28.539` (`1.521x`)** | **`1.024x`** | **R1 `1.011x` × R2 `1.018x`，跨过 `1.5x`** |

### 5.4 首轮实机发现与下一步优化方向

1. **多形状原生 HIP 路由的有效性已获实机证实**：在 `reduce_sum_v1` 上，一套宏参数化 HIP 内核（`1,782` 字节，覆盖 `M02/L01/L02/L04` 四个形状）在零退化约束下将 `M02` 与 `L01` 分别提速至冻结 `G0` 的 **`2.81x` 与 `2.29x`**（对 PyTorch 达 **`2.94x` 与 `3.28x`**），并推动 `L04` 跨过 `1.5x` 达标线；同时隔离 `Debugger` 在不污染主历史的前提下成功完成 3 次编译/数值修复。
2. **`hipprof --pmc` 硬件诊断已打通，复杂算子已补充 `gfx936` 微核原语头**：见下文第 6 节升级与实机复测结果。

---

## 6. 原语头升级（`gfx936` 实卡校准）、全量 ISA/PMC 恢复与四臂消融实测（2026-12-22 续）

### 6.1 根因定位与工程升级

针对第 5 节首轮 Pilot 暴露的 5 个共性瓶颈，已完成代码级修复并全部通过本地 `unittest` / `pytest` 及 BW1000 实卡验证：

1. **实卡校准的 `gfx936` 微核原语头（`HLK_HIP_SHAPE_ABI_H`）**：在 `optimization/hip_multishape.py` 中内置并经 Card 6（`0000:bf:00.0`）实测校准：
   - 多 Wave `Wave64` 块归约：`hlk_block_sum_f32` / `hlk_block_max_f32`（支持 `64–1024` 线程）；
   - 3 参数 **`__builtin_amdgcn_mmac_f32_16x16x16f16(vb, va, vc)`** 封装 `hlk_mmac_f32_16x16x16_f16`（实卡 1-hot 寄存器映射反演验证误差 **`2.38e-7`**，输出 `C[i*4+(lane>>4), lane&15]` 天然行主序合并写出，`AGPR=0`）；
   - 融合两次 FP16 舍入后处理 `hlk_dual_round_bias_silu_f16`（使用 IEEE `expf` 消除 `__expf` 边界 1-ULP 翻转）。
2. **`HIP_DIM_*` 别名支持与重定义拦截**：`shape_symbol_map` 同时接受 `M/N/K` 与 `HIP_DIM_M/HIP_DIM_N/HIP_DIM_K/HIP_NUMEL`；Gate 0 新增 `PREDEFINED_HELPER_REDEFINED` 拦截规则，防止 LLM 重复定义 `hlk_*`。
3. **Round-0 `G0` 静态 ISA 与三路 `hipprof` PMC 全量打通**：`DTKHipccBackend` 增加 `-std=c++17` 与 `tl_templates/hcu` 头路径，解锁全部算子的 `G0` 静态 `gfx936` 反汇编（VGPR/SGPR/LDS/`dwordx4_ratio`）；修复 `pmc_worker` 目录清理与 `--pmc --pmc-read` / `--pmc --pmc-write` 组合参数，打通 L2 读/写流量及放大率采集。
4. **模型截断容错与同卡四臂消融 CLI**：在 `agent/hip_campaign.py` 新增 `ablate` 子命令（支持断点续跑、共享 `shared-round-0` 与 `--max-tokens 12288`），并在 `analysis/hip_multishape_audit.py` 新增 `summarize_ablation_suite` / `render_ablation_markdown` 自动输出分母分离的论文消融表。

### 6.2 `layernorm_compat_v1` v2 实机突破（Card 6 `0000:bf:00.0`，`full_isa_pmc`）

在补齐 `hlk_block_sum_f32`、`HIP_DIM_*` 别名与全量 ISA/PMC 反馈后，仅用 **5 次 LLM 请求 / 37,114 tokens**（隔离 Debugger 仅 1 次，Round 2 一次通过！），两轮连续晋升两个形状族，十形状中达标（`>= 1.5x vs PyTorch`）数由 **`1/10` 跃升至 `7/10`**：

- **Round 1（`wide_aligned`，`vec128_uint4_main_scalar_tail`，修复 1 次）**：`dwordx4_ratio` 提升 `+0.4286`（至 `100%`），`kernel_time` 下降 `-219 us`，`2 A/A + 3 A/B` 保守几何平均 **`22.266x vs G0`**。
- **Round 2（`tall_narrow`，`multi_row_wave_group`，0 次修复）**：`l1_stall_pct` 下降 `-16.677%`，`kernel_time` 下降 `-53 us`，`2 A/A + 3 A/B` 保守几何平均 **`13.848x vs G0`**。

| 形状 | 维度 (`M×N`) | 形状族 | 冻结 `G0` (`us` / `vs PyTorch`) | 原生 HIP v2 终版 (`us` / `vs PyTorch`) | `vs G0` 实测比值 |
|---|---:|---|---:|---:|---:|
| `S01` | `1×128` | `decode_short` (未改) | `12.894` (`1.701x`) | `13.226` (`1.690x`) | `0.975x` |
| `S02` | `16×256` | `decode_short` (未改) | `28.527` (`0.774x`) | `28.480` (`0.790x`) | `1.002x` |
| `M01` | `128×1024` | `balanced_aligned` (未改) | `108.771` (`0.236x`) | `108.909` (`0.235x`) | `0.999x` |
| **`M02`** | **`256×2048`** | **`wide_aligned` (晋升)** | `221.194` (`0.158x`) | **`14.419` (`2.368x`)** | **`15.340x`** |
| **`M03`** | **`1024×256`** | **`tall_narrow` (晋升)** | `56.515` (`0.653x`) | **`4.488` (`8.434x`)** | **`12.592x`** |
| `M04` | `257×1003` | `irregular_row_tail` (未改) | `286.838` (`0.161x`) | `286.126` (`0.162x`) | `1.002x` |
| **`L01`** | **`512×4096`** | **`wide_aligned` (晋升)** | `515.045` (`0.137x`) | **`18.735` (`3.709x`)** | **`27.491x`** |
| **`L02`** | **`2048×4096`** | **`wide_aligned` (晋升)** | `1597.507` (`0.159x`) | **`56.892` (`4.445x`)** | **`28.080x`** |
| **`L03`** | **`4096×1024`** | **`tall_narrow` (晋升)** | `724.183` (`0.194x`) | **`47.650` (`2.912x`)** | **`15.198x`** |
| **`L04`** | **`2048×8192`** | **`wide_aligned` (晋升)** | `3208.524` (`0.144x`) | **`133.659` (`3.439x`)** | **`24.005x`** |

### 6.3 `matmul_bias_silu_v1` v2–v4 实机验证（Card 5 `0000:b8:00.0`，`full_isa_pmc`）

全部 6 族静态 `gfx936` ISA 与 5 个非跳过族三路 PMC（`l2_read_amp = 1.000–1.004`，`l2_write_amp = 1.000–1.044`）采集成功；四层门禁按设计零误晋升：

| 版本 | 请求 / Token | 编译 / 实卡评测次数 | 关键实测发现 | 审计 |
|---|---:|---:|---|---|
| v2 | 8 / 56,523 | 5 / 4 | 首次实卡编译通过手写 `hlk_mmac_f32_16x16x16_f16` 内核（`M01` `max_err=0.0`），但 `BM != waves_m * TM * 16` 漏写尾块被 Gate 2 拦截 | PASS |
| v3 | 8 / 50,589 | 6 / 4 | R1 `L03 (512×4096×4096)` **`2,097,150/2,097,152` 元素与 PyTorch 一致**（仅 2 个 `__expf` 边界翻转，已改为 IEEE `expf`）；R2 `l2_tile_swizzle_group` 完整通过 Gate 0–2 进入 Gate 3 并获 PMC 精准归因（`ZERO_MMAC_IN_MATMUL`、`l2_hit +1.30%`、`l1_stall +1.34%`），`M01=0.951x`、`L03=0.833x` 被 `reject_no_gain` 安全拒晋 | PASS |
| v4 | 8 / 53,228 | 5 / 5 | `--max-tokens 12288` + IEEE `expf` 下完成全 5 次实卡评估（`tall_long_k` 因部分 tile 越界/未写 `nonfinite_output` 被 Gate 2 安全拦截，零误晋升，保留 `G0`） | PASS |

### 6.4 `reduce_sum_v1` 同卡等预算四臂消融实测（Card 7 `0000:9e:00.0`）

| 消融臂 (`arm`) | 物理卡 PCI | 审计 | 晋升形状族 | 10 形状几何平均 (`vs G0` / `vs PT`) | 请求 (Debugger) | Tokens | 轮次门禁轨迹 |
|---|---|---|---|---:|---:|---:|---|
| `full_isa_pmc` | `0000:9e:00.0` | PASS | none (`G0`) | `1.0x` / `1.1223x` | 8 (4) | 40,143 | `gate2_correctness -> gate0_preflight` |
| `wall_only` | `0000:9e:00.0` | PASS | none (`G0`) | `1.0x` / `1.1223x` | 8 (4) | 41,639 | `gate2_correctness -> gate2_correctness` |
| `blind_hip` | `0000:9e:00.0` | PASS | none (`G0`) | `1.0x` / `1.1223x` | 8 (4) | 36,820 | `gate2_correctness -> gate2_correctness` |
| `single_agent` | `0000:9e:00.0` | PASS | none (`G0`) | `1.0x` / `1.1223x` | 2 (0) | 20,672 | `gate0_preflight -> gate0_preflight` |

**消融实测观察**：`single_agent`（无隔离 Debugger）两轮全部止步于 `gate0_preflight`（0 次编译/上卡），而三角色分离的三个实验臂（`full_isa_pmc`、`wall_only`、`blind_hip`）均成功穿透至真实 GPU 数值校验（`eval-*`）；三臂在 `L04 (2048×8192)` 上均出现仅 `1.526e-5` 的 FP32 累加次序微小误差（严于 `1e-5` 容差），被 Gate 2 一致拦截。后续需在 `ablation` 阶段结合更高轮次预算（如 4–6 轮）及 FP64/Kahan 归约或已校准 `mmac` 骨架代码模板，形成跨多算子、多种子的统计显著消融曲线。

---

## 7. `gfx936` 参数化微核模板库（`v2`/`v2.1`）与四算子全量实卡突破（2026-12-23）

### 7.1 核心工程升级

在保留第 1–6 节多形状几何分区（零 `==` 形状特判）、四层门禁与三角色隔离的前提下，新增参数化微核模板库与端到端实卡评估闭环（均绑定 `BW1000_H`, `gfx936:sramecc+:xnack-`, `80` CUs, `wave=64`，严格避开 `0–3` 号卡 Qwen3.8 与并行任务占用的 `6` 号卡）：

1. **新增实卡校准原语（`optimization/hip_multishape.py`）**：`hlk_mmac_f32_16x16x8_f32`（3 参数 `__builtin_amdgcn_mmac_f32_16x16x8f32(vb, va, vc)`，与 `f16_mmac` 共享相同 lane 映射）、`hlk_is_aligned16`、`hlk_kahan_add_f32`、`hlk_wave64_sum_f64`、`hlk_block_sum_f64`。
2. **ISA 静态诊断增强（`optimization/hip_isa_pmc.py`）**：拆分 `v_mmac_f16_count` / `v_mmac_f32_count`，新增 `lds_read_mix` / `lds_read_vec_ratio`、`global_store_dwordx4_ratio`、`sfu_op_count` 与 `SCALARIZED_LDS_READ` / `UNVECTORIZED_GLOBAL_STORE` 规则。
3. **动态发射地板判定（`optimization/hip_live_runner.py`）**：`should_skip_regime` 在已测得 `G0` 耗时高于原生发射地板（`6.0 us`）时自动放行小形状优化（实测 TileLang `G0` 在 `S01/S02` 存在 `~12–28.5 us` 地板，原生 HIP 可压至 `4.2–4.4 us`）。
4. **参数化微核模板库（`optimization/hip_gfx936_library.py`）与端到端脚本（`scripts/hip_deep_optimize.py`）**：
   - `make_reduce_sum_hip`：`fp32`/`kahan_f32`/`fp64`、`uint4`/`half2` 逐行对齐保护、多行 Wave64（`lds=0`）；
   - `make_layernorm_hip`：`half_regs`/`lds`/`two_pass` 编译期定长寄存器缓存；
   - `make_mmac_gemm_v2_hip`：消除 v1 四大瓶颈——① 外积前将 `va[TM]`/`vb[TN]` 一次提至寄存器；② `transposed_vec4`（`f16_mmac`, 4×4 寄存器位转置 + `ds_write_b64` + `pad=4` 无 bank 冲突 `ds_read_b64`）、`transposed_vec2`（`f32_mmac`, `pad=2`）与 `row_major`（`ds_write_b128`, `pad=8`）；③ `reg_prefetch` 单份 LDS 寄存器预取（重叠全局访存与 `v_mmac`）；④ 解耦 `full_mn` 与 `% 8` 对齐并为奇数尾形状（`M04: 257×1025×513`）启用无分支内部寄存器预取；
   - `scripts/hip_deep_optimize.py`：集成 `torch.cuda.Event` top-5 复测竞速、`top-k` 回退确认、官方 `runner.evaluate`、同卡 `2 A/A + 3 A/B` `runner.compare`、三路 `hipprof` PMC 及零调参 `configs/paired_agent_holdout_v1.json` 评测。

### 7.2 四大核心算子 40 形状实卡总表（均 `formal_performance_eligible=false`）

> 以下三套分母严格分离：**`vs G0`** 与 **`vs PyTorch FP32 ref`** 均来自同卡官方 `runner.evaluate` 完整调用墙钟（`2 A/A + 3 A/B` 全族 `kept=True`）；**`FP16 Lib`** 仅作 `sweep_summary` 的 `CUDA Event` 诊断参照，不混入达标统计。

| 算子 | 物理卡 / PCI | `>=1.5x vs PT`（`G0 → Opt`） | 10 形状几何平均 `vs G0` | 10 形状几何平均 `vs PT`（`G0 → Opt`） | 零调参未见 Holdout（`H01` / `H02`） | 本地证据目录 |
|---|---|---:|---:|---:|---|---|
| **`layernorm_compat_v1`** | Card 4 / `0000:86:00.0` | `1/10 → 10/10` | **`24.8616x`** | `0.2734x → 6.7097x` | `8.365x PT (35.71x G0)` / `7.901x PT (54.81x G0)` | `results/hip_deep_opt_20261223/layernorm_compat_v1/` |
| **`reduce_sum_v1`** | Card 7 / `0000:9e:00.0` | `1/10 → 10/10` | **`2.1015x`** | `1.1194x → 2.3319x` | `3.341x PT (2.315x G0)` / `2.826x PT (1.646x G0)` | `results/hip_deep_opt_20261223/reduce_sum_v1_polish/` |
| **`matmul_v1` (v2.1)** | Card 5 / `0000:b8:00.0` | `1/10 → 10/10` | **`4.8256x`** | `0.5210x → 2.5030x` | `2.358x PT (2.941x G0)` / `2.601x PT (8.290x G0)` | `results/hip_deep_opt_20261223/matmul_v1_v21/` |
| **`matmul_bias_silu_v1` (v2.1)** | Card 7 / `0000:9e:00.0` | `3/10 → 8/10` | **`3.7165x`** | `0.7114x → 2.6593x` | （holdout 未定义该任务） | `results/hip_deep_opt_20261223/matmul_bias_silu_v1_v21/` |

**跨算子总达标：`6/40 → 38/40`（95%，其中 3 个算子 `10/10` 满贯）**；所有 22/22 形状族通过同卡 `2 A/A + 3 A/B` 保守确认。

### 7.3 关键硬件发现与科学边界

1. **`layernorm_compat_v1` 三路 `hipprof` 反转现象**：全 5 族获胜核均为 `lds=0` + `threads_per_row=64` + `rows_per_block=4/8` + `half_regs` 单遍寄存器缓存。核耗时骤降 **`-10 ~ -283 us`**（`M04` 达 `54.52x vs G0`、`L01` 达 `62.80x vs G0`），而 `l2_hit_pct` 同步下降 **`-45.9% ~ -80.9%`**（`M03` `l1_stall_pct -15.222%`）——直接证实 `G0` 的高 L2 命中率源自多遍重复读取同一行输入的伪命中开销，单遍寄存器缓存消除重复流量后仅剩冷缺失 DRAM 流式访问。
2. **`reduce_sum_v1` 严格精度闭环**：全 5 族获胜核均为 `kahan_f32` + `lds=0` + `rows_per_block=2/4/8`（`M01: 12.236 → 4.298 us = 2.847x vs G0 / 2.358x vs PT`），一次通过 `L04 (2048×8192)` 严格 `1e-5` 容差与抵消探针。
3. **`matmul_v1` 全族 `reg_prefetch` + `TM=1/TN=1` 突破**：
   - `matmul_v1` v2 → v2.1 全 6 族获胜核全部采用 `pipeline='reg_prefetch'`；关键大形状 `L03 (512×4096×4096)` **`8,868.832 → 163.080 us`（`54.383x vs G0` / `3.639x vs PT`）**、`L04 (4096×512×4096)` **`2,678.764 → 252.479 us`（`10.610x vs G0` / `2.121x vs PT`）**、`L02` **`348.322 → 36.069 us`（`9.657x vs G0` / `2.369x vs PT`）**。
   - 奇数尾形状 **`M04 (257×1025×513)`** 通过 `w=4×4`（`1024` 线程、`TM=1, TN=1`、极低 VGPR）+ 非对齐内部 `reg_prefetch`，在 Card 4 独立探针中 **`36.47 us` 击败 `FP16 torch.mm` `42.57 us`（`1.17x vs Lib`）**，并在 Card 5 官方评测中 **`68.219 → 27.532 us`（`2.478x vs G0` / `1.672x vs PT`）**。
4. **`matmul_bias_silu_v1` 自动混合精度路由（零形状 `==` 特判）**：
   - 在严格双 FP16 舍入探针（`uniform-s2026`、`uniform-s59007`、`uniform-s59007-negA`、`dual_round_witness`）下，`wide_long_k`（`M01`）全部 39 个 `f16_mmac` 候选在 `uniform-s59007-negA` 均出现 `bad=1, max_err=0.0195312`（精准复现历史 `D05-affine-rounding-s59007` 见证 `0.01953125`）；`large_square`、`medium_cu_fill`、`tall_long_k` 全部 39 个 `f16_mmac` 候选在 `uniform-s2026` 分别出现 `2/1/4` 个双舍入越界元素。
   - 系统自动将上述 4 族回退至精确 `FP16→FP32` 的 `v_mmac_16x16x8_f32`（`transposed_vec2 + reg_prefetch + BK=32 + w=4×4`），同时在 0 误差的 `small_decode`（`S01=8.555x PT`, `S02=6.344x PT`）与 `irregular_tail`（`M04=29.338 us = 10.291x G0 / 2.602x PT`）保留高速 `f16_mmac`，将达标数从 `3/10` 推至 **`8/10`**（`L03=533.293 us = 7.318x G0 / 1.346x PT`，`L04=677.581 us = 5.783x G0 / 0.970x PT`，如实反映 `v_mmac_16x16x8_f32` 相对 `f16_mmac` 的吞吐与双舍入精度帕累托前沿）。

---

## 8. 10 算子 100 形状全量验证与 `HIP-Forge v3` 骨架引导三角色 `Qwen3.8` 消融（2026-12-23 晚）

### 8.1 新增模块与工程隔离

在不触碰并行会话未提交文件（`agent/hip_campaign.py`、`agent/hip_roles.py`、`agent/model_backends.py`、`analysis/hip_multishape_audit.py`、`.agents/memory/codex-handoff.md` 等）的前提下，补齐完整系统闭环：

1. **10 算子 `gfx936` 参数化模板库与骨架注册表**（`optimization/hip_gfx936_library.py`、`scripts/hip_deep_optimize.py`）：补齐 `add_relu_fp16_v1`（`atol=0/rtol=0` 比特精确）、`silu_fp16_dev_v1`、`swiglu_fp16_v1`（扁平 `HIP_NUMEL` `uint4`）、升级版 `softmax_v1`（`uint4` + 防溢出 `STORE_EXPS`）、`rmsnorm_v1`、`residual_rmsnorm_v1`（严格中间 FP16 `U=half(x+res)` 舍入），新增 `SKELETON_CATALOG` / `describe_skeleton_for_task` / `instantiate_skeleton`，并使用符号化 `grid_expr` 规避 Gate 0 单形状常量误判。
2. **骨架引导三角色 Agent 与独立故障关闭审计器**（`agent/hip_skeleton_agent.py`、`analysis/hip_skeleton_audit.py`、`tests/test_hip_skeleton_agent.py`）：内置 4 套自包含严格 `xgrammar` JSON Schema（支持 `instantiate_skeleton` 与自由 `custom_hip_patch` 双动作）、防重复 `already_tried_knobs`（三角色与 `single_agent` 公平对称）、隔离 `Debugger`、SHA-256 收据与防泄漏校验（含模拟 4 臂消融与篡改检测单元测试）。
3. **存储与设备隔离**：因根盘 `/dev/vda2` 达 100% 满载，新建独立 `4.9 TB` 工作区 `/srv/hlk-learning/hip-multishape-v3-20261223/overlay/` 承接全部新增运行与收据（未删改任何他人/历史目录），实卡严格避开 `0–3` 号卡 Qwen3.8 与并行任务占用的 `4/6` 号卡，仅使用 `Card 5` 与 `Card 7`。

### 8.2 10 算子 × 10 形状 = 100 形状实卡总表（均 `formal_performance_eligible=false`）

> 所有结果来自同卡官方 `runner.evaluate` 完整调用墙钟及 `2 A/A + 3 A/B` 保守确认（**47/48** 晋升族 `kept=True`，仅 `softmax_v1/wide_aligned` 诚实保留更快的 `G0`），零 `==` 形状特判。

| # | 算子 | 物理卡 | `>=1.5x vs PT`（`G0 → Opt`） | 10 形状几何平均 `vs G0` | 10 形状几何平均 `vs PT`（`G0 → Opt`） | 零调参 Holdout（`H01` / `H02`） | 证据目录 |
|---:|---|---|---:|---:|---:|---|---|
| 1 | `add_relu_fp16_v1` | Card 5 | `10/10 → 10/10` | **`2.5068x`** | `2.0713x → 5.1578x` | — | `results/hip_deep_opt_10op_20261223/add_relu_fp16_v1/` |
| 2 | `silu_fp16_dev_v1` | Card 5 | `5/10 → 10/10` | **`2.3195x`** | `1.7439x → 4.0282x` | — | `results/hip_deep_opt_10op_20261223/silu_fp16_dev_v1/` |
| 3 | `swiglu_fp16_v1` | Card 5 | `10/10 → 10/10` | **`2.1727x`** | `2.2327x → 4.8822x` | — | `results/hip_deep_opt_10op_20261223/swiglu_fp16_v1/` |
| 4 | `reduce_sum_v1` | Card 7 | `1/10 → 10/10` | **`2.1015x`** | `1.1194x → 2.3319x` | `3.341x PT / 2.315x G0`；`2.826x PT / 1.646x G0` | `results/hip_deep_opt_20261223/reduce_sum_v1_polish/` |
| 5 | `softmax_v1` | Card 5 | `8/10 → 10/10` | **`1.4942x`** | `2.4474x → 3.6730x` | — | `results/hip_deep_opt_10op_20261223/softmax_v1/` |
| 6 | `rmsnorm_v1` | Card 5 | `10/10 → 10/10` | **`2.6576x`** | `4.1658x → 11.0611x` | — | `results/hip_deep_opt_10op_20261223/rmsnorm_v1/` |
| 7 | `layernorm_compat_v1` | Card 4 | `1/10 → 10/10` | **`24.8616x`** | `0.2734x → 6.7097x` | `8.365x PT / 35.714x G0`；`7.901x PT / 54.814x G0` | `results/hip_deep_opt_20261223/layernorm_compat_v1/` |
| 8 | `residual_rmsnorm_v1` | Card 5 | `10/10 → 10/10` | **`2.0497x`** | `6.0694x → 12.3569x` | — | `results/hip_deep_opt_10op_20261223/residual_rmsnorm_v1/` |
| 9 | `matmul_v1` (v2.1) | Card 5 | `1/10 → 10/10` | **`4.8256x`** | `0.5210x → 2.5030x` | `2.358x PT / 2.941x G0`；`2.601x PT / 8.290x G0` | `results/hip_deep_opt_20261223/matmul_v1_v21/` |
| 10 | `matmul_bias_silu_v1` (v2.1) | Card 7 | `3/10 → 8/10` | **`3.7165x`** | `0.7114x → 2.6593x` | — | `results/hip_deep_opt_20261223/matmul_bias_silu_v1_v21/` |
| **合计** | **10 算子 / 100 形状** | — | **`59/100 → 98/100`** | — | **9/10 算子达 `10/10`** | — | — |

### 8.3 在线 `Qwen3.8-Flash-Next` 等预算骨架引导四臂消融（Card 7 `0000:9e:00.0`，4 轮 / 1 次修复）

#### `reduce_sum_v1`（共享 Round-0 `G0`；证据：`results/hip_skeleton_ablation_20261223/reduce_sum_v1/`）

| 消融臂 | 审计 | `>=1.5x vs PT` | 几何平均 `vs G0` | 几何平均 `vs PT` | 晋升形状族 | 请求 (`Debugger`) | Tokens | Gate0/1/2 失败 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`full_isa_pmc`** | **PASS** | **`1/10 → 8/10`** | **`1.7762x`** | `1.1224x → 1.9888x` | **`4/5`** | `10 (2)` | `17,074` | `2/0/0`（均修复） |
| **`wall_only`** | **PASS** | `1/10 → 7/10` | `1.6514x` | `1.1224x → 1.8484x` | `3/5` | `9 (1)` | `13,893` | `1/0/0`（已修复） |
| **`blind_hip`** | **PASS** | `1/10 → 5/10` | `1.4180x` | `1.1224x → 1.5930x` | `2/5` | `8 (0)` | `8,622` | `0/0/0` |
| `single_agent` | *(未完成)* | — | — | — | — | — | — | 两次均在 R3 `180s` HTTP 超时（R1/R2 正常） |

#### `layernorm_compat_v1`（共享 Round-0 `G0`；证据：`results/hip_skeleton_ablation_20261223/layernorm_compat_v1/ablation_audit.md`）

| 消融臂 | 审计 | `>=1.5x vs PT` | 几何平均 `vs G0` | 几何平均 `vs PT` | 晋升形状族 | 请求 (`Debugger`) | Tokens | Skel/Custom |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`blind_hip`** | **PASS** | `1/10 → 9/10` | **`14.8931x`** | `0.2779x → 4.0553x` | `4/5` | `9 (1)` | `9,267` | `5/0` |
| **`full_isa_pmc`** | **PASS** | `1/10 → 9/10` | `13.2174x` | `0.2779x → 3.5875x` | `4/5` | `10 (2)` | `17,812` | `6/0` |
| **`wall_only`** | **PASS** | `1/10 → 9/10` | `9.9025x` | `0.2779x → 2.6890x` | `4/5` | `8 (0)` | `11,432` | `4/0` |
| **`single_agent`** | **PASS** | `1/10 → 7/10` | `6.4439x` | `0.2779x → 1.7488x` | `3/5` | `4 (0)` | `10,043` | `4/0` |

**诚实消融结论**：
1. 相比第 6 节无骨架自由手写 HIP 消融（`reduce_sum_v1` 四臂均为 `0` 晋升、`1.0x vs G0`），接入 `gfx936` 参数化骨架后，**`full_isa_pmc` 在完全相同的 4 轮预算内实现 `reduce_sum_v1` `1/10 → 8/10`（`1.7762x vs G0`）与 `layernorm_compat_v1` `1/10 → 9/10`（`13.2174x vs G0`）**，且 `54/54` 次三角色 LLM 请求 **100% 零超时完成**、`0` 次编译/数值崩溃。
2. **角色分离主导收益**：在 `layernorm_compat_v1` 上全部三角色分离臂（`9/10, 9.90–14.89x vs G0`）大幅领先 `single_agent`（`7/10, 6.44x vs G0`）；因 `layernorm` 最优配置跨形状近似不变（`half_regs, tpr=64, rpb=4/8`），单种子 4 轮下 `blind_hip` 与 `full_isa_pmc` 持平（如实保留，不做选择性报道）。
3. **形状敏感算子凸显反馈价值**：在需要跨形状权衡 `accum_mode` 与 `rows_per_block` 的 `reduce_sum_v1` 上，呈现严格单调阶梯 **`full_isa_pmc (8/10, 1.78x) > wall_only (7/10, 1.65x) > blind_hip (5/10, 1.42x)`**。后续需增加多随机种子重复实验、提高 `single_agent` HTTP 超时容限并拓展至 `matmul_bias_silu_v1` 消融以建立统计显著性。

---

## 9. `HIP-Forge v3.1 / v3.2`：融合 GEMM 向量化、K-major Half-LDS / Split-K 探索与三算子 `12/12` 在线消融收口（2026-12-24）

> **口径声明**：本节全部数据均为 BW1000（Cards `5` / `7`）开发评测（`formal_performance_eligible=false`），同卡绑定物理 PCI 并通过 `2 A/A + 3 A/B` 保守确认。`Opt / G0` 与 `Opt / PyTorch FP32 ref` 分母严格分离，零 `==` 形状特判；未触碰 Cards `0–3`（`Qwen3.8-Flash-Next` 服务）与 Card `6`（并行 Codex 任务）。

### 9.1 `v3.1` 工程硬化与 `f32_mmac` `a_vec=2` 提升

1. **`optimization/hip_gfx936_library.py`**：为 `make_mmac_gemm_v2_hip` 的 `f32_mmac` 路径启用 **`a_vec=2`**（4B 合并读取 `unsigned int` → `__half22float2` → 8B `float2` `ds_write_b64`），`sA` 全局读取、LDS 写入及 `reg_a` 寄存器压力同时减半；并在 `scripts/hip_deep_optimize.py` 扩展 8 个 `f32_mmac` 瓦片配置（`64×64×64`, `64×128×32`, `128×64×32`, `128×128×32`）。
2. **`matmul_bias_silu_v1` v2.2 实测（Card 5 / `0000:b8:00.0`，归档 `results/hip_deep_opt_v22_20261224/matmul_bias_silu_v1/`）**：`>=1.5x vs PT` 维持 `3/10 → 8/10`，**10 形状几何平均从 `3.7165x` 提升至 `3.9892x vs G0`、`2.6593x → 2.8400x vs PT`**：
   - `M01 (128×2048×512)`：`30.36 us → 17.993 us`（`4.0277x vs G0` / `3.5193x vs PT`）
   - `M02 (2048×128×512)`：`21.17 us → 17.512 us`（`4.0004x vs G0` / `3.5824x vs PT`）
   - `L03 (512×4096×4096)`：`561.877 us`（`6.9452x vs G0` / `1.2739x vs PT`）；`L04 (4096×512×4096)`：`643.693 us`（`6.0882x vs G0` / `1.0234x vs PT`）
3. **`agent/hip_skeleton_agent.py`**：增加 LLM HTTP 传输容错（`timeout_s=300.0`、`max_retries=2` 指数退避 `3s/6s` 及 `retry_count`/`attempt_errors` 回执），解决此前 `reduce_sum_v1/single_agent` 在 `R3` 的 `180s` 超时中断。

### 9.2 `v3.2` BW1000 `gfx936` 峰值实测、K-major Half-LDS 原语与 Split-K 舍入反例

在隔离叠加层（`overlay_v32`，Card 5 / `0000:b8:00.0`）上实测硬件上限与融合 GEMM 瓶颈：

1. **寄存器常驻 MMAC 峰值（80 CUs，32 waves/CU）**：
   - `v_mmac_f32_16x16x8_f32`：**`109.14 TFLOP/s`**（8/16/32 waves/CU：`90.60 / 102.69 / 109.14 TFLOP/s`）
   - `v_mmac_f32_16x16x16_f16`：**`480.96 TFLOP/s`**（8/16/32 waves/CU：`445.53 / 441.32 / 480.96 TFLOP/s`）
2. **受控实验证明 `f32_mmac` 受限于 LDS 带宽与占用率而非 `v_cvt_f32_f16`**：
   - 新增 **`make_mmac_gemm_kmaj_hip`**（`optimization/hip_gfx936_library.py`）与多核 `HIPLaunchSpec.extra_calls` / `resolve_launch_calls`（`optimization/hip_multishape.py`、`optimization/hip_compiler.py`），将成对 FP16 按 **K-major (`unsigned int sA/sB[STAGES][BK/2][BM/BN]`)** 存入 LDS：**零 LDS padding、数学上零 bank 冲突（`r=0..15` 映射到连续 16 个 32-bit bank）、16B `uint4` A/B 加载、`B` 两次 16B `ds_write_b128`、LDS 容量减半**，仅在 `v_mmac_16x16x8_f32` 前于寄存器执行无损 `__half22float2` 升精度。
   - 在 `L03`/`L04` 上同构对比 **K-major `FLOAT2` LDS**（零 `v_cvt`）与 **K-major `HALF` LDS**：前者 `553.4–636.3 us`（`27.0–31.0 TFLOP/s`），后者 **`485.8–486.8 us`（`35.3 TFLOP/s`，快 `14%–28%`）**；反汇编 `kmaj_64x64x32_w2x2` 确认生成 `.vgpr_count=55`、`global_load_dwordx4` × 3、`ds_read2_b32 offset1:16` × 8、`v_mmac_16x16x8_f32` × 16。
3. **官方 `2 A/A + 3 A/B` 端到端实测（`results/hip_deep_opt_v3_kmaj_20261224/matmul_bias_silu_v1/`，`kernel_gen=v3`）**：
   - 全 6 族 `kept=True`，`L03`: `561.9 us → 507.176 us`（`7.6967x G0` / **`1.4184x PT`**）、`L04`: `643.7 us → 504.42 us`（`7.7667x G0` / **`1.3075x PT`**）、`L02`: `84.1 us → 82.431 us`（`1.8351x PT`）、`L01`: `24.4 us → 23.017 us`（`2.4854x PT`）、`S01`: `5.71 us → 5.473 us`（`8.3429x PT`）。
   - 因 `wide_long_k`/`tall_long_k` 将 `M01`/`M02` 与 `L03`/`L04` 合并计算双形状几何平均，且 `kmaj` 奇形状 `M04 (257×1025×513)` 回退到 `load_tile_masked`（`48.27 us` vs v2.2 `29.27 us`），`v3_kmaj` 整体几何平均为 `3.6361x vs G0` / `2.6138x vs PT`（`8/10`）；主汇总报告继续保留整体更高的 **v2.2 (`3.9892x vs G0` / `2.8400x vs PT`)**，并完整归档 `v3_kmaj` 以供后续混合分派。
4. **Split-K 确定性 FP32 规约的双舍入数值反例（关键科学发现）**：
   - 预实验中 `kmaj 128×128×32 w=2×2 rp split_k=3` 消除 80-CU wave 量化尾巴后可达 **`L03 = 412.6 us` (`41.64 TFLOP/s`, `1.735x PT`)**、**`L04 = 409.0 us` (`42.00 TFLOP/s`, `1.611x PT`)**（`split_k=5` 达 `412.8/413.2 us`）。
   - 然而在严格双 FP16 舍入见证下，**全部 `split_k ∈ {2,3,4,5}` 候选均发生 `1–3` 个元素的边界舍入翻转**（`M01/uniform-s59007-negA`: `bad=1, max_err=0.0195312`；`L04/uniform-s2026`: `bad=1..3, max_err=0.0625`），根因是切分 `K` 改变了 FP32 累加树顺序，在 FP16 中点处经 `bias` 放大跨过容差阈值；而 `split_k=1` 顺序累加 `k=0..K-1` **100% 通过全部见证校验**。系统因此拒绝晋升 `split_k>1`，如实将 10 算子百形状维持在 **`59/100 → 98/100`**。

### 9.3 完整三算子 × 四臂（`12/12 PASS`）在线 `Qwen3.8-Flash-Next` 等预算消融终表

在 Card 7（`0000:9e:00.0`）使用真实本地 `Qwen3.8-Flash-Next`（`http://127.0.0.1:8003/v1`）、相同 4 轮预算与相同参数化骨架完成全部 3 算子 × 4 臂（**`12/12` 均通过服务端回执审计 `PASS`**）：

**(`a`) `reduce_sum_v1`（访存/归约敏感，4/4 `PASS` — 严格单调阶梯）**

| 消融臂 | `>=1.5x vs PT` | Geomean `vs G0` | Geomean `vs PT` | 晋升族 | 请求 (`Dbg`) | Tokens | Gate0/1/2 失败 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`full_isa_pmc`** | `1/10 → 8/10` | **`1.7762x`** | `1.1224x → 1.9888x` | `4/5` | `10 (2)` | `17,074` | `2/0/0` |
| `wall_only` | `1/10 → 7/10` | `1.6514x` | `1.1224x → 1.8484x` | `3/5` | `9 (1)` | `13,893` | `1/0/0` |
| `blind_hip` | `1/10 → 5/10` | `1.4180x` | `1.1224x → 1.5930x` | `2/5` | `8 (0)` | `8,622` | `0/0/0` |
| `single_agent` (`v31`) | `1/10 → 3/10` | `1.2399x` | `1.1187x → 1.3867x` | `1/5` | `4 (0)` | `9,902` | `0/0/0` |

**(`b`) `layernorm_compat_v1`（形状相对不敏感，4/4 `PASS` — 三角色分离主导）**

| 消融臂 | `>=1.5x vs PT` | Geomean `vs G0` | Geomean `vs PT` | 晋升族 | 请求 (`Dbg`) | Tokens | Gate0/1/2 失败 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `blind_hip` | `1/10 → 9/10` | **`14.8931x`** | `0.2779x → 4.0553x` | `4/5` | `9 (1)` | `9,267` | `1/0/0` |
| `full_isa_pmc` | `1/10 → 9/10` | `13.2174x` | `0.2779x → 3.5875x` | `4/5` | `10 (2)` | `17,812` | `2/0/0` |
| `wall_only` | `1/10 → 9/10` | `9.9025x` | `0.2779x → 2.6890x` | `4/5` | `8 (0)` | `11,432` | `0/0/0` |
| `single_agent` | `1/10 → 7/10` | `6.4439x` | `0.2779x → 1.7488x` | `3/5` | `4 (0)` | `10,043` | `1/0/0` |

**(`c`) `matmul_bias_silu_v1`（计算密集 + 双舍入约束，4/4 `PASS`，归档 `results/hip_skeleton_ablation_20261224/matmul_bias_silu_v1/`）**

| 消融臂 | `>=1.5x vs PT` | Geomean `vs G0` | Geomean `vs PT` | 晋升族 | 请求 (`Dbg`) | Tokens | Gate0/1/2 失败 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`wall_only`** | `3/10 → 7/10` | **`2.5786x`** | `0.7044x → 1.8047x` | `4/6` | `11 (3)` | `18,423` | `3/0/0` |
| `full_isa_pmc` | `3/10 → 6/10` | `2.4060x` | `0.7044x → 1.6984x` | `4/6` | `9 (1)` | `20,543` | `1/0/0` |
| `blind_hip` | `3/10 → 6/10` | `1.9526x` | `0.7044x → 1.3695x` | `3/6` | `10 (2)` | `16,162` | `2/0/0` |
| `single_agent` | `3/10 → 5/10` | `1.4516x` | `0.7044x → 1.0259x` | `3/6` | `4 (0)` | `12,717` | `1/0/0` |

**跨三类算子的核心发现**：
1. **三角色协作稳定胜出**：在全部 3 类算子上，三个三角色臂均显著领先 `single_agent`（`vs G0` 高 **`1.16×–2.31×`**，达标数多 `+1` 至 `+5`）；在 `matmul_bias_silu_v1` 上，`single_agent` 的 R2 `unknown knob 'fused_epilogue'` 直接浪费 25% 预算，而三角色臂的 `Debugger` 救回了全部 `6` 次 Gate 0 失败（`full_isa_pmc` 1 次、`wall_only` 3 次、`blind_hip` 2 次）。
2. **ISA/PMC 遥测降低无效试错成本**：在 `matmul_bias_silu_v1` 上，`full_isa_pmc` 仅触发 **`1` 次** `Gate 0` 失败（R1 `static LDS 135168 B > 64 KiB` 被修复至 `13056 B` 后 R2–R4 `4/4` 零失败晋升），显著低于 `wall_only`（`3` 次）与 `blind_hip`（`2` 次）；同时如实记录单种子 4 轮下 `wall_only` 借助第 4 轮选中 `64×128×32 w=4×4` 略高于 `full_isa_pmc`（`2.5786x` vs `2.4060x`）。
3. **论文自动化报告与图件**：新增 `analysis/hip_thesis_summary.py`，直接从已归档 JSON 一键生成 `results/hip_thesis_summary_20261224/{REPORT.md, summary.json}` 及 3 张 300-DPI PNG/SVG 图件（`fig1_10op_speedups`、`fig2_100shape_heatmap`、`fig3_qwen38_ablation`）。

---

## 10. `HIP-Forge v4`：口径严格分离、全 10/10 在线 `Qwen3.8-Flash-Next` 闭环与 3 核心算子 `N=3` 四臂重复置信区间（2026-12-24）

> **口径与安全声明**：本节全部结果均为 BW1000 开发评测（`formal_performance_eligible=false`），同卡绑定物理 PCI 并通过 `2 A/A + 3 A/B` 保守确认。严格区分**在线 `Qwen3.8-Flash-Next` 多角色 Agent 收益**与**无 LLM 确定性原语枚举上限（Oracle Ceiling）**，两者分列报告、互不混标；`Opt / G0` 与 `Opt / PyTorch FP32 ref` 严格分离，零 `==` 形状特判。全程避开 Cards `0–3`（`Qwen3.8-Flash-Next` 服务），写入隔离叠加层 `/srv/hlk-learning/hip-multishape-v3-20261223/overlay/`。

### 10.1 系统升级与报告口径分离（Phase ① & ②）

1. **`analysis/hip_thesis_summary.py`（`schema_version=2`）**：将第一节固定为**在线 `Qwen3.8-Flash-Next` Agent 实测收益**，将第二节明确标为**NO-LLM Oracle Ceiling**（`59/100 → 98/100`），重绘 300-DPI 图件 `fig1_agent_vs_oracle`、`fig2_oracle_100shape_heatmap`、`fig3_qwen38_ablation`（`N>=2` 自动绘制 `±1 std` 误差棒并输出 Student-t 95% 置信区间）。
2. **`HIP-Forge v4`（`agent/hip_skeleton_agent.py`、`analysis/hip_skeleton_audit.py`、`tests/test_hip_skeleton_agent.py`）**：
   - 新增可复现采样参数 `--temperature`、`--seed`（透传至 `OpenAICompatTransport`）。
   - 新增受控动态分域 `--allow-custom-splits`（`JUDGE_SPLIT_SCHEMA` + `validate_custom_split` 表达式安全校验 + 非空子域保护，并在审计器 `analysis/hip_skeleton_audit.py` 传入 `portfolio.custom_splits` 复核 holdout 路由）。
   - 新增两阶段精修 `--enable-patch-refine`（在父骨架代码上允许尝试 `custom_hip_patch`，账本独立记录 `custom_hip_attempts` / `custom_hip_promoted` / `custom_splits_applied`）。
3. **测试与环境隔离**：本地与 BW1000 叠加层均通过 `tests/test_hip_skeleton_agent.py` `5/5 OK`。执行期间检测到他人任务（PID `509995`）于 `13:42:20` 启动在 Card `4`，已按干扰污染排除受影响的首次 `swiglu_fp16_v1` 运行（`0.9481x vs G0`），并在空闲 Card `6` 完成干净重跑（远端目录 `swiglu_fp16_v1_clean`，本地按来源归档至 `results/hip_v4_agent_10op_20261224/swiglu_fp16_v1/`）。

### 10.2 全 10/10 算子在线 `Qwen3.8-Flash-Next` Agent 实测总表（`full_isa_pmc`）

全部 10 个算子均完成在线 `Qwen3.8-Flash-Next` 优化并通过审计（`10/10 PASS`），合计 **`58/100 → 91/100`** 达标 `>=1.5x vs PT`（达到 NO-LLM Oracle 上限 `98/100` 达标数的 **`92.9%`**），仅消耗 **`102` 次 LLM 请求（`18` 次 `Debugger`）、`224,739` tokens**，且 **`Gate 1 = 0` / `Gate 2 = 0`**：

| # | 算子 | 卡 / 版本 / 轮次 | `>=1.5x vs PT` | Agent `vs G0` | Agent `vs PT`（`G0 → Opt`） | `Skel/Custom(晋升)` | 保留 Splits | 相对 Oracle（`vs G0`） |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | `add_relu_fp16_v1` | C4* / `v4` / `4R` | `10/10 → 10/10` | **`2.2471x`** | `2.0590x → 4.6353x` | `3/3(0)` | `0` | `89.6%`（`2.51x`） |
| 2 | `silu_fp16_dev_v1` | C4* / `v4` / `4R` | `5/10 → 9/10` | **`1.6071x`** | `1.7581x → 2.8354x` | `4/0(0)` | `1` | `69.3%`（`2.32x`） |
| 3 | `swiglu_fp16_v1` | C6 / `v4` / `4R` | `9/10 → 10/10` | **`2.0316x`** | `2.2098x → 4.4933x` | `3/3(0)` | `0` | `93.5%`（`2.17x`） |
| 4 | `reduce_sum_v1` | C7 / `v3` / `4R` | `1/10 → 8/10` | **`1.7762x`** | `1.1224x → 1.9888x` | `6/0(0)` | `0` | `84.5%`（`2.10x`） |
| 5 | `softmax_v1` | C5 / `v4` / `4R` | `8/10 → 10/10` | **`1.5012x`** | `2.4163x → 3.6291x` | `6/0(0)` | `0` | `100.5%`（`1.49x`） |
| 6 | `rmsnorm_v1` | C5 / `v4` / `4R` | `10/10 → 10/10` | **`2.2355x`** | `4.1732x → 9.3233x` | `6/0(0)` | `0` | `84.1%`（`2.66x`） |
| 7 | `layernorm_compat_v1` | C7 / `v3` / `4R` | `1/10 → 9/10` | **`13.2174x`** | `0.2779x → 3.5875x` | `6/0(0)` | `0` | `53.2%`（`24.86x`） |
| 8 | `residual_rmsnorm_v1` | C5 / `v4` / `4R` | `10/10 → 10/10` | **`1.6338x`** | `6.0706x → 9.8712x` | `3/6(0)` | `0` | `79.7%`（`2.05x`） |
| 9 | `matmul_v1` | C7 / `v4` / `6R` | `1/10 → 9/10` | **`4.6868x`** | `0.5205x → 2.4330x` | `6/0(0)` | `0` | `97.1%`（`4.83x`） |
| 10 | `matmul_bias_silu_v1` | C7 / `v3` / `4R` | `3/10 → 6/10` | **`2.4060x`** | `0.7044x → 1.6984x` | `5/0(0)` | `0` | `60.3%`（`3.99x`） |

> `*`：`add_relu_fp16_v1` 与 `silu_fp16_dev_v1` 均在 `13:42:20` Card `4` 外部进程启动之前完成且通过审计；`swiglu_fp16_v1` 为 Card `6` 干净重跑。
> **零调参 Holdout（在线 Agent）**：`reduce_sum_v1` `H01` `1.4511x → 3.3359x PT`、`H02` `1.7432x → 2.8255x PT`；`layernorm_compat_v1` `H01` `0.1803x → 6.9440x PT`、`H02` `0.1461x → 5.5464x PT`；`matmul_v1` `H01` `0.8058x → 2.2767x PT`、`H02` `0.3167x → 2.2201x PT`（`6/6` 全部显著跃升）。

**两项关键机制实测（诚实报告）**：
1. **动态形状分域（`custom_splits`）已跑通闭环**：`silu_fp16_dev_v1` 由 Judge 自主提出并最终晋升 `aligned_large (N > 100000)`；`add_relu_fp16_v1`（`N > 100000`）与 `residual_rmsnorm_v1`（`M < 512`）各触发应用 `1` 次但因后续 `custom_hip_patch` 全部未通过 Gate 0 而未入库；3 次误引用未知维度 `'K'` 的拆分请求被 `validate_custom_split` 正确拦截。
2. **两阶段 `custom_hip_patch` 实测 `0/12` 晋升（强化骨架优先结论）**：`add_relu=3`、`swiglu=3`、`residual_rmsnorm=6` 共 `12` 次自由源码修改全部在 `gate0_preflight` 被拦截——其中 `9/12` 违反启动表达式安全语法（误用 `/` 或 `>>`），`3/12` `Debugger` 改写 `extern "C"` 入口符号名，`1` 次硬编码子形状维度 `512`，`1` 次出现 CUDA `__shfl_*_sync(..., 0xffffffff)`（会截断 BW1000 Wave64）。这直接说明即使给出父骨架源码，本地 `Qwen3.8-Flash-Next` 在自由 HIP 补丁上仍极易触发静态契约违规，参数化骨架 + `Gate 0` 静态护栏不可或缺。

### 10.3 三核心算子 `N=3` 四臂重复消融与 95% 置信区间（`36/36 PASS`）

> **协议说明**：`rep1`（`v3`）未显式设置 `seed`/`temperature`（`reduce_sum_v1`、`layernorm_compat_v1` 为 `max_repairs=1`，`matmul_bias_silu_v1` 为 `max_repairs=2`）；`rep2`/`rep3`（`v4` 未启用 `--allow-custom-splits` 与 `--enable-patch-refine`，归档于 `results/hip_v4_ablation_repeats_20261224/`）统一使用 `max_repairs=2, temperature=0.2, seed=102/103`（`layernorm_compat_v1` Card 5、`reduce_sum_v1` Card 6、`matmul_bias_silu_v1` Card 7）。全部 **`36` 次运行共 `293` 次请求（`41` 次 `Debugger`）、`514,748` tokens，`gate0/1/2 = 52 / 0 / 0`**（零编译失败、零数值失败）。

| 算子 | 消融臂 | `N` | `>=1.5x vs PT`（mean ± std `[min, max]`） | Geomean `vs G0`（mean ± std，95% CI） | Geomean `vs PT`（mean） |
|---|---|---:|---|---|---:|
| `reduce_sum_v1` | `full_isa_pmc` | 3 | `5.67 ± 2.08` `[4, 8]` | **`1.5242 ± 0.2183x`**（CI±`0.5424`） | `1.7014x` |
| `reduce_sum_v1` | `wall_only` | 3 | `4.33 ± 2.52` `[2, 7]` | `1.3913 ± 0.2445x`（CI±`0.6074`） | `1.5561x` |
| `reduce_sum_v1` | `blind_hip` | 3 | `4.33 ± 2.08` `[2, 6]` | `1.4083 ± 0.2348x`（CI±`0.5832`） | `1.5735x` |
| `reduce_sum_v1` | `single_agent` | 3 | `3.33 ± 0.58` `[3, 4]` | `1.2975 ± 0.0775x`（CI±`0.1925`） | `1.4476x` |
| `layernorm_compat_v1` | `full_isa_pmc` | 3 | `8.67 ± 0.58` `[8, 9]` | **`11.4473 ± 1.7462x`**（CI±`4.3381`） | `3.1621x` |
| `layernorm_compat_v1` | `wall_only` | 3 | `8.33 ± 1.15` `[7, 9]` | `8.6244 ± 1.9741x`（CI±`4.9044`） | `2.3813x` |
| `layernorm_compat_v1` | `blind_hip` | 3 | `9.00 ± 0.00` `[9, 9]` | **`14.8576 ± 0.9930x`**（CI±`2.4669`） | `4.0992x` |
| `layernorm_compat_v1` | `single_agent` | 3 | `7.00 ± 0.00` `[7, 7]` | `5.9286 ± 0.4530x`（CI±`1.1254`） | `1.6355x` |
| `matmul_bias_silu_v1` | `full_isa_pmc` | 3 | `6.67 ± 0.58` `[6, 7]` | **`2.4712 ± 0.0576x`**（CI±`0.1432`） | `1.7558x` |
| `matmul_bias_silu_v1` | `wall_only` | 3 | `7.00 ± 0.00` `[7, 7]` | **`2.5607 ± 0.0858x`**（CI±`0.2132`） | `1.8177x` |
| `matmul_bias_silu_v1` | `blind_hip` | 3 | `6.00 ± 0.00` `[6, 6]` | `2.1580 ± 0.1872x`（CI±`0.4652`） | `1.5271x` |
| `matmul_bias_silu_v1` | `single_agent` | 3 | `4.33 ± 1.15` `[3, 5]` | `1.3862 ± 0.0937x`（CI±`0.2327`） | `0.9873x` |

**`N=3` 重复实验修正后的稳健结论**：
1. **三角色分离是跨算子最稳健的核心收益来源**：在全部 3 类算子上，`full_isa_pmc` 均明显优于 `single_agent`（`reduce_sum`: `1.52x` vs `1.30x`；`layernorm`: `11.45x` vs `5.93x`，95% CI 完全不重叠；`matmul_bias_silu`: `2.47x` vs `1.39x`，95% CI 完全不重叠且标准差仅 `0.0576x`）。
2. **ISA/PMC 遥测收益具有算子结构依赖性（拒绝单种子过度声称）**：撤销 `rep1` 的单种子单调外推——在 `N=3` 下，`full_isa_pmc` 仅在多形状归约策略权衡复杂的 `reduce_sum_v1` 上均值排名第一（`5.67/10, 1.5242x`）；在受 LDS/VGPR 约束的 `matmul_bias_silu_v1` 上与 `wall_only` 并驾齐驱并显著领先 `blind_hip`；而在最优参数高度一致的 `layernorm_compat_v1` 上，上下文最紧凑的 `blind_hip`（`9.00/10, 14.8576 ± 0.9930x`）反而优于携带全量遥测的 `full_isa_pmc`，提示后续可针对低敏感算子引入自适应精简遥测摘要。
3. **当前已知限制**：`HIP-Forge` 全流程仍为开发评测（`formal_performance_eligible=false`），尚未迁移至独立冻结窗口或与同协议外部大模型（如 `GPT-6.2`）做受控单变量对照；`custom_hip_patch` 仍需受限表达式/模板补丁约束以替代完全自由文本生成。

---

## 11. `HIP-Forge v5 / v5.1`：模板锚定 `@SLOT` 槽位补丁、`7/7` 通过 / `3/7` 晋升与超 Oracle 突破（2026-12-24 晚）

> **口径与安全声明**：本节全部结果均为 BW1000（Cards `5–7`，全程避开 Cards `0–3` 与 `4`）开发评测（`formal_performance_eligible=false`），同卡绑定物理 PCI 并通过 `2 A/A + 3 A/B` 保守确认与独立收据审计 `PASS`。

### 11.1 动机：先导“从 0 开始”探针揭示 `0/12` 真因（`tmp/from_zero_probe_20261224/`）

在 3 算子 × 3 形状探针（补齐启动表达式 `//` / `ceildiv` 规则与 `hlk_*` 精确签名）中，`Qwen3.8-Flash-Next` 在**无冻结 G0、无骨架库**条件下：
- **`silu_fp16_dev_v1 S01 [256]`**：`Freeform 2.87 us (5.15x PT)` 几乎追平 `SkelNoG0 2.70 us (5.47x PT)`（远快于 `G0 runner 11.55 us`）。
- **`silu_fp16_dev_v1 L03 [16777216]`**：`Freeform` 自主写出 **`exp2f(-v * 1.4426950408889634f)`** + 双 `float4`（16 FP16），达 **`80.33 us (6.46x PT)`**，反超 `SkelNoG0 (97.36 us)` 与 `Oracle (89.99 us)`（注：单形状探针未写 `% 16` 尾处理分支）。
- **`matmul_v1 M01 [128, 2048, 512]`**：`Freeform` 4/4 轮通过并自行写出 4-wave `32×32×16` 转置 LDS `v_mmac_f32_16x16x16_f16` 内核（`30.64 us / 1.10x PT`，快于 `G0 50.27 us` 与 `PT 33.76 us`），但仍比 `SkelNoG0 (11.21 us / 3.01x PT)` 慢 `2.73×`。
- **`layernorm_compat_v1 S01 [1, 128]`**：R1–R2 通过降至 `3.58 us (7.73x PT)`，R3 因整段 HIP JSON 长输出触发 `300s × 3` HTTP 超时。

上述先导证据表明：`v4` `custom_hip_patch` 的 `0/12` 晋升主要源于**契约/JSON 包裹设计缺陷**（启动语法、签名改写、长文本超时），而非模型完全不会写 HIP；而复杂 GEMM 仍需骨架底盘保证微架构起点。用户随后要求终止剩余先导探针并切换至全面验证 `v5` 方案。

### 11.2 `HIP-Forge v5 / v5.1` 架构升级

1. **`optimization/hip_gfx936_library.py`**：为全部 `10/10` 个骨架注入平衡 `// @SLOT:<ID> ... // @END_SLOT:<ID>` 标记（`ADD_RELU_VEC4`、`SILU_MATH`、`SWIGLU_MATH`、`SOFTMAX_EXP`、`LAYERNORM_AFFINE`、`RMSNORM_SCALE`、`RES_RMSNORM_SCALE`、`REDUCE_VEC8_ACCUM`、`GEMM_EPILOGUE`），新增 `extract_slots`、`apply_slot_patch`、`describe_slots_for_source`，严格禁止 `extern "C"`、`__global__`、`@SLOT:`、CUDA `__shfl_*_sync` / `0xffffffff`、`wmma`、`cp.async` 及重定义 `hlk_*`。
2. **`agent/hip_skeleton_agent.py`**：新增 `xgrammar` 校验通过的 `CODER_SLOT_SCHEMA`、`DEBUGGER_SLOT_SCHEMA`、`JUDGE_SLOT_SCHEMA`、`JUDGE_SLOT_SPLIT_SCHEMA` 与 `--enable-slot-patch`（标记 `system=hip_skeleton_agent_v5`）。`slot_patch` 动作仅输出 `slot_id` + 1–30 行 `replacement_code`，**父骨架 `extern "C"` 签名、尾保护与 `HIPLaunchSpec` 完全锁定**；账本新增 `slot_patch_attempts` / `slot_patch_promoted`，并同步补齐 `SYSTEM_CODER_PATCH` / `SYSTEM_DEBUGGER` 的 `//` 与签名锁定约束。
3. **关键迭代（`v5 → v5.1`）**：首轮 `v5` 全量 10/10（`hip_v5_slot_patch_20261224`）全部 `PASS`，但因 `Judge` 尚未接入 `JUDGE_SLOT_SCHEMA` 与 `editable_slots`，导致 `slot_patch` 触发 `0` 次；补齐 `Judge` 槽位感知后运行 `v5.1`（`hip_v5_1_slot_triggered_20261224`，6 个非 GEMM 算子 `6R`、关闭额外拆分），立即跑通端到端 `slot_patch` 晋升闭环。
4. **测试验证**：本地 `unittest` **`19/19 OK`**（含全 10 骨架 `@SLOT` round-trip、预检、安全拦截及隔离 `Debugger` 修复至 `exp2f` 端到端测试），远端 `test_hip_skeleton_agent.py` **`6/6 OK`**。

### 11.3 `v5` 全量 10/10 与 `v5.1` 槽位补丁实测对比

**(`a`) 核心对照：`v4 custom_hip_patch` vs `v5.1 slot_patch`**

| 指标 | `v4` 自由整文件补丁 (`custom_hip_patch`) | **`v5.1` 模板锚定槽位补丁 (`slot_patch`)** |
|---|---:|---:|
| Gate 0/1/2 一次通过率 | `0/12` (`0%`) | **`7/7` (`100%`)** |
| 同卡 `2 A/A + 3 A/B` `kept=True` | `0/12` (`0%`) | **`7/7` (`100%`)** |
| 正式净提升晋升（`> +0.5%`） | `0/12` (`0%`) | **`3/7` (`42.9%`)** |
| `slot_patch` 阶段编译 / 数值 / 超时失败 | `12` 次失败 | **`0 / 0 / 0`**（`0` 次 `Debugger`） |

**(`b`) `v5`（`5R` / `matmul 6R`，含 `splits`）与 `v5.1`（`6R`，`Judge+Coder` 槽位闭环）逐算子实测**

| 算子 | `v3/v4` 基线 | `v5`（归档 `hip_v5_slot_patch_20261224`） | **`v5.1`（归档 `hip_v5_1_slot_triggered_20261224`）** | `v5.1` 槽位代码与效果 |
|---|---|---|---|---|
| `silu_fp16_dev_v1` | `5→9`, `1.6071x` | `5→10`, `2.0620x` (`3.65x PT`) | **`5→10`, `2.0959x` (`3.68x PT`)** | `slot=3/3`（`prom=1`）：`exp2f(-v * 1.4426950408889634f)` |
| `swiglu_fp16_v1` | `9→10`, `2.0316x` | `10→10`, `2.0941x` (`4.67x PT`) | **`9→10`, `2.1828x` (`4.87x PT`)** | `slot=3/3`（`prom=2`）：`exp2f(-g * 1.4426950408889634f)`，**`100.5%` Oracle** |
| `rmsnorm_v1` | `10→10`, `2.2355x` | `10→10`, `2.3827x` (`9.89x PT`) | **`10→10`, `2.4236x` (`10.05x PT`)** | `slot=1/1`（`prom=0`, `kept=True`）：`fmaf(x * inv_rms, g, 0.0f)` |
| `reduce_sum_v1` | `1→8`, `1.7762x` | `1→3`, `1.2446x` | **`1→10`, `2.0840x` (`2.34x PT`)** | `slot=0`（首个在线 Agent `10/10`，`99.2%` Oracle `vs G0`、**超 Oracle `vs PT`**） |
| `softmax_v1` | `8→10`, `1.5012x` | **`8→10`, `1.6015x` (`3.89x PT`)** | `8→10`, `1.3428x` (`3.27x PT`) | `slot=0`（`v5` 达 **`107.2%` Oracle**） |
| `add_relu_fp16_v1` | `10→10`, `2.2471x` | **`10→10`, `2.4208x` (`5.02x PT`)** | `10→10`, `1.5287x` (`3.13x PT`) | `slot=0`（`v5` 达 `96.6%` Oracle） |
| `layernorm_compat_v1` | `1→9`, `13.2174x` | **`1→10`, `14.7603x` (`4.14x PT`)** | — | `g012=0/0/0` |
| `residual_rmsnorm_v1` | `10→10`, `1.6338x` | **`10→10`, `1.8079x` (`10.82x PT`)** | — | 较 `v4` `+10.7%`，token `-34%` |
| `matmul_v1` (6R) | `1→9`, **`4.6868x`** | `1→7`, `3.1261x` (`1.63x PT`) | — | `splits=2` 分散 6R 预算 |
| `matmul_bias_silu_v1` | `3→6`, **`2.4060x`** | `3→6`, `1.8894x` (`1.35x PT`) | — | `splits=2` 分散 5R 预算 |

**诚实总结与后续方向**：
1. **`slot_patch` 彻底打通了在线 `Qwen3.8` 的安全源码精修闭环**：将失败率从 `v4` 的 `12/12`（`0%` 通过）降至 **`0/7`（`100%` 通过并 `kept=True`，`3/7` 净晋升）**，并在 `swiglu_fp16_v1` 上自主用 `exp2f` 突破无 LLM Oracle 上限（`2.1828x > 2.1727x`）。
2. **`allow_custom_splits` 在 `5–6R` 短预算 GEMM 上存在过度拆分权衡**：`matmul_v1` 与 `matmul_bias_silu_v1` 在 `v5` 中各拆出 `2` 个子域，导致每族调优轮次不足、低于 `v4`（`splits=0`）；后续应限制每算子最多 `1` 次拆分或按剩余预算门控拆分。
3. **`v5.1` 尚未在 `matmul*` / `layernorm` / `residual_rmsnorm` 及多随机种子上复测**；且当前全部结果仍为开发评测（`formal_performance_eligible=false`）。

---

## 12. `HIP-Forge v6`：纯原生 HIP 从零生成 + 多形状优化一体化闭环（方案 A，2026-12-24 晚 — 全量 10/10 完成）

> **口径与安全声明**：本节全部结果均为 BW1000（Cards `5` / `6` / `7`，严格避开 `0–3` 模型卡与有外部任务的 `4` 号卡，每次启动前均校验 `rocm-smi --showpids` 空闲）开发评测（`formal_performance_eligible=false`），同卡绑定物理 PCI 并通过 `2 A/A + 3 A/B` 保守确认与独立收据审计 `10/10 PASS`。**全链路零 TileLang 冻结 G0 依赖**（包括未晋升形状族与未见 Holdout 形状均执行 Round-0 生成的纯原生 HIP `candidate_0`）。

### 12.1 一体化架构改造（取消两阶段割裂）

1. **纯 HIP 组合与 `__default__` 兜底（`optimization/hip_multishape.py`）**：新增 `initialize_portfolio_from_generated_hip`，将 Round-0 Agent 生成的 `candidate_0` 挂入 `__default__` 路由（`g0_candidate_id="generated_c0_from_scratch"`），使未晋升形状族与未见 Holdout 形状全部运行纯原生 HIP，彻底消除对冻结 TileLang G0 的运行时依赖；`analysis/hip_skeleton_audit.py` 同步支持 `__default__` Holdout 路由核验。
2. **单一三角色轨迹与统一账本（`agent/hip_skeleton_agent.py`）**：
   - 新增 `GEN_CODER_SCHEMA`、`GEN_DEBUGGER_SCHEMA`、`SYSTEM_GEN_CODER`、`SYSTEM_GEN_DEBUGGER`、`validate_generated_c0` 与 CLI 参数 `--from-scratch`、`--gen-max-repairs`、`--max-custom-splits`（默认上限 `1`，防止短预算 GEMM 过度拆分）。
   - **Round 0**：`gen_coder` 仅依据算子数学契约（`ABIContract` 签名、精度/舍入规则、10 形状范围与 `gfx936` 硬件规范）生成通用多形状原生 HIP `candidate_0`，经全 10 形状 Gate 0–2 校验；失败时由隔离 `gen_debugger` 修复，全部请求与 tokens 统一记入 `cost_ledger`（`gen_coder_requests`、`gen_debugger_requests`、`gen_attempts`）与 SHA-256 收据；若耗尽修复预算仍未通过则严格 fail-closed，绝不回退至冻结 G0。
   - **Rounds 1..K**：直接以 `candidate_0` 实测耗时/PMC/ISA 为起点，在同一三角色循环内执行参数化骨架与 `@SLOT` 槽位补丁优化，最终同时报告 `vs c0` 与 `vs PyTorch FP32 ref` 两个分母。
3. **汇总报表与可视化（`analysis/hip_thesis_summary.py`）**：新增 `v6` 全量 10/10 一体化从零闭环汇总表（第 1.2 节）、`v5.1` `@SLOT` 对照表（第 1.3 节）及 300-DPI 对比图 `fig4_v6_unified_from_scratch.png/.svg`（`c0 vs PT`、`v6 Opt vs PT`、`Oracle Ceiling vs PT` 三柱对照）。
4. **测试验证**：本地 `unittest` **`20/20 OK`**（含 `test_v6_unified_from_scratch_generation_repair_optimize_and_audit`），远端 `tests/test_hip_skeleton_agent.py` **`7/7 OK`**。

### 12.2 全量 10/10 算子端到端实卡验证（归档 `results/hip_v6_unified_from_scratch_20261224/`，`10/10 PASS`）

> 汇总统计：**Round-0 从零生成通过率 `10/10`（`100%`，覆盖全部 100 形状，其中 7/10 一次生成即过、3/10 经 `1–2` 次隔离 `gen_debugger` 修复通过）**；达标数（`>=1.5x vs PT`）由 `c0` 的 **`70/100`** 提升至 **`85/100`**；全 10 算子独立审计 **`10/10 PASS`**；累计 LLM tokens `286,039`。

| # | 算子 | 物理卡 / PCI | Round-0 生成 `c0`（10/10 形状） | `>=1.5x vs PT`（`c0 → Opt`） | 优化增益 (`vs c0`) | `vs PyTorch`（`c0 → Opt`） | `Skel / Slot(晋升)` | 总请求 (`gen` / `dbg`) / Tokens | 零调参 Holdout（纯 HIP `c0 → Opt`） |
|---:|---|---|---|---:|---:|---:|---:|---:|---|
| 1 | **`add_relu_fp16_v1`** | Card 5 (`0000:b8:00.0`) | **2 次通过**（`gd1` 修 `hlk_f32_to_f16_rn` 重定义） | `10/10 → 10/10` | **`1.5803x`** | `2.6386x → 4.1500x` | `5 / 0(0)` | `12 (1+1 / 0)` / `24,886` | — |
| 2 | **`silu_fp16_dev_v1`** | Card 5 (`0000:b8:00.0`) | **1 次通过**（`0` 修复） | `7/10 → 10/10` | **`1.5394x`** | `2.1982x → 3.3916x` | `3 / 3(0)` | `12 (1+0 / 1)` / `23,121` | — |
| 3 | **`swiglu_fp16_v1`** | Card 5 (`0000:b8:00.0`) | **2 次通过**（`gd1` 修 `MISSING_SHAPE_MACROS`） | `10/10 → 10/10` | **`1.9241x`** | `2.5449x → 4.8787x` | `3 / 2(2)` | `12 (1+1 / 0)` / `23,943` | — |
| 4 | **`reduce_sum_v1`** | Card 5 (`0000:b8:00.0`) | **3 次通过**（`gd1/gd2` 修 `L04` 数值误差至 `0`） | `1/10 → 2/10` | **`1.1392x`** | `0.9910x → 1.1366x` | `5 / 0(0)` | `13 (1+2 / 0)` / `27,664` | `H01: 0.81→0.85x PT` (`1.05x c0`)；`H02: 0.68→1.21x PT` (`1.77x c0`) |
| 5 | **`softmax_v1`** | Card 5 (`0000:b8:00.0`) | **1 次通过**（`0` 修复） | `7/10 → 10/10` | **`2.3326x`** | `1.6604x → 3.8737x` | `6 / 0(0)` | `12 (1+0 / 1)` / `25,980` | — |
| 6 | **`rmsnorm_v1`** | Card 6 (`0000:bf:00.0`) | **1 次通过**（`0` 修复） | `10/10 → 10/10` | **`1.2830x`** | `7.7279x → 9.9188x` | `5 / 0(0)` | `11 (1+0 / 0)` / `21,951` | — |
| 7 | **`layernorm_compat_v1`** | Card 7 (`0000:9e:00.0`) | **1 次通过**（`0` 修复） | `10/10 → 10/10` | **`1.6235x`** | `2.4066x → 3.8815x` | `6 / 0(0)` | `12 (1+0 / 1)` / `25,700` | `H01: 1.99→6.98x PT` (`3.51x c0`)；`H02: 2.54→5.47x PT` (`2.17x c0`) |
| 8 | **`residual_rmsnorm_v1`** | Card 6 (`0000:bf:00.0`) | **1 次通过**（`0` 修复，严格 `U=half(x+res)`） | `10/10 → 10/10` | **`1.6843x`** | `5.7022x → 9.5874x` | `7 / 0(0)` | `13 (1+0 / 2)` / `28,666` | — |
| 9 | **`matmul_v1`** (6R) | Card 7 (`0000:9e:00.0`) | **1 次通过**（`0` 修复） | `2/10 → 6/10` | **`4.5952x`** | `0.4278x → 1.9688x` | `7 / 0(0)` | `14 (1+0 / 1)` / `41,946` | `H01: 0.35→0.86x PT` (`2.47x c0`)；`H02: 0.18→2.77x PT` (`15.72x c0`) |
| 10 | **`matmul_bias_silu_v1`** (6R) | Card 6 (`0000:bf:00.0`) | **1 次通过**（`0` 修复，严格双 FP16 舍入） | `3/10 → 7/10` | **`3.3909x`** | `0.7861x → 2.6270x` | `7 / 0(0)` | `14 (1+0 / 1)` / `42,182` | — |

**核心结论与诚实边界**：
1. **全 10 算子端到端纯原生 HIP 一体化闭环实卡跑通（`10/10 PASS`）**：在线 `Qwen3.8-Flash-Next` 在完全移除 TileLang 冻结 G0 依赖的条件下，实现了 **`10/10`（`100%`）Round-0 多形状原生 HIP 生成通过率**（含 `residual_rmsnorm_v1`、`matmul_bias_silu_v1`、`reduce_sum_v1` 等严格舍入/归约算子），并在同一条三角色轨迹内继续取得 **`1.14×–4.60× vs c0`** 端到端优化加速。
2. **原生 `c0` 起点与多类算子超越/追平对照**：Round-0 `c0` 在 `rmsnorm`（`7.73x PT`）、`layernorm`（`2.41x PT` vs 冻结 G0 `0.28x`）、`add_relu`（`2.64x PT`）、`swiglu`（`2.54x PT`）、`silu`（`2.20x PT`）上本身即优于历史冻结 G0；优化后 `softmax_v1`（`3.8737x PT`）**超越无 LLM Oracle 上限（`3.6730x PT`）**，`swiglu_fp16_v1` 经 2 次 `slot_patch` 净晋升达 `4.8787x PT`（追平 Oracle `4.8822x`），`matmul_bias_silu_v1` 达 `2.6270x PT`（`92.5%` Oracle、`1.55×` 于 `v3` 在线 Agent `1.6984x`）。
3. **诚实披露与已知边界**：
   - **`reduce_sum_v1` 随机种子方差显著**：在 `v6`（`seed=101`, `5R`）中仅达 `2/10`（`1.14x PT`），而在 `v5.1`（`6R`）中同模型曾达 `10/10`（`2.34x PT`），且 `v3/v4` `N=3` 消融亦显示该算子跨种子标准差较大（`5.67 ± 2.08`），说明 5 轮短预算下归约类多形状族选择对探索轨迹敏感。
   - **提示词透明度**：`SYSTEM_CODER_SLOT` 中包含 `exp2f` / `fmaf` 作为通用 `gfx936` 优化示例（区别于零提示的 `from_zero_probe` 诊断实验）。
   - **评价口径**：本节全部实测仍为开发评测（`formal_performance_eligible=false`），完整汇总报表与 `fig4_v6_unified_from_scratch.png` 见 `results/hip_thesis_summary_20261224/REPORT.md`。

---

## 13. `HIP-Forge v6.1`：双基线防退化 Gate 3、L2/HBM 细化分族与冷却自适应调度（2026-12-25，全量 10/10 完成）

> **改进动机**：在 `v6` 全量复盘中发现三类系统性短板：① `Gate 3` 仅对比起点 `c0`，导致第 2 轮起偶发“同族均值涨、个别形状回退”（如 `swiglu R5 L02` 回退 `-5.8%`）；② `aligned_throughput` 横跨 `256 KB–32 MB`（128× 跨度），L2 驻留与 HBM 流式负载混用同一参数；③ 固定 5–6 轮预算且缺乏同族连败冷却，导致 `reduce_sum` 连续 4 轮死磕 `decode_short`、`matmul_v1` 6 族仅各分 1 轮无法二轮精调。

### 13.1 架构与算法升级

1. **双基线不退化 Gate 3 + Pareto 冲突拆族信号（`agent/hip_skeleton_agent.py`）**：当形状族已存在晋升的 `parent` 内核时，同卡 `2 A/A + 3 A/B` 配对门禁直接对比 `parent_bundle_id` 并链式追踪 `vs c0`；同族内任意形状相对 `parent` 出现 `loss` 即拦截晋升（`kept=False`），若同时出现 `gain` 与 `loss` 则记录结构化 `conflict_signal`（`pareto_conflicts`）注入下轮 Judge 引导 `split_rule_json` 拆族。
2. **先验细化 `aligned_throughput`（`configs/hip_multishape_regimes_v1.json`、`optimization/hip_multishape.py`）**：将 `elementwise` 与 `swiglu` 的 8 对齐族按 `NUMEL <= 1,048,576`（`<= 2 MB/tensor`）拆为 `medium_aligned`（L2 驻留）与 `large_streaming`（HBM 流式）。
3. **同族连败冷却 + 自适应多轮预算**：新增 `--cooldown-failures`（默认 `2`，硬重定向至最高优先级非冷却族并计入 `cooldown_redirects`）与 `--rounds 0` 自适应轮次分配（`<=3 族 → 6R`、`4 族 → 8R`、`5 族 → 9R`、`>=6 族 → 10R`）。
4. **测试验证**：本地 `unittest` **`23/23 OK`**，BW1000 远端 `tests/test_hip_skeleton_agent.py` **`10/10 OK`**。

### 13.2 全量 10/10 实卡验证与 `v6.1 vs v6` 对比（归档 `results/hip_v6_1_pareto_cooldown_20261225/`，`10/10 PASS`）

> 汇总统计：**Round-0 从零生成再次实现 `10/10`（100%）通过**；达标数由 `c0` 的 **`66/100`** 跃升至 **`87/100`**（净增 **`+21`** 形状，对比 `v6` `70→85/100`）；全 10 算子独立审计 **`10/10 PASS`**；实机共触发 `pareto_conflicts=2`、`custom_splits=3`、`cooldown_redirects=8`、`slot_patch_promoted=2/21`，累计 tokens `595,158`。

| # | 算子 | 轮次 | `v6`（达标 / `vs PT`） | **`v6.1`（达标 / `vs PT` / `vs c0`）** | `Slot(晋升)` | `Splits / Conf / Cool` | 关键变化 |
|---:|---|---:|---|---|---:|---:|---|
| 1 | **`add_relu_fp16_v1`** | `8R` | `10/10` / `4.1500x` | **`10/10` / `5.0958x` / `1.8608x`** | `8(0)` | `0 / 0 / 0` | **`+22.8%`**，达 Oracle `98.8%` |
| 2 | **`silu_fp16_dev_v1`** | `8R` | `10/10` / `3.3916x` | **`10/10` / `3.4594x` / `1.5736x`** | `1(1)` | `1 / 0 / 0` | `slot_patch 1/1` + 动态拆族 |
| 3 | **`swiglu_fp16_v1`** | `8R` | `10/10` / `4.8787x` | **`10/10` / `4.2207x` / `2.1769x`** | `1(0)` | `0 / 1 / 2` | R5 精准拦截 `L02` 冲突回退，R7 冷却转 `medium_aligned +8.8%` |
| 4 | **`reduce_sum_v1`** | `9R` | `2/10` / `1.1366x` | `1/10` / `1.1675x` / `1.1379x` | `2(0)` | `0 / 0 / 1` | R9 冷却转 `tall_narrow` 达 `2.03x c0` 但单点波动未过 |
| 5 | **`softmax_v1`** | `9R` | `10/10` / `3.8737x` | **`10/10` / `3.4294x` / `1.9792x`** | `3(1)` | `0 / 0 / 0` | 首次实现 `softmax` `@SLOT` 净晋升 |
| 6 | **`rmsnorm_v1`** | `9R` | `10/10` / `9.9188x` | `10/10` / `8.3496x` / `1.7851x` | `3(0)` | `0 / 0 / 1` | 稳定 `10/10` |
| 7 | **`layernorm_compat_v1`** | `9R` | `10/10` / `3.8815x` | **`10/10` / `5.2638x` / `2.0218x`** | `2(0)` | `0 / 0 / 1` | **`+35.6%`**，二轮精调显著收益 |
| 8 | **`residual_rmsnorm_v1`** | `9R` | `10/10` / `9.5874x` | **`10/10` / `13.0123x` / `1.3713x`** | `1(0)` | `0 / 0 / 2` | **`+35.7%`，超越 NO-LLM Oracle (`12.36x`) `+5.3%`** |
| 9 | **`matmul_v1`** | `10R` | `6/10` / `1.9688x` | **`8/10` / `2.1469x` / `5.8882x`** | `0(0)` | `1 / 1 / 0` | **`+2` 形状**，R1 拆 `wide_large_k`，R9/R10 二轮再提 `+68%`/`+18%` |
| 10 | **`matmul_bias_silu_v1`** | `10R` | `7/10` / `2.6270x` | **`8/10` / `2.3139x` / `4.1126x`** | `0(0)` | `1 / 0 / 1` | **`+1` 形状，追平 Oracle 上限 `8/10`** |

**诚实结论**：`v6.1` 在矩阵乘（`matmul_v1` `6→8/10`、`matmul_bias_silu_v1` `7→8/10`）、归一化（`layernorm` `+35.6%`、`residual_rmsnorm` `13.01x` 超 Oracle）和逐元素（`add_relu` `+22.8%`）上带来大幅提升，并实机验证了 Pareto 冲突拦截、自动拆族与冷却重定向三大机制；同时诚实记录 `reduce_sum_v1` 仍受归约累加器选型与单形状稳定性波动制约（仅 `1/10`），且严格防退化门禁在 `swiglu` 上主动放弃了带局部回退的均值提升。全部实测仍为开发评测（`formal_performance_eligible=false`）。

### 13.3 `HIP-Forge v6.2`：三难算子定点修复与硬件探针实证（归档 `results/hip_v6_2_targeted_fixes_20261225/`，`3/3 PASS`）

针对 `v6.1` 中唯三未满 `10/10` 算子的精确归因，实施了四项无损精度/不降门禁的定点改进（本地 `unittest 25/25 OK`，BW1000 远端 `22/22 OK`）：
1. **消除 `reduce_sum_v1` 提示词偏置 + 高收益 `unstable` 严格单次重测**：移除 `SYSTEM_JUDGE` 中的 `kahan_f32` 硬编码示例、将 `reduce_sum_v1` 默认累加器改为 `fp32`；在 Gate 3 保持 `d <= 0.1` / `iqr <= 0.1` 阈值完全不变的前提下，对零 `loss` 且 `max(min_speedup) >= 1.15` 却因偶发抖动标 `unstable` 的候选执行原地单次重测（`gate3_reconfirm_retries`）。
2. **拆族自动补轮 + 达标缺口感知（`unmet_1_5x_shapes`）**：自适应模式下每成功拆族 1 次轮次自动 `+2`（封顶 `12R`）；在 `full_isa_pmc` / `wall_only` 载荷中暴露仍低于 `1.5x PT` 的形状清单与最大耗时（`blind_hip` 严格隔离不泄露），引导二轮精调优先指向 `large_square` 等未达标大族。
3. **`f32_mmac_lds_f16` 半 LDS 精确路径实卡硬件证伪**：在 `make_mmac_gemm_v2_hip` 中实现了 `_Float16` 存 LDS + `__half22float2` 寄存器解包 + `v_mmac_f32` 计算的混合路径，BW1000 实卡通过严格 `D05` 零误差检验（`D05_bad=0`）并成功解锁 `128×128×32 double_buffer`（`36.9 KiB <= 64 KiB`）；但硅片实测显示内循环反复 `__half22float2` 解包导致 `570–632 us`，慢于外层转换的 `f32_mmac`（`511 us`）与 `kmaj_128x128x32_sk1`（`493 us / 1.46x PT`，已达 `v_mmac_f32` 约 `87%` 理论峰值）；而 `kmaj split_k=2/3` 虽可达 `409 us`（`1.78x` / `1.61x PT`），却因归约次序差异在 `D05` 边界出现 `1–5` 个 ULP 误差（严格禁止放水精度）。

| 算子 | 轮次 | `v6 → v6.1 → v6.2` 达标 | `v6.2` `vs c0` / `vs PT` | `Sp / Conf / Cool / Reconf` | 零调参 Holdout（纯 HIP `v6.2`） |
|---|---:|---|---:|---:|---|
| **`reduce_sum_v1`** | `9R` | `2/10 → 1/10 →` **`8/10`** | **`1.8541x`** / **`1.8344x`** | `0 / 0 / 1 / 2` | **`H01: 3.39x PT` (`4.07x c0`)；`H02: 2.82x PT` (`3.55x c0`)**（超 Oracle Holdout `3.34x`！） |
| **`matmul_v1`** | `12R` | `6/10 → 8/10 →` **`9/10`** | **`3.4848x`** / **`2.2161x`** | `1 / 0 / 0 / 0` | **`H01: 1.99x PT` (`3.13x c0`)；`H02: 2.59x PT` (`7.46x c0`)**（追平 Oracle `2.60x`！） |
| **`matmul_bias_silu_v1`** | `12R` | `7/10 → 8/10 →` `6/10` | **`4.8832x`** / `2.1645x` | `1 / 4 / 2 / 0` | —（因 `allowed_knobs` 将较慢的 `f32_mmac_lds_f16` 排在首位被选中，反证 `v6.1` 纯 `f32_mmac` `8/10` 结论） |

**核心结论**：
- **`reduce_sum_v1`（`1→8/10`）与 `matmul_v1`（`8→9/10`）全面突破**，且两者的零调参纯 HIP Holdout 均达到或超越无 LLM Oracle 水平；
- 结合 `v6.1` 其余 7 个全满分（`70/70`）算子，**完全零 TileLang 冻结 G0 的纯原生 HIP 系统已达到 `93/100`（严格同版替换 `v6.2` 三算子）乃至 `95/100`（保留 `v6.1` 纯 `f32_mmac` 的 `matmul_bias_silu_v1` `8/10`）**，首次在脱离冻结 G0 的条件下追平并超过原 `2b1d4ef` 冻结基线（`93/100`）。全部结果仍标注 `formal_performance_eligible=false`。

---

## 14. `HIP-Forge v6.3`：去固定门槛 + 优化空间选组 + `gpt-6.2-sol`（高推理）跨模型全量实测（2026-12-25，10/10 PASS）

### 14.1 协议与接口升级

1. **移除 `1.5x` 个人门槛，纯以优化空间选组（`agent/hip_skeleton_agent.py`）**：将 `unmet_1_5x_shapes` 替换为连续指标（`max_median_us`、`total_median_us`、`est_time_share_pct`、`min_est_vs_pytorch`、`last_gain_vs_parent`）及 `full_isa_pmc` 专属的 `optimization_headroom`（ISA 缺陷、PMC 停顿/放大、边际收益趋势与未升级加权，严格保持 `wall_only`/`blind_hip` 零泄露）。
2. **新增 `OpenAIResponsesTransport`（`/v1/responses`）与审计兼容（`analysis/hip_skeleton_audit.py`）**：支持 `reasoning={"effort":"high"}`、严格 `json_schema`、自定义请求头与环境变量读取密钥（**零凭据写入收据/代码/日志**，本地存档扫描 `0` 泄露）。
3. **测试验证**：本地 `unittest` **`26/26 OK`**，BW1000 远端 **`12/12 OK`**。

### 14.2 `gpt-6.2-sol`（高推理）vs `Qwen3.8-Flash-Next` vs 无 LLM 枚举上限（归档 `results/hip_v6_3_gpt62sol_high_20261225/`，`10/10 PASS`）

> 汇总统计（`formal_performance_eligible=false`）：10 个算子总耗时 ~56 分钟（4–7 号卡并行）、**审计 `10/10 PASS`、Round-0 生成 `10/10` 通过（首试 `9/10` vs 千问 `8/10`）**；`@SLOT` 源码精修 **`4/41` 净晋升**（千问 `2/26`）；总体几何平均 vs PyTorch：**`gpt-6.2-sol = 3.925x`、`Qwen3.8 = 4.109x`、`Oracle(NO LLM) = 4.735x`**；总请求/tokens：`208 / 722,426`（千问 `215 / 641,359`）；两模型 **各胜 5 个算子**。

| # | 算子 | `Qwen3.8` (`vs PT`) | **`gpt-6.2-sol` 高推理 (`vs PT`)** | `Oracle` (`vs PT`) | `gpt` 首试 / `Slot(晋升)` | `gpt` 零调参 Holdout（纯 HIP） |
|---:|---|---:|---:|---:|---:|---|
| 1 | `add_relu_fp16_v1` | **`5.10x`** | `4.90x` | `5.16x` | `att=1` / `6(0)` | — |
| 2 | `silu_fp16_dev_v1` | `3.46x` | **`3.79x`** | `4.03x` | `att=1` / `3(2)` | — |
| 3 | `swiglu_fp16_v1` | `4.22x` | **`4.43x`** | `4.88x` | `att=1` / `4(1)` | — |
| 4 | `reduce_sum_v1` | `1.83x` | **`2.38x`**（**超 Oracle**） | `2.33x` | `att=3` / `4(0)` | **`H01: 3.47x`, `H02: 2.90x`**（双双超 Oracle！） |
| 5 | `softmax_v1` | `3.43x` | **`3.48x`** | `3.67x` | `att=1` / `3(1)` | — |
| 6 | `rmsnorm_v1` | `8.35x` | **`8.83x`** | `11.06x` | `att=1` / `3(0)` | — |
| 7 | `layernorm_compat_v1` | **`5.26x`** | `5.11x` | `6.71x` | `att=1` / `3(0)` | **`H01: 8.32x`, `H02: 8.01x`**（`H02` 超 Oracle `7.90x`！） |
| 8 | `residual_rmsnorm_v1` | **`13.01x`** | `9.96x` | `12.36x` | `att=1` / `2(0)` | — |
| 9 | `matmul_v1` | **`2.22x`** | `1.51x` | `2.50x` | `att=1` / `5(0)` | `H01: 2.18x`, `H02: 1.84x` |
| 10 | `matmul_bias_silu_v1` | **`2.31x`** | `1.88x` | `2.84x` | `att=1` / `8(0)` | — |

**诚实结论与可改进点**：`gpt-6.2-sol`（高推理）在首试代码生成（`9/10`）、局部源码槽位精修（`4/41` 净晋升）、归约/逐元素/未见形状泛化（`reduce_sum` `2.38x`、`H01/H02` 超 Oracle、`layernorm H02 8.01x` 超 Oracle）上表现突出；但在两类矩阵乘上连续花费 `5` 次与 `8` 次尾端 `@SLOT` 精修（`0` 晋升），挤占了核心分块参数探索轮次，导致矩阵乘均值低于 `Qwen3.8`。后续应在矩阵乘上限制尾端 `slot_patch` 连续空转或仅在分块参数收敛后开放。

---

## 15. `HIP-Forge v7`：全 10/10 算子核心计算/访存 `@SLOT`、分层动作门控、抖动保护与双模型完备实证（2026-12-26，`24/24 PASS`）

> **口径与安全声明**：本节全部结果均为 BW1000 Cards `4` / `5` / `6` / `7`（严格避开 `0–3` 模型卡；后半程 4 号卡出现外部满载任务后自动仅用 `5` / `6` / `7` 号空闲卡）开发评测（`formal_performance_eligible=false`），同卡绑定物理 PCI 并通过独立收据审计 **`24/24 PASS`** 与本地 **`96` 份脱敏 JSON 零密钥泄露扫描（`0 hits`）**。**全部 10/10 算子已完成 `core` `@SLOT` 改造、双模型（`Qwen3.8-Flash-Next` + 高推理 `gpt-6.2-sol`）完整实测及 2 算子 `single` vs `prior` 自主分族对照。**

### 15.1 架构与工程升级（保留 `v6.3` 全部核心创新，解决全部 5 项审阅小项）

1. **全 10/10 算子 `core` 计算/访存 `@SLOT` 与静态防护（`optimization/hip_gfx936_library.py`）**：覆盖 `ELEMENTWISE_MAIN_LOOP`、`SILU_MAIN_LOOP`、`SWIGLU_MAIN_LOOP`、`REDUCE_MAIN_LOOP`、`SOFTMAX_MAIN_LOOP`、`RMSNORM_STATS_REDUCE`、`LAYERNORM_STATS_REDUCE`、`RES_RMSNORM_STATS_REDUCE` 与 `GEMM_K_LOOP_SCHEDULE`（仅挂接 `make_mmac_gemm_v2_hip` 的 `reg_prefetch` 与 `double_buffer`，默认源码字节/语义不变；`make_mmac_gemm_kmaj_hip` 仍保持在 `SKELETON_CATALOG` 之外以确保 `vs Oracle` 公平归因）。`core` 上限 `8192` 字符、`epilogue` 保持 `4096` 字符；新增基于词法剥离注释/字符串的大括号配平与 `#define/#undef/#include` 拒绝。
2. **Gate 0 精准豁免（`optimization/hip_v7_preflight.py`）**：在不改动并行 Codex 修改中的 `optimization/hip_verifier.py` 前提下，通过 `preflight_hip_variant_v7` 复用共享 `_strip_cpp_comments_and_strings` 豁免 `__launch_bounds__(512/1024)` 与块线程 `constexpr` 常量误报，仍严格拦截真实张量维度硬编码。
3. **分层动作门控、抖动保护与审阅加固（`agent/hip_skeleton_agent.py`、`optimization/hip_multishape.py`）**：
   - `core` 槽位 `2` 次失败锁定、`epilogue` 槽位在 `skeleton_attempts >= 2`（GEMM）/ `>= 1`（其它）后解锁且 `1` 次失败锁定；晋升新骨架重置 `slot_failures`；`gate0_slot_locked` 在编译与尝试计数之前硬拦截（单独记入 `slot_locked_rejections`）；
   - 未晋升族 `>=1.50x` 高收益复核后仍 `unstable` 时，首次免计冷却且不污染 `tried_knobs`（`jitter_spared_retries`）；
   - Pareto `conflict_signal` 附带 `shape_dims`，免计冷却与槽位失败，并给予 `+4` 优化空间加权；未晋升族基础加权提升至 `+5`；
   - 全部 4 项 Important 与 5 项 Minor 审阅意见均已修复并通过回归（`portfolio=None` 审计安全返回 `GENERATION_FAILED`、`run_ablation_suite` 转发 `regime_mode`、未晋升族拆族持久化 `custom_splits`、拆族后重算父族 `best_geo_vs_g0`、`validate_custom_split` 提前 `ast.parse` 拦截非正除数、`hip_thesis_summary.py` 动态读取等轮次前缀）。
4. **单族自主分裂模式与独立 Pilot Holdout（`configs/hip_v7_pilot_holdout_v1.json`、`optimization/shape_registry.py`、`runner/task_registry.py`）**：新增 `--regime-mode single`（唯一根族 `all_shapes` 起步，`6R` 起、每拆 1 次 `+2R` 封顶 `12R`，支持 `ast.Mod` `%` 与父变体继承），独立注册 `hip_v7_pilot_holdout_v1.json`（5 题各 2 个未见形状 `H01`/`H02`，不触碰冻结 `paired_agent_holdout_v1.json`）。
5. **测试验证**：本地与 BW1000 远端 `unittest` 均为 **`32/32 OK`** + `py_compile` 清洁；BW1000 真实 DTK `hipcc` + Gate 2 核心槽位冒烟测试 **`10/10 PASS`**（首轮 5 组 + 新增 5 组，其中 `matmul_bias_silu_v1` `L02` 使用 `f32_mmac_lds_f16` 精确路径）。

### 15.2 全 10/10 算子双模型实卡对照（`results/hip_v7_core_slots_20261226/`，`20/20 PASS`）

> **汇总对比（`formal_performance_eligible=false`）**：
> - **`Qwen3.8-Flash-Next`（`v7`）**：整体 10 算子几何平均 vs PT **`4.1757x`**（较 `v6.1` `3.9152x` **`+6.7%`**），`>=1.5x` 达标 **`66/100 → 95/100`**，核心槽位 **`3/23`**，尾部槽位 **`0/0`**，请求/tokens：`230 / 869,642`。
> - **`gpt-6.2-sol` 高推理（`v7`）**：整体 10 算子几何平均 vs PT **`4.0371x`**（较 `v6.3` `3.9254x` **`+2.8%`**），`>=1.5x` 达标 **`66/100 → 89/100`**，核心槽位 **`5/43`**，尾部槽位 **`0/0`**（较 `v6.3` 的 `41` 次归零），请求/tokens：`217 / 916,625`。
> - **无 LLM Oracle 上限**：**`4.7349x`**（`59/100 → 98/100`）；两模型合计实现 **`8` 次真实 `core` `@SLOT` 净晋升**（横跨逐元素、归约、Softmax、矩阵乘 4 大算子族），并在 **`softmax_v1`（`Qwen3.8` `+21.0%`）** 与 **`reduce_sum_v1`（`gpt-6.2-sol` `+5.9%` 且 `H01/H02` 双超）** 两个算子上正面**超越无 LLM Oracle 上限**。

| # | 算子 | `Qwen3.8 v7` (`vs PT` / `c0→Opt`) | `gpt-6.2-sol v7` (`vs PT` / `c0→Opt`) | `Oracle` (`vs PT`) | `Core` 晋升 (`Q` / `G`) | `Epi` (`Q`/`G`) | 零调参 Holdout (`H01`/`H02`) |
|---:|---|---:|---:|---:|---:|---:|---|
| 1 | `add_relu_fp16_v1` | **`4.9569x`** (`1.87x c0`, `96.1%`) | `4.4350x` (`1.68x c0`, `86.0%`) | `5.1578x` | `0/5` / **`1/6`** | `0/0` / `0/0` | `Q:6.33/6.61x`；`G:6.32/6.61x` |
| 2 | `silu_fp16_dev_v1` | **`3.4732x`** (`1.61x c0`, `86.2%`) | `3.0078x` (`1.37x c0`, `74.7%`) | `4.0282x` | `0/8` / `0/8` | `0/0` / `0/0` | — |
| 3 | `swiglu_fp16_v1` | **`4.6738x`** (`1.80x c0`, `95.7%`) | `4.0705x` (`1.57x c0`, `83.4%`) | `4.8822x` | `0/1` / `0/7` | `0/0` / `0/0` | — |
| 4 | `reduce_sum_v1` | `1.8341x` (`1.85x c0`, `78.7%`) | **`2.4688x`** (`3.75x c0`, **`105.9%`**) | `2.3319x` | `0/0` / **`1/5`** | `0/0` / `0/0` | `Q:2.81/2.23x`；**`G:4.11/3.11x`**（双超 Oracle `3.34/2.83x`） |
| 5 | `softmax_v1` | **`4.4454x`** (`3.33x c0`, **`121.0%`**) | `3.0709x` (`1.93x c0`, `83.6%`) | `3.6730x` | **`2/3`** / `0/2` | `0/0` / `0/0` | — |
| 6 | `rmsnorm_v1` | `7.6062x` (`1.69x c0`, `68.8%`) | **`10.8856x`** (`1.53x c0`, **`98.4%`**) | `11.0611x` | `0/1` / `0/3` | `0/0` / `0/0` | — |
| 7 | `layernorm_compat_v1` | **`5.4062x`** (`2.24x c0`, `80.6%`) | `5.1609x` (`2.28x c0`, `76.9%`) | `6.7097x` | `0/1` / `0/2` | `0/0` / `0/0` | **`Q:8.47/7.97x`；`G:8.38/8.00x`**（双超 Oracle `8.37/7.90x`） |
| 8 | `residual_rmsnorm_v1` | **`10.7829x`** (`1.82x c0`, `87.3%`) | `10.6377x` (`1.89x c0`, `86.1%`) | `12.3569x` | `0/1` / `0/1` | `0/0` / `0/0` | — |
| 9 | `matmul_v1` | **`2.2518x`** (`5.27x c0`, `90.0%`) | `1.9241x` (`30.34x c0`, `76.9%`) | `2.5030x` | **`1/2`** / **`2/5`** | `0/0` / `0/0` | **`Q:2.16/2.85x`**（`H02` 超 Oracle `2.60x`）；`G:1.99/1.91x` |
| 10 | `matmul_bias_silu_v1` | **`2.4606x`** (`3.16x c0`, `86.6%`) | `2.4295x` (`2.94x c0`, `85.5%`) | `2.8400x` | `0/1` / **`1/4`** | `0/0` / `0/0` | `Q:2.14/3.02x`；`G:2.15/3.03x` |

**8 项真实晋升核心 `@SLOT` 改写机制归档**（均通过严格 Gate 0–3 校验）：
1. **`Qwen3.8 softmax_v1` R7/R11（`SOFTMAX_MAIN_LOOP`, `+11.0%` / `+73.9%` vs parent）**：在主归约循环内直调 `exp2f(x * 1.4426950408889634f)` 消除函数调用与分支开销（诚实注明：`_SLOT_METADATA` 描述中提供了通用 `gfx936 exp2f` 方向提示）。
2. **`gpt-6.2-sol reduce_sum_v1` R8（`REDUCE_MAIN_LOOP`, `+6.24%` vs parent）**：手动 `2×` 循环展开、并行预发两次 `uint4` 加载并解包后再顺序更新 FP32 累加器，在严格保序前提下提升 MLP 并推动整题及 `H01/H02` 全面超越无 LLM Oracle。
3. **`gpt-6.2-sol add_relu_fp16_v1` R8（`ELEMENTWISE_MAIN_LOOP`, `+5.91%` vs parent）**：预读 `uint4 ar[4], br[4]` 批量访存并在大流式族使用 non-temporal 访问，严守位精确 `atol=0`。
4. **`gpt-6.2-sol matmul_v1` R10/R11（`GEMM_K_LOOP_SCHEDULE`, `+10.64%` / `+4.54%` vs parent）**：自主将 `full_mn && aligned_ab` / `all_k_full` 判断外提出 `double_buffer` K 循环并配 `#pragma unroll 2`。
5. **`Qwen3.8 matmul_v1` R12（`GEMM_K_LOOP_SCHEDULE`, `+1.73%` vs parent）**：自主外提 `full_mn && aligned_ab` / `full_mn` 特化三条路径。
6. **`gpt-6.2-sol matmul_bias_silu_v1` R11（`GEMM_K_LOOP_SCHEDULE`, `+4.67%` vs parent）**：在 `reg_prefetch` K 循环上应用有界 `#pragma unroll 2` 暴露两轮预取/计算重叠。

\*注（透明披露失败重试）：`qwen38_prior/reduce_sum_v1` `seed=101`（`L04` 1 元素超 1 ULP）、`qwen38_single/add_relu_fp16_v1` `seed=101`（`6144` token 截断）与 `qwen38_prior/residual_rmsnorm_v1` `seed=101`（首轮生成未过）均已原样留档于 BW1000 并以 `seed=102` / `12288` token 补跑通过；`gpt-6.2-sol` 前期因 `HTTP 403 INSUFFICIENT_BALANCE` 中断的目录亦留档于 `.pre_topup_*`，恢复余额后全部一次跑通（12/12 `PASS`）。

### 15.3 多形状自主分族双模型对照（`--regime-mode single` vs `prior`，等轮次前缀 + 终点双口径）

| 算子 | 模型 | 模式 | 轮次 | 自主分族数 | 等轮次前缀 `vs c0` | 终点 `vs c0` | 终点 `vs PT` | Holdout (`H01`/`H02`) |
|---|---|---|---:|---:|---:|---:|---:|---|
| `add_relu_fp16_v1` | `Qwen3.8` | `prior` | `8R` | `0` | `1.8350x` (@`8R`) | `1.8665x` | `4.9569x` | `6.33x` / `6.61x` |
| `add_relu_fp16_v1` | `Qwen3.8` | `single` | `6R` | `0` | `1.8933x` (@`8R`) | **`1.9039x`** | **`5.0797x` (`98.5%` Oracle)** | `6.32x` / `4.65x` |
| `add_relu_fp16_v1` | `gpt-6.2-sol` | `prior` | `10R` | `1` | `1.6665x` (@`10R`) | **`1.6757x`** | **`4.4350x`** | `6.32x` / `6.61x` |
| `add_relu_fp16_v1` | `gpt-6.2-sol` | `single` | `6R` | `0` | `1.0000x` (@`10R`) | `1.0083x` | `2.6285x` | `2.12x` / `2.85x` |
| `reduce_sum_v1` | `Qwen3.8` | `prior` | `9R` | `0` | `1.8198x` (@`9R`) | **`1.8475x`** | **`1.8341x` (`8/10`)** | `2.81x` / `2.23x` |
| `reduce_sum_v1` | `Qwen3.8` | `single` | `6R` | `0` | `1.0000x` (@`9R`) | `0.9864x` | `0.9720x` (`1/10`) | `0.84x` / `0.73x` |
| `reduce_sum_v1` | `gpt-6.2-sol` | `prior` | `9R` | `0` | `3.7190x` (@`9R`) | **`3.7535x`** | **`2.4688x` (`10/10` 超 Oracle)** | **`4.11x` / `3.11x`** |
| `reduce_sum_v1` | `gpt-6.2-sol` | `single` | `6R` | `0` | `1.0000x` (@`9R`) | `1.0020x` | `0.9664x` (`1/10`) | `0.67x` / `0.79x` |

### 15.4 诚实总结

1. **分层门控与核心槽位彻底验证成功（G1/G2 均已兑现）**：全部 `24/24` 次运行 **`epilogue_slot_attempts = 0`**；双模型合计取得 **`8` 次真实 `core` `@SLOT` 净晋升**（横跨 4 大算子族），两模型总体均值双双刷新历史新高（**`Qwen3.8`: `4.1757x` / `95/100`**，**`gpt-6.2-sol`: `4.0371x` / `89/100`**），并分别在 **`softmax_v1`（`+21.0%`）** 与 **`reduce_sum_v1`（`+5.9%`）** 上正面超越无 LLM Oracle 上限（`gpt-6.2-sol` `matmul*` 与 `rmsnorm` 较 `v6.3` 分别暴涨 **`+27.1%` / `+29.6%` / `+23.3%`**）。
2. **双模型一致证伪了“纯单组起步替代异构先验分族”的假设（G3 清晰边界）**：4 组 `single` 运行中 `0/4` 触发自主拆族，尤其在异构 `reduce_sum_v1` 上两模型均因 6/6 全形状抖动停滞在 `0.97x PT`（而同模型 `prior` 分别达 `1.83x` / `2.47x` 超 Oracle）；说明**结构化先验分族对异构归约/矩阵乘不可或缺**，后续应研究“粗先验起步 + 异常子集自动隔离重测”，而非完全放弃先验分族。
3. **诚实保留的后续研究点**：① 全部结果仍属开发评测（`formal_performance_eligible=false`），未开展多窗正式冻结验收；② `silu_fp16_dev_v1` 核心槽位两模型均为 `0/8`（各 `4` 次 `gate1_compile`），需改进 `SILU_MAIN_LOOP` 变量/内置函数提示；③ `tall_narrow` 族在 `Qwen3.8` `rmsnorm_v1`（`9.02x → 7.61x` 跨种子波动）与 `reduce_sum_v1` 上仍受短核抖动影响。

## 16. HIP-Forge v8 系统级升级与 Qwen3.8 全流程实证（2026-12-28）

本节记录 HIP-Forge v8 在独立分支 `feature/hip-forge-v8`、BW1000 隔离目录 `/home/ubuntu/tmp/hip-forge-v8-20261227/` 上的 Qwen3.8-Flash-Next 全流程结果。模型端点固定为 `http://127.0.0.1:8003/v1`，Cards 0–3 全程禁用，补缺和 Track B Oracle 使用 Card 5、CPU 112，原生启动器门禁 `HLK_FORBID_CTYPE_FALLBACK=1` 保持开启。`formal_performance_eligible=false`。

### 16.1 口径 A 主表

口径 A 保持 v7 同骨架和 `configs/thesis_dev_v2_shapes.json`，不启用 extended catalog。十个算子全部完成最终审计，结果为 `10/10 PASS`，几何平均相对 PyTorch 为 **4.047085x**，核心 `@SLOT` 命中率为 `8/22=0.363636`，共记录 20 个正式 Holdout H01/H02 路由。各算子明细、unstable 轮次和 Holdout 数量见归档 `流程/实施证据/hip_v8_qwen_freeze_v1/REPORT.md` 与 `summary.json`。

历史对照只作为结果解释，不代表本轮调用外部模型。v8 Qwen 4.047085x 相对 v2 Qwen3.8 3.7070x 提升 0.340085x，相对 v2 gpt-6.2-sol 4.0290x 提升 0.018085x，相对 v7 dev 4.1757x 低 0.128615x。该差异应结合本轮环境、轮次和收据独立解释，不能混合冻结口径。

### 16.2 L3 靶向与 L5 消融

L3 三个靶向算子均 PASS。SiLU 从 targeted 3.5678x 到最终 3.7116x，Softmax 从 3.0760x 到 3.1928x，SwiGLU 从 4.5337x 回落到 4.1032x，说明靶向阶段收益不会自动转化为全量最终均值。

L5 使用 seed 101/102/103、skill_off/skill_on、t=4.303 的 N=3 统计。18 个收据中 15 个 PASS，3 个 `GENERATION_FAILED` 收据原样保留。skill_on 在 SiLU 和 Softmax 上压缩了方差，但均值低于 skill_off。ReduceSum 的补跑仍暴露生成失败，不能把缺失结果填成成功或美化均值。

### 16.3 口径 B 矩阵乘专题

口径 B 显式启用 `--enable-extended-catalog`，并为 `matmul_v1`、`matmul_bias_silu_v1` 分别生成独立 Oracle-v8-ext。两项代理实测均 PASS，独立 Oracle 均落盘 `deep_opt_result.json`、`sweep_summary.json` 和 `oracle_metadata.json`。Track B 不计入口径 A 总表。M04/L03/L04 的专项收益和代理/Oracle 对照见归档报告 Table 4。

### 16.4 失败、补跑与安全收口

Track A `reduce_sum_v1/seed2026-a1` 原始缺失以 `seed2027-a2` 补跑并 PASS，a1 保留。Track B `matmul_v1/seed2026-a1` 的实卡 VMFault 保留，`seed2027-a2` PASS。`matmul_bias_silu_v1` 首次目录因隔离工作目录缺少 shape spec 的基础设施错误保留，随后以 seed+1 在正确 repo 根目录补跑并 PASS。所有这些过程记录均未覆盖旧收据。

独立密钥扫描为 0 hits，campaign/request 收据未发现 gpt-6.2-sol 或外部端点调用，`manifest.sha256` 可在归档目录独立复算并通过。BW1000 Cards 4–7 已回归空闲。分支尚未合入 main，等待人工审核。

## 17. HIP-Forge v9 深度优化与终版双模型正式冻结实证

**2026-12-29 结论**　两组共通过 17/20 题，取得 34/40 个 Holdout 观测，single 通过 2/4 题。两组缺失的算子不同，禁止用已通过子集的均值给模型排名。十题几何均值均缺测，保留 `formal_performance_eligible=false`。

### 17.1 BW1000 微基准与优化依据

[硅片探针原始数据](../流程/实施证据/hip_v9_qwen_opt_v1/probe_v9_silicon.json)记录 BW1000_H、gfx936。以下数据用于提出优化假设，算子成绩由完整调用决定。

|探针|观测|解释与限制|
|---|---|---|
|A · rocBLAS|按 M/N/K，128/2048/512、512/512/512、1024/1024/1024、4096/512/4096 分别为 1.038、3.808、6.996、8.779 TFLOP/s|形状显著影响吞吐。D05 双 FP16 精度见证仍为 not_claimed。|
|B · 指数与倒数|expf+除法 146.080 μs，exp2f+除法 145.921 μs，exp2f+rcp 145.760 μs，同核对照 146.081 μs|最快与原版相差 0.320 μs，同核差值 0.321 μs，无法据此判定指令替换有稳定收益。|
|C · 并行粒度|Add+ReLU L04 在 256 线程、每线程 2 项时为 81.440 μs。LayerNorm L03 每块 2 行为 56.001 μs，Softmax L03 每块 1 行为 75.840 μs|两项归一化探针改为每块 8 行后分别为 80.960 和 87.361 μs，需按形状选择工作量。|

[Roofline 实现](../optimization/hip_roofline.py)以逻辑字节数除以耗时估算有效带宽，参照 1226 GB/s。矩阵另按精度计算相对算力上限，两项取较高者估算利用率。探针 C 的 982.32 GB/s 约为该带宽参照的 80.1%。按 80 CU 估计 grid 尾波效率 `G / (80 × ceil(G/80))`，例如 81 块仅为 50.6%。该值描述分批装填，不能代替动态 occupancy 或实测 HBM 流量。

### 17.2 独立预实验与扩展搜索

[预实验报告](../流程/实施证据/hip_v9_qwen_opt_v1/REPORT.md)的 Qwen Track A 通过 10/10，几何均值 4.1209×。该批与终版分开统计。预实验旧表 2 的部分算子标签取自目录层级，Opt 列有空值，核查时应使用对应 trajectory 的分组耗时。下表只纳入计划中确实开启 `on_stagnation` 的六次运行及历史关闭臂，按通过样本计算 vs PyTorch。

|算子|关闭臂首试|关闭臂均值 ± 样本标准差|停滞触发首试 / 含补跑|停滞触发含补跑均值 ± 样本标准差|
|---|---:|---:|---:|---:|
|SiLU|3/3|3.6197 ± 0.0979|3/3 · 3/3|3.8512 ± 0.1739|
|Softmax|缺测|—|2/3 · 3/3|3.3487 ± 0.1622|

**2026-12-29 复核更正**　[复算入口](../scripts/audit_qwen_stability.py)同时核对臂目录、实际种子和运行计划。历史汇总在种子目录递归选取最近一次通过记录，混入两份标为 skill_on、实际设置为 off 的运行。指定关闭臂的 SiLU 三次为 3.5186×、3.7140×、3.6264×。按三对同种子计算，停滞触发相对关闭的几何平均增益为 6.35%，两组算术均值之比提高 6.40%。小样本观察不足以证明跨任务稳定收益。Softmax 关闭臂没有可核查收据，不能按失败计数。开启臂的第三组首试生成失败，补跑通过，无同种子对照。旧归档保留用于追溯。

轨迹回放中原策略注入 77/95 轮。若仅在同一分族连续两轮未晋升后开放提示，6/95 轮符合条件。回放沿用已发生的动作和结果，不估计新策略的实际性能。

|Track B · Oracle-v9-ext|主集 vs PyTorch|主集 vs G0|H01 vs PyTorch|H02 vs PyTorch|kmaj 保留/尝试|split_k 保留/尝试|
|---|---:|---:|---:|---:|---:|---:|
|[MatMul](../流程/实施证据/hip_v9_qwen_opt_v1/track_b/oracle_v9_ext_holdout/matmul_v1/deep_opt_result.json)|2.6573|5.1569|2.6753|2.6724|0/123|0/48|
|[MatMul+Bias+SiLU](../流程/实施证据/hip_v9_qwen_opt_v1/track_b/oracle_v9_ext_holdout/matmul_bias_silu_v1/deep_opt_result.json)|3.1176|4.4101|3.5031|2.8548|0/63|0/0|

两题均已物化 H01/H02。扩展搜索没有保留上述新变体，Oracle 结果只作独立参照。

### 17.3 冻结版本、缺测与复核

- [协议记录](../流程/实施证据/hip_v9_final_freeze_20261229/protocol_record.json)的 git_head 为 unknown。独立比对标签 `v9-final-freeze`（ed366d3）与记录中 9 个核心文件、协议及 3 个形状/分族配置的 SHA-256，全部相符。协议登记 10 个任务契约。标签后仅外围编排与测试变更，收尾审计使用 7d6ae93 的审计逻辑，经标准输入在隔离仓库执行，保留原部署脚本。
- [健康探针](../流程/实施证据/hip_v9_final_freeze_20261229/health_probe.json)记录 S01 最大中位数 2.8171 μs，Card 5 相对 IQR 6.60%，Card 6 A/A 差异 6.28%，各有一项超过 4%。探针返回 passed，双卡条件未通过。30 份计划全部绑定 Card 5 / 0000:b8:00.0 / CPU 112。保留噪声风险，不能据此签署正式性能。
- Qwen prior ReduceSum 的 a1 留存 NO_AUDIT，无最终轨迹。a2 的四次生成中三次 L04 精度失败（最大误差 1.52588e-05），一次启动预检失败。single 同题 a2 通过，不能替代 prior。
- GPT prior MatMul a1 在第 10 轮 judge 请求遇 HTTP 503，a2 在生成阶段遇 503。融合矩阵题及两题 GPT single 的 a1、a2 均在生成阶段遇 503。八次中断均无终态轨迹，不能判作内核精度失败。所有缺项都已用完一次补跑。
- [审计汇总](../流程/实施证据/hip_v9_final_freeze_20261229/summary.json)的 attempts 索引全部 30 次尝试及日志哈希。远端 `/home/ubuntu/tmp/hip-v9-final-freeze-20261229/runs/` 保留原日志、失败目录与 13,289 项清单，清单 SHA-256 为 `a9c51a06eb689bcc451f322eefe999e4360bf509c637213c2b846b073a776c13`。本地[独立清单](../流程/实施证据/hip_v9_final_freeze_20261229/manifest.sha256)只覆盖 109 个精选文件。两端校验失败和凭据扫描命中均为 0。

### 17.4 终版四表与结论

[原始四表](../流程/实施证据/hip_v9_final_freeze_20261229/REPORT.md)中，主集 Qwen 85/90、GPT 80/80 个已测形状达到 1.5×，core 晋升分别为 2/16、2/19。Holdout 中分别有 17/18、16/16 达标。Qwen MatMul H01 从 64.618 μs 降至 24.729 μs，仍慢于 PyTorch 的 21.437 μs。唯一可配对的 Qwen Add+ReLU 在 single 下提高约 6.6%，不足以推广到其余三对。

仅统计 PASS。未完成十题的整组几何均值留空。Track B 单列，formal_performance_eligible=false。
请求与 Token 只覆盖 PASS 账本，未计入失败及中断开销。

#### Table 1 · prior 主组

|模型|算子|状态|vs PyTorch|vs G0|≥1.5×|<1×|core 晋升/尝试|epilogue 晋升/尝试|抖动轮|请求|Token|
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|qwen38|add_relu_fp16_v1|PASS|4.8948|1.5773|10|0|0/1|0/0|3|17|71716|
|qwen38|silu_fp16_dev_v1|PASS|3.6798|1.1849|10|0|0/1|0/0|3|21|99949|
|qwen38|swiglu_fp16_v1|PASS|4.7364|1.5751|10|0|0/1|0/0|0|26|126444|
|qwen38|reduce_sum_v1|GENERATION_FAILED|—|—|—|—|—|—|—|—|—|
|qwen38|softmax_v1|PASS|3.9717|2.8649|10|0|0/1|0/0|0|20|113428|
|qwen38|rmsnorm_v1|PASS|7.7705|1.6512|10|0|0/2|0/0|3|20|85912|
|qwen38|layernorm_compat_v1|PASS|6.1722|1.8983|10|0|0/1|0/0|1|21|107433|
|qwen38|residual_rmsnorm_v1|PASS|8.8256|1.4269|10|0|0/3|0/0|3|25|130257|
|qwen38|matmul_v1|PASS|1.8688|4.4085|7|0|1/4|0/0|0|23|137815|
|qwen38|matmul_bias_silu_v1|PASS|2.5513|3.3022|8|0|1/2|0/0|0|25|134083|
|gpt62sol|add_relu_fp16_v1|PASS|5.1508|1.6063|10|0|1/3|0/0|0|17|76834|
|gpt62sol|silu_fp16_dev_v1|PASS|3.6077|1.4009|10|0|0/1|0/0|4|25|115116|
|gpt62sol|swiglu_fp16_v1|PASS|4.8977|1.5665|10|0|0/3|0/0|1|21|96204|
|gpt62sol|reduce_sum_v1|PASS|2.2522|1.9912|10|0|1/4|0/0|0|21|109245|
|gpt62sol|softmax_v1|PASS|3.5097|1.6173|10|0|0/3|0/0|0|19|113506|
|gpt62sol|rmsnorm_v1|PASS|9.1186|1.6933|10|0|0/2|0/0|3|19|88416|
|gpt62sol|layernorm_compat_v1|PASS|4.8633|2.0595|10|0|0/2|0/0|3|19|96014|
|gpt62sol|residual_rmsnorm_v1|PASS|12.816|1.1307|10|0|0/1|0/0|2|19|84250|
|gpt62sol|matmul_v1|NO_TRAJECTORY|—|—|—|—|—|—|—|—|—|
|gpt62sol|matmul_bias_silu_v1|NO_TRAJECTORY|—|—|—|—|—|—|—|—|—|

|模型|完成率|算子加速比算术均值 ± 样本标准差|≥1.5× 形状|<1× 形状|抖动轮|请求|Token|
|---|---:|---:|---:|---:|---:|---:|---:|
|qwen38|90%|4.9412 ± 2.3004|85|0|13|198|1007037|
|gpt62sol|80%|5.7770 ± 3.4843|80|0|13|160|779585|

#### Table 2 · 正式 Holdout

各列按 G0 / Opt / PyTorch（μs） / vs G0 / vs PyTorch 排列。横线表示缺测。G0 与 Opt 分别来自两次评测的 g0_median_us，vs G0 用两次中位数相除，vs PyTorch 取优化评测原值。

|算子|形状|Qwen|GPT|
|---|---|---|---|
|add_relu_fp16_v1|H01|9.651 / 4.431 / 27.987 / 2.1781 / 6.3163|8.965 / 4.409 / 27.964 / 2.0333 / 6.3423|
|add_relu_fp16_v1|H02|40.685 / 18.781 / 123.665 / 2.1663 / 6.5847|40.035 / 27.683 / 123.905 / 1.4462 / 4.4759|
|silu_fp16_dev_v1|H01|9.569 / 5.79 / 22.755 / 1.6527 / 3.9302|10.283 / 7.164 / 22.443 / 1.4354 / 3.1326|
|silu_fp16_dev_v1|H02|40.991 / 21.144 / 108.462 / 1.9387 / 5.1296|41.022 / 21.129 / 107.767 / 1.9415 / 5.1004|
|swiglu_fp16_v1|H01|8.879 / 4.979 / 20.729 / 1.7833 / 4.1629|8.177 / 4.98 / 20.665 / 1.642 / 4.1496|
|swiglu_fp16_v1|H02|120.327 / 69.812 / 371.024 / 1.7236 / 5.3146|119.692 / 69.076 / 371.069 / 1.7328 / 5.3719|
|reduce_sum_v1|H01|—|16.024 / 4.67 / 14.117 / 3.4313 / 3.0229|
|reduce_sum_v1|H02|—|19.239 / 5.597 / 17.07 / 3.4374 / 3.0497|
|softmax_v1|H01|75.148 / 14.944 / 84.192 / 5.0286 / 5.6337|35.842 / 30.773 / 84.23 / 1.1647 / 2.7372|
|softmax_v1|H02|98.004 / 23.155 / 132.656 / 4.2325 / 5.729|75.968 / 54.055 / 132.681 / 1.4054 / 2.4546|
|rmsnorm_v1|H01|40.571 / 13.083 / 154.817 / 3.101 / 11.8334|42.539 / 10.709 / 154.747 / 3.9723 / 14.4505|
|rmsnorm_v1|H02|41.481 / 20.88 / 237.687 / 1.9866 / 11.3836|53.751 / 16.989 / 238.593 / 3.1639 / 14.0441|
|layernorm_compat_v1|H01|30.078 / 11.855 / 78.59 / 2.5372 / 6.6291|47.317 / 11.852 / 82.136 / 3.9923 / 6.9304|
|layernorm_compat_v1|H02|53.298 / 18.368 / 144.373 / 2.9017 / 7.8602|67.781 / 18.318 / 142.533 / 3.7002 / 7.781|
|residual_rmsnorm_v1|H01|45.612 / 17.778 / 240.803 / 2.5656 / 13.545|18.883 / 15.644 / 239.838 / 1.207 / 15.3313|
|residual_rmsnorm_v1|H02|49.518 / 26.059 / 381.061 / 1.9002 / 14.6229|47.544 / 25.31 / 381.723 / 1.8785 / 15.0821|
|matmul_v1|H01|64.618 / 24.729 / 21.437 / 2.613 / 0.8669|—|
|matmul_v1|H02|139.41 / 17.116 / 46.45 / 8.145 / 2.7139|—|
|matmul_bias_silu_v1|H01|58.303 / 22.409 / 48.412 / 2.6018 / 2.1604|—|
|matmul_bias_silu_v1|H02|268.247 / 37.116 / 118.075 / 7.2273 / 3.1813|—|

#### Table 3 · 负对照

每格为 vs PyTorch 几何均值 / 达标形状 / 拆族次数 / 抖动轮。仅同题两臂均通过时可配对。

|模型|算子|prior|single|
|---|---|---|---|
|qwen38|add_relu_fp16_v1|4.8948 / 10 / 0 / 3|5.2184 / 10 / 1 / 1|
|qwen38|reduce_sum_v1|GENERATION_FAILED|2.1354 / 9 / 0 / 1|
|gpt62sol|add_relu_fp16_v1|5.1508 / 10 / 0 / 0|NO_TRAJECTORY|
|gpt62sol|reduce_sum_v1|2.2522 / 10 / 0 / 0|NO_TRAJECTORY|

#### Table 4 · 跨代十题几何均值（vs PyTorch）

|版本|Qwen|GPT|
|---|---:|---:|
|v2 冻结|3.7070|4.0290|
|v7 开发态|4.1757|4.0371|
|v8 Qwen|4.047085|—|
|v9-final-freeze|—|—|

secret_scan_hits = 0

## Qwen3.8 稳定性开发验证 · 2026-12-29

[实测报告](../流程/实施证据/hip_forge_qwen_stability_20261229/REPORT.md) · [方案](../docs/superpowers/plans/2026-12-29-hip-forge-qwen-stability.md)。独立分支 `feature/hip-forge-qwen-stability`，未变更冻结主表。RMSNorm、Residual RMSNorm 和 MatMul 的六个变更形状全部通过独立确认，主集 ≥1.5× 仍为 27/30，Holdout 为 5/6。ReduceSum 分层补偿通过生成验证，仅为工程对照。模型修复首个请求超时，未重试。

按冻结父版分族，仅替换通过同卡筛选且能唯一映射的历史实现。三次独立 A/B 的变更形状加速范围为 1.1975–2.2701×。相对 PyTorch，三题单次整题几何平均依次从 7.6341、8.8364、1.8772 提升至 8.2943、9.8770、1.9977。MatMul H01 仍为 0.8671×。保留原路由作对照，新增形状需独立验证。

## Qwen3.8 深入优化与冻结设计 · 2026-12-30

[实测报告](../流程/实施证据/hip_forge_qwen_deep/REPORT.md) · [冻结实验方案](../docs/superpowers/plans/2026-12-29-hip-forge-qwen-stability.md)

本轮通过非整除尾块分派将 MatMul 主集几何平均从 2.0086× 提升至 2.3699×，已知 H01 从本轮对照的 0.8635× 提升至 2.3042×。上节的 0.8671× 属于上一轮观测。融合长 K 只在 L04 确认收益，归约向量化只在 M04 通过独立确认。

三题主集共 21/30 达到 1.5×。ReduceSum 主集三形状及两个已知留出均低于 1×。冻结设计以新盲集完整调用的配对比率为主终点，单列已知形状回归和模型能力。新盲集尚未签署，当前不报告十题新均值。

## 十题已知形状冻结前验收 · 2026-12-30

[验收报告](../流程/实施证据/hip_forge_qwen_freeze_admission/REPORT.md) · [预登记方案](../docs/superpowers/plans/2026-12-29-hip-forge-qwen-stability.md)

将长归约 `L03` 末三级延后补偿确认组合并入锁定源码库后，在 BW1000 Card 5 / CPU 112 以零新增模型请求执行十算子双臂已知集验收（40 次全量评测 + 24 份哨兵 A/A）。锁定组合主集达标 **97/100 ≥1.5×**、**0/100 <1×**、已知留出 **20/20 ≥1.5×**，十题等权几何平均 **4.3224×**（同卡 `v9-opt` 对照 **4.0986×**、89/100）。但 `silu_fp16_dev_v1` `L04` 哨兵 A/A 最大相对 IQR 为 4.16%（略超 4% 上限），按不择优补跑原则保留原收据并阻断全量五窗口确认，正式新盲测仍待独立保管人与审核人签署，当前保持 `formal_performance_eligible=false`。
