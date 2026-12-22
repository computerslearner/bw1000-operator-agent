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
