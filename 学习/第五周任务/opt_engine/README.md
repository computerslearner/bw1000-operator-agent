# BW1000 (`gfx936`) 双后端算子优化工程底座（`opt_engine`）

本模块是第五周在完成正确性底座（P1–P5）和三段式微扫/合成架构后，针对“**正确性达标但高收益难出、负优化频发**”五大根因搭建的统一共享优化底座，同时服务于 `ReduceSum结构优化` 与 `MMAC矩阵乘优化`。

---

## 一、核心模块与工程分工

| 模块 | 职责 | 解决的痛点 |
|---|---|---|
| [gfx936_microarch.py](gfx936_microarch.py) | 精简 `gfx936` 微架构规格卡（`< 700 B`）：`80 CU × 4 SIMD`、`wave64`、`VGPR` 驻留阶梯、`SGPR` 限额（104）、**真机实证 `agpr_supported=False`（`v_mmac` 直接用 VGPR 累加）**、`64 KiB LDS / 32 banks`、`~4 µs` 派发底噪 | 消除此前模型 `SGPR`/`AGPR` 认知盲区与 VGPR 阶梯误判 |
| [isa_analyzer.py](isa_analyzer.py) | 调用 `hipcc -S --cuda-device-only --offload-arch=gfx936` 提取 8 项核心指令级指标（`VGPR/SGPR/AGPR/scratch`、128b/64b/32b/16b 全局与 LDS 读写分布、`v_mmac`、`wave64 shuffle`、`s_barrier/s_waitcnt` 与自动告警；完整 `.s` 仅落盘不进模型上下文） | 直接补齐 `hipprof` 相对 NCU 缺失的指令级视角（如精准抓出 MMAC `64/68` 条 16-bit `ds_read_u16` 与 `128` 条 16-bit C 写回） |
| [pmc_collector.py](pmc_collector.py) | 三联 `hipprof`（`--pmc` + `--pmc-read` + `--pmc-write`）采集与去噪视图：剔除 `PID/handle/queue` 及 PyTorch 初始化核，聚合 9 项核心指标与 **`l2_read_amplification`** | 填补此前缺失的真实 L2 读写流量（KB）并大幅压缩无效上下文噪音 |
| [bottleneck_analyzer.py](bottleneck_analyzer.py) | 依据 `gfx936` 静态硬件模型、ISA 指标与三联 PMC，输出结构化瓶颈分类及精简 **`diff_parent_vs_candidate`** 父/候差分诊断卡（`< 1.4 KB`） | 杜绝模型在发射底噪区盲目拆分、VGPR 满载时盲目扩 tile，或凭原始数字算错因果 |
| [aa_guard.py](aa_guard.py) | 抗噪声同卡 A/A 稳定性硬闸门（`max_aa_d=0.03`、`max_rel_iqr=0.10`、自动冷却重试 3 次，持续不稳定直接 `AAUnsafeError` 中止） | 彻底杜绝瞬时干扰导致 `aa_d=2.439 / gate_g=7.31` 污染整轮基准 |
| [hip_direct_backend.py](hip_direct_backend.py) | 原生 HIP C++ 零包装后端（自动锁定 `PYTORCH_ROCM_ARCH=gfx936`、`at::cuda::getCurrentCUDAStream()`、`load_inline` 编译缓存），内置 FP32 ReduceSum（16 B 对齐剥离 + `float4` + `wave64 __shfl_xor` + 高窄 Multi-Row MLP）与 FP16 MMAC（`A_lds` 零读冲突步长 + XOR-swizzled `B_lds` + `union` 128-bit `uint4 C_epi` + 单缓冲 `REG_PF`） | 突破 TileLang-Hygon 0.1.12 编译器天花板，在 ReduceSum 上 10/10 反超 PyTorch，在 MMAC `2048³` 上达 **`129 µs` 核时 / `133.4 µs` 墙钟（`1.43×` vs 父版）** |
| [roofline_router.py](roofline_router.py) | **Agent v2 Pillar 1**：Roofline + 同卡库剩余空间路由器，自动区分 `NEAR_PHYSICAL_CEILING`（停止浪费预算）、`PARAM_OR_DISPATCH_TUNE` 与 `ALGO_REWRITE_REQUIRED`（`gap >= 1.5×` 强制触发算法级源码重写） | 解决“该换算法时仍在调 tile 参数”的结构性盲区 |
| [algo_patterns.py](algo_patterns.py) | **Agent v2 Pillar 3**：面向 `gfx936` 的按需算法模式卡库（每次仅召回 1–2 张 `<1 KB` 卡：`split_k_gemm`、`stream_k_persistent`、`lds_xor_swizzle_write_read`、`gfx9_mmac_pingpong_sched`、`warp_shuffle_epilogue`、`multirow_wave_mlp`、`online_softmax_flash`） | 不灌大段教材却能精准供给纯算法蓝图与 `gfx936` 硬件约束（含 `vL1D` 跨 CU 非一致性铁律） |
| [hip_sandbox.py](hip_sandbox.py) | **Agent v2 Pillar 2**：自由原生 HIP C++ 源码合成与廉价自修复沙箱（防作弊静态门禁 + 零行号偏移 `bdir/cuda.hip` 报错抽取 + 2-seed 首错坐标/模式诊断 + 自动 `gfx936` ISA + 快速交错测速，与正式三窗预算解耦） | 打破“模板舒适区”，让模型真正编写/修改原生 `.hip` 源码并自主看报错自修复 |
| [evolution_archive.py](evolution_archive.py) | **Agent v2 Pillar 4**：多代源码演化精英池（保存各代已验证 `.hip` 节点、冠军追踪、`falsified_routes` 黑名单与 `<800 B` 摘要） | 从线性 2 候选升级为多代源码演化搜索 |
| [hip_primitives.cuh](hip_primitives.cuh) | **Agent v3 可组合微架构原语头**：固化经 BW1000 实测 0.00% LDS 冲突、0 B 溢出的底层积木（`a_lds_idx_bk32` / `a_lds_idx_bk64`、`b_swizzle_0bc`、`swizzle_cta`、`warp_shuffle_store_c_fp16`、`warp_shuffle_store_w_fp32`、`splitk_reduce_vec4_kernel`） | 解决强基线上 LLM 手写 200 行位运算索引易错、一次正确率低的问题 |
| [hip_source_agent.py](hip_source_agent.py) | Agent v2/v3 自主自由源码演化主入口（含独立进程 `--worker-sandbox` / `--worker-formal-time` / `--worker-profile`、首代单机制补丁护栏与种子核 [seed_kernels/](seed_kernels/)） | 端到端检验“模型自己改源码实现纯算法与微架构跃迁” |

---

### Agent v2/v3 实机试点与 H2 统一纯 HIP 后端成果

1. **Pilot 1 v2（`S2_narrow 64×1024×512`，`HCU[6] 0000:bf:00.0`）**：落地 AMD `gfx936` `vL1D` 跨 CU 非一致性规则与单因素第 1 代演进纪律后，Agent **零模板第 1 次即自主合成出正确的两阶段 Split-K HIP C++ 内核（`N1`，`BM=64, BN=32, BK=32, SPLIT_K=8` → `128 blocks`）**，三独立进程配对 **`['gain','gain','gain']`**（`aa_d=0.00237, g=3.00%`, `max_abs_err=2.44e-4`, `0` 异常）：端到端 **`30.963 → 13.421 µs`（`2.259–2.307×` vs base、`2.03×` 快于 TileLang `C2`）**，核时 **`41.0 → 12.0 µs`（`3.42×`）**，`VGPR=39, SGPR=20, scratch=0, 0 ISA flags`。
2. **Agent v3 升级 + Pilot 2 `2048³` 首次正收益突破（`HCU[4] 0000:86:00.0`）**：
   - 新增 [hip_primitives.cuh](hip_primitives.cuh) 可组合原语、`isa_analyzer.py` 精确 `blocks_per_cu` / `vec4_128b_ratio` / `s_waitcnt` 交错密度审计、`hip_sandbox.py` `16×16` 坐标 + `tail_k16_probe` 显微镜诊断，以及首代单机制局部补丁规则；
   - 同基线复测 `2048³`：**Gen 1 (`N1`) 一次编译通过、一次验对通过**，端到端 **`131.11 → 120.34 µs`（131.0 → 142.8 TF，+8.95%）**，LDS Bank Conflict **`13.80% → 3.11%`**，打破此前 v2 0/6 与 0/4 回退僵局；Gen 2 `tail_k16_probe` 精准定位预取双倍累加根因。
3. **H2 统一纯 HIP 后端（`generate_hip_mmac_h2_source`，`HCU[4] 0000:86:00.0`）**：将 2-Kernel Split-K、零分支 `BK=16` 尾步、`64×64×64 (4 blk/CU)` 与 `128×128×32 REG_PF (2 blk/CU, 0.00% BC, 89.2% L2 hit)` 统一进纯 C++ 分派器，14/14 正确性通过、`max aa_d = 0.00237`，三独立进程配对 **10/10 全胜 H1（1.06×–3.95×）**，`2048³` 达 **`110.67 µs`（155.2 TF）**，`L4_large_rect` 达 **`165.1 TF`（1.86× 快于 `torch.mm`）**，`M3_tall` **`1.80×` 快于 `torch.mm`**。23/23 `opt_engine` 单元测试全过（全周 57/57 全过）。

---

## 二、BW1000 HCU4（`0000:86:00.0`）双后端实机验证基准

### 1. ReduceSum（FP32，含非 4 整除尾列 `4097` 与大带宽负载）

| 形状与负载区间 | TileLang 父版 (µs) | **HIP-Direct (`float4` + `wave64`) (µs)** | 同卡 PyTorch (µs) | 相对父版 | 相对 PyTorch | 有效带宽 |
|---|---:|---:|---:|---:|---:|---:|
| `R05 (1×4097)` | 9.51 | **5.51** | 8.05 | **`1.73×`** | **`1.46×`** | 3.0 GB/s |
| `R06 (128×4097)` | 9.87 | **5.67** | 12.12 | **`1.74×`** | **`2.15×`** | 369.7 GB/s |
| `R07 (4×16384)` | 9.95 | **5.70** | 10.54 | **`1.75×`** | **`1.93×`** | 46.0 GB/s |
| `4096×4096`（64 MB） | 56.13 | **50.16** | 59.08 | **`1.12×`** | **`1.18×`** | **1337.9 GB/s** |
| `1024×16384`（64 MB） | 57.57 | **56.05** | 60.43 | **`1.03×`** | **`1.08×`** | 1197.3 GB/s |
| `256×32768`（32 MB） | 37.62 | **35.86** | 45.99 | **`1.05×`** | **`1.28×`** | 935.7 GB/s |

> 因果消融实测：在 `R07 (4×16384)` 上同配置 `float4` vs `scalar` 为 `7.11 µs` vs `16.78 µs`（单因素 **`2.36×`**）；在 `256×32768` 上为 `36.62 µs` vs `56.50 µs`（单因素 **`1.54×`**）。

### 2. MMAC GEMM（FP16→FP32→FP16，含 `K % 32 != 0` 尾块）

| 后端与代表配置 | `1024³` (µs / vs 父版) | `2048³` (µs / vs 父版 / TFLOP/s) | 硬件定位与结论 |
|---|---|---|---|
| **TileLang 高阶通道**（`C1` 自动合成：`64×64×32` / `128×256×32` + `swizzle`） | **`42.29` (`1.07×`)** | **`165.57` (`1.15×` / `103.8`)** | 已 3 窗口零回退晋升；底层复用 `tl::hcu_buffer_load` 与内置 XOR swizzle，当前最优自研通道 |
| **HIP-Direct 原生 `v_mmac`**（`db0_128×256×32_w2×4`） | `63.94` (`0.72×`, `64×128`) | `203.52` (`0.91×` / `84.4`) | 经 PMC 诊断消除 `48 B` 寄存器溢出与 `29.4%` LDS 写冲突后提速 `3.4×`（`691→203 µs`），全形状精度 `err <= 9.8e-4`；后续需引入 `buffer_load_dwordx4` 与寄存器双流水继续向 `torch.mm`（`59.4 µs`）逼近 |

---

## 三、运行单元测试

```powershell
$env:PYTHONDONTWRITEBYTECODE="1"
python -m unittest discover -s "学习/第五周任务/opt_engine/tests" -v
```

> **范围声明（2026-12-18 重审）**：本目录中的 `HIP-Direct`、Hybrid、H2 和自由 HIP 源码属于第五周的扩展研究，用于观察绕过 TileLang 编译器后的上限与硬件反例。它们不替代 `kernels/hcu` 的 TileLang/HCU 主线，不与主线候选混合排名，也不自动进入毕设正式版本。主线验收只看任务单规定的后端、形状、正确性和完整调用协议。