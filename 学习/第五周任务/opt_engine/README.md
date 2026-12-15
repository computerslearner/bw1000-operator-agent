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
| [hip_direct_backend.py](hip_direct_backend.py) | 原生 HIP C++ 零包装后端（自动锁定 `PYTORCH_ROCM_ARCH=gfx936`、`at::cuda::getCurrentCUDAStream()`、`load_inline` 编译缓存），内置 FP32 ReduceSum（16 B 对齐剥离 + `float4` 向量化加载 + `wave64 __shfl_xor` 归约）与 FP16 MMAC 原生 `v_mmac` 模板 | 突破 TileLang-Hygon 0.1.12 在归约上 `global_vec_loads=0` 的编译器天花板，并消除超短核 `~2 µs` Python 包装开销 |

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
