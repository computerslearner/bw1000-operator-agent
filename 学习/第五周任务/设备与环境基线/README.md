# 第五周周一：BW1000 设备、编译环境与父版硬件基线

本目录保存第五周周一（2026-12-14）的自动化设备与环境检查脚本、BW1000 实机硬件快照、第三周上限核对、ReduceSum / MMAC 两项父版的完整调用与 `hipprof` 基线，以及供同学同卡复跑的最小样例。

---

## 一、物理卡与软件环境实测摘要

- **原始快照**：[environment.json](environment.json) · [hardware_snapshot.json](hardware_snapshot.json)（`hcu-hardware-v1`） · [device-selection.json](device-selection.json) · [ceiling_audit.json](ceiling_audit.json)

| 项目 | 实测值 | 来源 |
|---|---|---|
| 物理卡 / 逻辑编号 | `BW1000_H` · PCI `0000:86:00.0`（未屏蔽索引 4，屏蔽后逻辑 0） | `runner.device_pool` + `runner.hardware` |
| 架构与规模 | `gfx936:sramecc+:xnack-` · 80 CU · `wavefront_size = 64` | `hipDeviceProp_t` |
| 块与片上上限 | 每块最多 `1024` 线程 · 每 CU 最多 `2560` 线程 · LDS `65536 B`（64 KiB）/块 · 寄存器 `196608`/块 | `hipDeviceProp_t` |
| 显存与频率 | 总显存 `68.70 GB`（约 64 GiB） · 核心 `1.6 GHz` · 显存 `1.8 GHz` / `4096 bit` | `hipDeviceProp_t` |
| 驱动版本 | `6.3.22-V1.2.0` | `hy-smi --showdriverversion` |
| DTK / HIP / DCC | `/opt/dtk-25.04.2` · HIP `6.3.25405` · DCC `25.08.0-0`（`clang 17.0.0`） | `hipcc --version` |
| 编译参数 | 探针 `--offload-arch=gfx936`；TileLang `-DUSE_CUDA=OFF -DUSE_ROCM=/opt/dtk -DUSE_HCU=ON; Release` | `check_bw1000_env.py` |
| PyTorch / TileLang | PyTorch `2.5.1` · TileLang-Hygon `28bb2c7e214323efdebefea7d4772970db48c6c0` | `hardware.json` |
| 8 卡扫描状态 | 选卡时 HCU4 负载 `0%`、已用显存 `14.3 MB`；第三周旧卡 HCU7（`0000:9e:00.0`）已占 `65.25/68.70 GB` 不可用 | [device-selection.json](device-selection.json) |

### 第三周上限核对结论（[ceiling_audit.json](ceiling_audit.json)）

- 软件栈（DTK `25.04.2`、DCC `25.08.0-0`、PyTorch `2.5.1`、TileLang `28bb2c7e`）与第三周一致，但 **物理卡 PCI 不一致**（本次 `0000:86:00.0` vs 第三周 `bw1000-01` 的 `0000:9e:00.0`），因此 `pci_match = false`、`same_card_reuse_allowed = false`。
- 第三周标量 FP32 FMA 上限（`15.30 TFLOP/s`）与跨缓存有效复制带宽（`1326.00 GB/s`，`dram_counter_bytes = null`）仅保留为同型号历史参考；且 **标量 FP32 FMA 屋顶不能当作 MMAC FP16 矩阵屋顶**。

---

## 二、ReduceSum 与 MMAC 父版周一实测基线（PCI `0000:86:00.0`）

原始记录：[parent_baselines_monday.json](parent_baselines_monday.json)。正常完整调用 wall（含正常输出分配与同步）与 `hipprof` 插桩核时间在独立进程分开采集；`PyTorch/父版 > 1` 表示父版快于 PyTorch。

| 任务与父版 | 形状 | 父版 wall median / p90 (µs) | PyTorch wall median (µs) | PyTorch / 父版 | `hipprof` 核时间 (µs) | Grid / Block | 有效带宽（估算 GB/s） |
|---|---|---:|---:|---:|---:|---|---:|
| ReduceSum FP32 (`b256,t128`) | R05 `1×4097` | 9.44 / 9.57 | 7.91 | 0.838× | 5.35 | `[1,1,1]` / `[128,1,1]` | 3.06 |
| ReduceSum FP32 (`b256,t128`) | R06 `128×4097` | 9.27 / 9.56 | 11.99 | 1.294× | 5.70 | `[128,1,1]` / `[128,1,1]` | 367.97 |
| ReduceSum FP32 (`b256,t128`) | R07 `4×16384` | 9.19 / 9.31 | 10.57 | 1.151× | 4.69 | `[4,1,1]` / `[128,1,1]` | 55.90 |
| MMAC64 (`64×64×32, 128th`) | `1024³` | 44.86 / 45.28 | 16.47 | 0.367× | 47.46 | `[16,16,1]` / `[128,1,1]` | 132.51 |
| MMAC128 (`128×128×32, 256th, swz`) | `1024³` | 51.16 / 51.83 | 16.42 | 0.321× | 55.12 | `[8,8,1]` / `[256,1,1]` | 114.09 |
| MMAC64 (`64×64×32, 128th`) | `2048³` | 234.96 / 235.15 | 58.30 | 0.248× | 238.09 | `[32,32,1]` / `[128,1,1]` | 105.65 |
| MMAC128 (`128×128×32, 256th, swz`) | `2048³` | 183.82 / 184.42 | 58.30 | 0.317× | 189.47 | `[16,16,1]` / `[256,1,1]` | 132.77 |

### `hipprof --pmc` 实测硬件指标与 `unknown` 边界

| 目标核 | VGPR / SGPR | LDS / 溢出 (B) | LDS Bank Conflict | L1 Stall | L2 Write Stall | L2 命中率 | 原始记录 |
|---|---:|---:|---:|---:|---:|---:|---|
| ReduceSum R07 (`main_kernel`) | 24 / 16 | 512 / 0 | `0.00%` | `0.05%` | `0.00%` | `2.57%` | [hipprof_reduce_R07_pmc_trace.txt](raw_records/hipprof_reduce_R07_pmc_trace.txt) |
| MMAC64 1024³ (`gemm_kernel`) | 88 / 32 | 8192 / 0 | `0.00%` | `12.11%` | `0.68%` | `89.77%` | [hipprof_mmac64_1024_pmc_trace.txt](raw_records/hipprof_mmac64_1024_pmc_trace.txt) |
| MMAC128 2048³ (`gemm_kernel`) | 136 / 32 | 16384 / 0 | `8.57%` | `14.52%` | `0.19%` | `90.74%` | [hipprof_mmac128_2048_pmc_trace.txt](raw_records/hipprof_mmac128_2048_pmc_trace.txt) |

- **明确标为 `unknown`（`null`）的指标**：`measured_dram_bytes`（实际 DRAM 流量）、`measured_occupancy`（实测活跃 wave 占用率）、`physical_register_liveness`（物理寄存器活跃度）。静态 VGPR 数不直接证明实际占用率；上表有效带宽仅为 `最少读写字节 / 核时间`。
- **给周二–周四 Agent 的直接硬件线索**：
  1. `ReduceSum R07` 仅发射 4 个 block（80 CU 上利用率极低）、零 bank conflict、零溢出、L2 命中率仅 `2.57%`，指向“长行多块拆分归约 + 短行保留原路径”。
  2. `MMAC128 2048³` 无寄存器溢出，但 `VGPR = 136`、存在 `8.57%` LDS bank conflict 与 `14.52%` L1 stall，指向周三–周四的数据搬运/预取、LDS 布局与分块反转单因素实验。

---

## 三、如何复跑（本机单测 & 同学同卡复跑指南）

### 1. 本地 CPU 单元测试（Windows / Linux 均可）

```bash
PYTHONDONTWRITEBYTECODE=1 python -m unittest discover -s 学习/第五周任务/设备与环境基线/tests -v
```

### 2. BW1000 同卡环境检查 + 最小样例复跑（同学复跑步骤）

假设已登录 BW1000 且 `PROJECT_ROOT` 指向既有海光工程目录（例如 `/srv/shaowenjie-storage/hlk`），`OUT_DIR` 为个人可写输出目录：

```bash
cd "$PROJECT_ROOT"
source env/activate.sh

# 1. 显式绑定目标空闲物理卡（示例为索引 4 / PCI 0000:86:00.0）
export PYTHONDONTWRITEBYTECODE=1
export HIP_VISIBLE_DEVICES=4
export HLK_DEVICE_INDEX=4
export HLK_DEVICE_PCI=0000:86:00.0

# 2. 运行设备与编译环境自动检查脚本（需先将本目录脚本与 optimization/hardware_snapshot.py 放入 PYTHONPATH）
.venv/bin/python /path/to/check_bw1000_env.py \
  --out "$OUT_DIR/env_capture" \
  --limits-json /path/to/limits.json \
  --repo-root "$PROJECT_ROOT"

# 3. 运行最小算子样例（FP32 ReduceSum + FP16 MatMul）
.venv/bin/python /path/to/smoke_sample.py --out "$OUT_DIR/smoke_sample_output.json"
```

- **已验证样例输出参考**：[smoke_sample_output.json](smoke_sample_output.json)（`0000:86:00.0` 上 `status = "passed"`，`reduce_sum` 误差 `3.05e-5`，`matmul` 误差 `2.44e-4`）。

### 3. 同学同卡复跑记录（待填写）

> 当前状态：**尚未完成同学同卡复跑**（不以助手运行代替同学复跑签认）。

| 项目 | 填写内容 |
|---|---|
| 复跑同学与时间 | （待填） |
| 绑定物理卡 PCI | （待填，应与本基线同卡或注明差异） |
| 实际执行命令 | （待填） |
| 关键输出摘要 | （待填：驱动、DTK/DCC、PyTorch、`smoke_sample.py` 状态与误差） |
| 发现的环境差异 | （待填） |
