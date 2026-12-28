# HIP-Forge v9 Probe A/B/C 实卡结论

日期：2026-12-28 02:07 UTC  
设备：BW1000_H `gfx936:sramecc+:xnack-`，Card 5，CPU 112，`HLK_FORBID_CTYPE_FALLBACK=1`  
原始收据：`docs/superpowers/plans/probe_v9_silicon.json`  

## 1. 执行范围

本轮脚本在隔离目录 `/home/ubuntu/tmp/hip-forge-v9-20261228/probe/` 内编译并执行了原生 HIP/rocBLAS 控制。矩阵部分是同卡 rocBLAS FP16 输入、FP32 累加的时延控制，SFU、尾部和多行归约部分是独立 HIP kernel。该收据用于锁定后续实验方向，不直接充当 Agent 晋升或正式 Gate 2 收据。当前 `formal_performance_eligible` 仍为 `false`。

## 2. Probe A：矩阵路径与 D05 路线

| 形状 | rocBLAS median (us) | TFLOP/s |
|---|---:|---:|
| M01 128×2048×512 | 258.592 | 1.038 |
| L01 512×512×512 | 70.496 | 3.808 |
| L02 1024×1024×1024 | 306.944 | 6.996 |
| L04 4096×512×4096 | 1956.863 | 8.779 |

本次独立控制没有重复宣称双 FP16 舍入 D05 通过或失败。v8 已冻结的同卡 D05 见证显示 `f16_mmac` 在 `uniform-s59007-negA` 和大 K 族存在 `bad > 0`，因此 v9 继续走 `kmaj_f32_mmac`、`split_k ∈ {1,2,3,4,5}` 和向量化写回，暂不启用 `kmaj_f16_mmac`。后续 Track B 仍必须用完整 Agent/Oracle 合同重新执行 D05 和 Holdout。

## 3. Probe B：SFU 组合

| 模式 | 定义 | median (us) | float32 控制 GB/s |
|---:|---|---:|---:|
| 0 | `expf` + IEEE reciprocal | 145.920 | 548.25 |
| 1 | `exp2f` + IEEE reciprocal | 145.920 | 548.25 |
| 2 | `exp2f` + `rcp` | **145.760** | **548.85** |
| 3 | `exp2f` + `rcp` 控制重复 | 145.921 | 548.24 |

模式 2 只比 IEEE 控制快约 0.1%，而本探针没有覆盖任务 Gate 2 的全部输入和误差阈值。因此 Phase 2 采用 `exp2f` 作为候选原语，但 `rcp` 只能在完整 Gate 2 通过后由 Agent 选择，默认保留 IEEE 路径。该结果没有支持把 `rcp` 作为无条件默认值。

## 4. Probe C：尾部与 rows-per-block

### add_relu L04 `N=10000003`

最佳控制为 `block_threads=256, items_per_thread=2`，耗时 81.44 us，float32 控制带宽 982.32 GB/s。512×2 为 84.96 us，128×2 为 131.84 us。`items_per_thread=4` 在三种 block 配置中均退化，说明尾部路径应保持少量标量收尾，不能盲目增加 IPT。

### LayerNorm L03 `4096×1024`

| rows_per_block | median (us) |
|---:|---:|
| 1 | 80.80 |
| 2 | 55.84 |
| **4** | **55.04** |
| 8 | 56.00 |

Phase 2 将 `rpb=4` 作为 `layernorm` 的首选候选，保留 2/8 作为受控比较。

### Softmax L03 `4096×1024`

| rows_per_block | median (us) |
|---:|---:|
| **1** | **73.76** |
| 2 | 76.32 |
| 4 | 87.68 |
| 8 | 86.88 |

Softmax 在该独立控制上没有从 rpb=4/8 获益，Phase 2 不把 `rpb>1` 设为默认，优先验证 online-softmax、`exp2f` 和流式访存组合。

## 5. 对 Phase 1–3 的锁定决策

1. Roofline 模块按 `f32_mmac` 参考值和 80-CU 波量化计算接入 Agent，不能把本收据的控制吞吐冒充正式候选成绩。
2. SFU 先实现 `exp2f_fast` 受控旋钮，`rcp` 只有在 Gate 2 全量通过时启用。
3. LayerNorm 首先验证 `rpb=4`，Softmax 保持 `rpb=1` 基线并测试 online-softmax。
4. Track B 继续以 `kmaj_f32_mmac + split_k` 为主线，`kmaj_f16_mmac` 只保留为显式失败的历史分支。
5. 本探针没有测量 `global_load_dwordx4` 汇编占比，也没有替代完整 D05/Holdout。两项留在 L2/L3 受控实验中，避免把缺失测量写成结论。
