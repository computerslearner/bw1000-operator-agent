# HIP-Forge v9 L3 首轮实卡结果（Qwen3.8）

- 环境：BW1000 `gfx936:sramecc+:xnack-`
- 设备：Card 5，CPU 112，NUMA Node 1
- 模型：本地 Qwen3.8-Flash-Next，`http://127.0.0.1:8003/v1`
- 运行约束：`HLK_FORBID_CTYPE_FALLBACK=1`，v7 主线 `hip_skeleton_agent`，`formal_performance_eligible=false`
- 远端目录：`/home/ubuntu/tmp/hip-forge-v9-20261228/runs/l3/`

## 结果总表

| 算子 | 审计 | G0 vs PyTorch 几何均值 | 优化后 vs PyTorch | 优化后 vs G0 | 达到 `>=1.5x G0` | 晋升 regime |
|---|---|---:|---:|---:|---:|---|
| `silu_fp16_dev_v1` | PASS | 2.6020x | 3.8086x | 1.4750x | 10/10 | 4 |
| `swiglu_fp16_v1` | PASS | 3.0137x | 4.9221x | 1.6313x | 10/10 | 4 |
| `softmax_v1` | PASS | 1.4499x | 3.3860x | 2.3494x | 5/10 | 5 |
| `layernorm_compat_v1` | PASS | 2.5957x | 4.9695x | 1.9165x | 10/10 | 4 |
| `matmul_bias_silu_v1` | GENERATION_FAILED | — | — | — | 0/10 | 0 |

前三个通过项和 LayerNorm 均为 Round-0 从零生成 C0，后续完成了真实轨迹、Gate 0-3 审计和独立收据校验。`softmax_v1` 的 G0 仅 5/10 形状达到 `1.5x`，优化后 10/10 形状达到该门槛，说明该阶段的收益主要来自后续形状分族与旋钮选择。

## 失败项说明

`matmul_bias_silu_v1` 的原始目录完整保留。Round-0 在 Gate 2 正确性阶段失败，记录了 M01 最大误差 `0.0195312` 和 M04 最大误差 `23.6562`，随后三次 debugger 修复仍未通过。ISA 收据同时显示 `ZERO_MMAC_IN_MATMUL`、未向量化全局加载和标量化 LDS 读取。该项没有产生可用性能均值，报告中没有用 `0.0` 填充失败样本。

## 收据处理

编排脚本曾将审计输出写入 `audit.stdout.json`，并在状态日志中记录 `NO_AUDIT`。四个已完成目录的 stdout JSON 已原样复制为规范 `audit.json`，原始 stdout 文件和状态日志均保留，实际审计 verdict 以 JSON 内容为准。`matmul_bias_silu_v1` 的 `GENERATION_FAILED` 收据未被覆盖，也未伪装为 PASS。

## 统计口径与限制

- 以上比值均来自各自 trajectory 的十形状几何均值，分母是同一任务的 PyTorch/reference G0。
- 本批是 L3 首轮验证，不是正式冻结实验。没有把四个 PASS 算子外推为十算子完成，也没有修改 `formal_performance_eligible`。
- Probe A/B/C 结论见 [`2026-12-28-hip-forge-v9-probe-findings.md`](2026-12-28-hip-forge-v9-probe-findings.md)。Probe 是独立 native HIP/rocBLAS 控制测量，不等同于 Agent 晋升收据。
- 未对失败样本求平均。后续若按既有 Round-0 失败补跑规则进行 a2，应新建独立目录并保留本目录为 a1 历史收据。
