# HIP-Forge 精简版十算子端到端验证与同卡公平 `S vs M` 对照

**结论**　在**无默认值能力目录（键与选项按种子洗牌）、纯从零手写（`--from-scratch`）、关闭经验库、硬预算保护（`max_llm_calls=40, max_total_tokens=260k, max_wall_s=2400s`）**的严格无偏协议下，完成 `Qwen3.8-Flash-Next` 十算子多 Agent 验证（**7/10 完整 PASS，PASS 几何平均 `3.6930×`、`55/70 ≥1.5×`、`0` `<1×` 未知改动**）与 3 题同卡公平 `S vs M` 对照。**在 `rmsnorm_v1` 同卡同种子公平对照中，多 Agent 以更少 Token（`-7.9%`）取得 `+34.4%` 速度与 `+90pp` 轮次通过率优势**；同时诚实保留了 `reduce_sum`、`softmax`、`swiglu`、`matmul (S)` 的失败与截断收据。所有数据均为开发验证，`formal_performance_eligible=false`。

[机器摘要](summary.json) · [总方案](../../../docs/superpowers/plans/hip-forge-multi-agent-generalization.md) · [阶段一 P1–P6 报告](../hip_forge_p1_p6_validation/REPORT.md) · [静态工程上限对照](../hip_forge_qwen_freeze_admission/REPORT.md)

## 1. 运行条件与反作弊核验

- **代码提交**：`feature/hip-forge-agent-generalization` @ `87a600f`（含 P1–P6 + `__shared__ [1024]` 预检豁免 + 360s 超时 / 12288 token 防护）。
- **静态反作弊**：`STATIC_ANTI_CHEAT: {"hits": [], "clean": true}`，锁定文件零改动。
- **设备准入**：自动拒绝 **Card 3**（`free_vram=2.5GiB<40GiB`，保护本地 `Qwen3.8 vLLM TP=4`），准入空闲 **Cards 4, 5, 6, 7**；环境锁定项目 `.venv`（DTK 25.04.2 / `torch 2.5.1` / `HLK_FORBID_CTYPE_FALLBACK=1`）。
- **凭据扫描**：`secret_scan_hits = 0`。

## 2. Batch 1 · 十算子无默认值端到端多 Agent（`lean10_multi_agent`）

|算子|卡|生成 (`Pass@k`)|vs G0|vs PyTorch|≥1.5×|优化通过|参数错 (`mat_err`)|`esc` 触发|`lds` 观测|请求 / Token|停止原因 / 备注|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
|`add_relu_fp16_v1`|4|`PASS (1)`|1.6003×|**5.0001×**|**10/10**|8/12|4|1|8|21 / 85,181|4 次误提 `items_per_thread=8`|
|`silu_fp16_dev_v1`|5|`PASS (1)`|1.4366×|**3.6475×**|**10/10**|8/13|5|1|8|22 / 83,521|5 次误提 `items_per_thread=8`|
|`rmsnorm_v1`|6|`PASS (1)`|1.4942×|**7.4541×**|**10/10**|9/10|1|0|9|20 / 92,230|`__shared__ [1024]` 修复生效|
|`residual_rmsnorm_v1`|5|`PASS (1)`|1.4947×|**10.5760×**|**10/10**|9/10|1|0|9|20 / 96,717|`__shared__ [1024]` 修复生效|
|`layernorm_compat_v1`|7|`PASS (2)`|1.0873×|**2.8354×**|9/10|9/10|1|0|9|21 / 92,610|完整完成|
|`matmul_v1`|4|`PASS (2)`|**3.7764×**|1.5927×|3/10|7/9|**0**|0|7|19 / 117,368|`max_wall_s:2441.2/2400.0` 安全停|
|`matmul_bias_silu_v1`|6|`PASS (2)`|1.8689×|1.4429×|3/10|5/13|5|1|8|23 / 126,081|`max_wall_s:2614.3/2400.0`（4 次 LDS>64KiB + 3 次双舍入）|
|`reduce_sum_v1`|7|`FAIL`|—|—|—|—|—|—|—|4 / 14,378|前 2 轮宏/除号失误，仅 `gd2/gd3` 撞精度错，未达 `esc` 次数|
|`softmax_v1`|7|`FAIL`|—|—|—|—|—|—|—|3 / 8,524|漏宏 → `nonfinite` → `sizeof` → `gd3` 截断|
|`swiglu_fp16_v1`|6|`rc=1`|—|—|—|—|—|—|—|—|Round 2 `coder` 输出 12288 token 截断|

- **PASS 子集汇总（7/10）**：几何平均 **`3.6930×`**（vs PyTorch）、**`55/70 ≥1.5×`**。*(不将失败算子填 0 混入均值，亦不与带默认值/提示词历史版本混算。)*

## 3. Batch 2 · 同卡同种子公平 `S vs M` 对照（`lean10_fair_single`）

两臂均使用完全相同的物理卡 PCI、种子 `5107`、无默认值能力目录、同等修复额度与硬预算（`S` 启用 `--fair-single-agent`，自修复计入 `single_agent_requests`，`debugger_requests = 0`）。

|算子（物理卡）|公平单 Agent (`S`)|多 Agent (`M`, `full_isa_pmc`)|主要观测差异|
|---|---|---|---|
|**`rmsnorm_v1` (Card 6)**|`Pass@1`、`vsPT=5.5457×`、`vsG0=0.9939×`、`opt_pass=0/18 (0%)`、`19 req / 100,112 tok` (`sa=18, dbg=0`, `esc=14`)|`Pass@1`、**`vsPT=7.4541×`**、`vsG0=1.4942×`、**`opt_pass=9/10 (90%)`**、`20 req / 92,230 tok` (`dbg=1`)|**`M` 快 `+34.4%`、轮次通过率 `+90pp`、少用 `7.9%` Token**；`S` 陷入 `custom_hip_patch` 循环（缺符号 9×、缺 `const` 7×、参数数错 1×、硬编码 1×）|
|**`reduce_sum_v1` (Card 7)**|`Pass@4`、`vsPT=1.3067×` (`3/10`)、`vsG0=1.1817×`、`opt_pass=2/17`、`21 req / 101,959 tok`|`gen=FAIL`（`4 req / 14,378 tok`；注：此前 Card 4 上 `M` 两次均在 `gd3` 经 `esc` 修复通过、`1.48–1.50×`）|单种子下如实保留 `M` 失误、`S` 完赛|
|**`matmul_v1` (Card 4)**|`rc=1`（`gen_coder` `12288` token 截断）|`Pass@2`、`vsPT=1.5927×` (`3/10`)、`vsG0=3.7764×`、`opt_pass=7/9`、`0` 参数错|`M` 稳步晋升，`S` 截断中断|

## 4. 三类结果严格分栏对照（避免混口径）

|轨道|说明|完成率|代表成绩 (vs PyTorch)|`≥1.5×`|`model_requests`|
|---|---|---:|---:|---:|---:|
|**无偏能力目录端到端（本轮）**|无默认值 + 键/选项洗牌 + 关闭经验 + 从零手写|7/10|`3.6930×`（仅 7 PASS 均值）|55/70|真实 LLM|
|**带默认值历史演进主线**|`v7(v2) → v8 → v9 预实验 → v9 终版冻结`|10/10 / 10/10 / 10/10 / 9/10|`3.7070× → 4.0471× → 4.1209×`（`v9 终版` 9 题 `4.4497×`）|90/100 → 92/100 → 89/100 / 85/90|真实 LLM|
|**静态工程上限对照**|`hip_forge_qwen_freeze_admission`（锁定历史强源码+弱形状专项）|10/10|`4.3224×`（已知留出 `20/20`）|**97/100**|`0`|

## 5. 本轮新暴露的 3 个高价值工程改进点

1. **全角色截断恢复**：当前仅 `gen_debugger`/`judge` 处理了 `model_output_truncated`，`gen_coder`（`matmul S`）和 `coder`（`swiglu M`）仍直接抛异常中断；补齐统一截断重试即可消除这类非算法崩溃。
2. **抑制越界整数参数复发**：`add_relu`/`silu` 中模型反复提议 `items_per_thread=8`（合法域仅 `[1,2,4]`），建议在 `Judge` 的 `target_knobs_json` 解析阶段或 `allowed_knobs` 提示中增加更强的结构化 JSON Schema 约束（无形状偏向、对所有模型通用）。
3. **扩大 `D4/E1` 种子数与时间预算**：单种子下 `reduce_sum` 在 Card 4 两次成功、Card 7 一次失败，且 `matmul*` 在 `2400s` 预算下仅探索了部分分族；正式阶段二应使用 `N=3` 多种子配对和充裕时间预算，并接入新的未见形状与跨模型（`DeepSeek V4.1 Flash` / `Qwen3.5 Flash`）。

原始收据位于 BW1000 `/home/ubuntu/tmp/hip-forge-p1-p6-20261230/runs/`，收尾时 Cards 4–7 均已空闲释放（`0%`）。
