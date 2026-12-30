# Codex 项目交接档案：毕业设计（BW1000 算子优化与 Agent）

## 精简版十算子端到端验证与公平 `S vs M` 对照 · 2026-12-30

[实测报告](../../流程/实施证据/hip_forge_lean10_20261230/REPORT.md) · [机器摘要](../../流程/实施证据/hip_forge_lean10_20261230/summary.json)

基于 `feature/hip-forge-agent-generalization` @ `87a600f`（已修 `__shared__ [1024]` 预检误报与 360s 超时 / 12288 token），在 BW1000 Cards 4–7（自动隔离 Card 3）完成无默认值能力目录十算子端到端多 Agent（`7/10 PASS`，PASS 均值 `3.6930×`、`55/70 ≥1.5×`、`secret_scan_hits=0`）与 3 题同卡公平 `S vs M` 对照。**亮点：`rmsnorm_v1` 同卡同种子公平对照中，`M` 以少 `7.9%` Token 取得 `7.4541×`（`9/10` 轮次通过），全面击败 `S` 的 `5.5457×`（`0/18` 轮次通过，`S` 陷入 `custom_hip_patch` 缺符号/缺 `const` 循环）。** 同时诚实保留 `reduce_sum (M)`、`softmax (M)`、`swiglu (coder 截断)`、`matmul (gen_coder 截断)` 失败收据；维持 `formal_performance_eligible=false`。下一步：① 给 `gen_coder`/`coder` 补齐统一截断恢复；② 对 `target_knobs_json` 增加合法域 schema 校验抑制 `items_per_thread=8` 越界复发；③ 按需启动阶段二多种子 + 新未见形状 + 跨模型矩阵。

## 阶段一 P1–P6 完成与 BW1000 四卡实测 · 2026-12-30

[实测报告](../../流程/实施证据/hip_forge_p1_p6_validation/REPORT.md) · [总方案](../../docs/superpowers/plans/hip-forge-multi-agent-generalization.md)

分支 `feature/hip-forge-agent-generalization`（`84e4895..f446d8c`）。已排查并修复 `vllm-dcu` DTK-26 段错误（回滚 9 个 DTK-26 改动，锁定项目 `.venv` DTK 25.04.2 / `torch 2.5.1`），依次完成并提交 P1（无默认值能力目录 + `matmul_v1` 中性尾块 `edge_mode`）、P2（纯几何路由规则树）、P3（统一资源反馈 + 重复误差升级提示）、P4（`--fair-single-agent` + 硬预算上限 + 真实停滞触发）、P5–P6（评测边界校验 + 3–7 卡动态探测 `run_p6_multicard.py`）与纯中立 ABI 契约修复。静态反作弊零命中，锁定文件零改动，本地 86+ 项测试全过。BW1000 实测自动排除 `Card 3`（2.5 GiB）并四卡并行：`reduce_sum_v1` 两轮均在 `gd3` 经 `repeated_error_escalation` 自主修复通过、`matmul_v1` 三轮 3/3 一次通过并晋升 3 分族（`2.6529×` vs G0）；同时捕获 `__shared__ float s_sum[1024]` 预检误报与 4 并发 `180s` 超时两项待修尾项。原始收据位于 `/home/ubuntu/tmp/hip-forge-p1-p6-20261230/`，Cards 4–7 已清空空闲。当前停靠在阶段一 → 阶段二决策门，`formal_performance_eligible=false`。

## 十题已知形状冻结前验收 · 2026-12-30

[实测报告](../../流程/实施证据/hip_forge_qwen_freeze_admission/REPORT.md) · [预登记方案](../../docs/superpowers/plans/2026-12-29-hip-forge-qwen-stability.md)

在 `feature/hip-forge-qwen-stability` 完成 BW1000 Card 5 / CPU 112 已知形状十算子双臂验收（`model_requests=0`，40 次全量评测 + 24 份哨兵 A/A），脱敏归档于 `流程/实施证据/hip_forge_qwen_freeze_admission/`（`manifest.sha256` 176/176 OK，凭据扫描 0 命中；远端 `/home/ubuntu/tmp/hip-forge-qwen-stability-20261229/freeze_admission` 2,640 项）。锁定组合主集达标 **97/100 ≥1.5×**、0 个 `<1×`、已知留出 **20/20 ≥1.5×**，十题等权几何平均 **4.3224×**（同卡 `v9-opt` 对照 **4.0986×**、89/100）。因 `silu_fp16_dev_v1` `L04` 哨兵相对 IQR 为 4.16%（略超 4% 上限，漂移 0.72%），按不择优补跑规则保留原收据并阻断 `confirm_freeze_admission.py` 全量五窗口确认，`full_known_confirmation_ready=false`、`formal_performance_eligible=false`。离线运行 `python -m scripts.audit_freeze_admission` 复算通过，单元测试 48/48 通过。下一步进入正式盲测前，须在全新独立目录复验全量已知集稳定性，并由独立数据保管人与审核人完成 20 形状新盲集注册与签署。

研究主线转向同一 Qwen3.8、同预算的单 Agent 与多 Agent 优化闭环对照。当前十题结果作为源码交付验收和对照池。单 Agent 应允许迭代修复，比较提案质量、故障恢复与跨形状性能，并追踪诊断和评审的独立贡献。

## ReduceSum 长归约开发验证

Qwen3.8 选择八路累加，实测无稳定增益。L03 延后三级补偿获益 6.2%–8.1%，向量组合 H01/H02 为约 2.8×/2.32×。L04 为 1.4876×，几何与展开尝试未改善。旧父版最大自对照 IQR 11.35%，整题候选不升级。保留远端 `/home/ubuntu/tmp/hip-forge-qwen-stability-20261229/long_reduce` 的收据与清单。下一步先在原卡核实长行实际读流量、缓存状态和调度开销，再考虑进一步变更。 [实测报告](../../流程/实施证据/hip_forge_qwen_long_reduce/REPORT.md)

## Qwen3.8 深入优化与冻结设计 · 2026-12-30

[实测报告](../../流程/实施证据/hip_forge_qwen_deep/REPORT.md) · [冻结实验方案](../../docs/superpowers/plans/2026-12-29-hip-forge-qwen-stability.md)

分支 `feature/hip-forge-qwen-stability`，证据提交 8b986fd。仅由 Qwen3.8 在白名单中选择一次 wave_pair，未调用 GPT。下一步优先处理 ReduceSum L02–L04 的吞吐和计时漂移。H01/H02 已知，仅作回归。十题双臂源码已重建，禁止直接启动冻结或替换历史失败。

远端 `/home/ubuntu/tmp/hip-forge-qwen-stability-20261229/deep` 保留原始报告与源码。Card 5 / CPU 112，收尾 Cards 4–7 均 0% / 10 MiB。离线依次执行 `python -m scripts.audit_qwen_deep` 和 `python -m scripts.plan_qwen_freeze`。HIP、Qwen 和 shape_gates 共 38 个测试模块 196 项通过，无跳过。复用本地已校验的 G0 归档依赖，修正旧分族测试对 M02 的预期，M02 保留父路由，L04 进入子路由。

## Qwen3.8 稳定性开发验证 · 2026-12-29

[实测报告](../../流程/实施证据/hip_forge_qwen_stability_20261229/REPORT.md) · [方案](../../docs/superpowers/plans/2026-12-29-hip-forge-qwen-stability.md)。独立分支 `feature/hip-forge-qwen-stability`，未变更冻结主表。RMSNorm、Residual RMSNorm 和 MatMul 的六个变更形状全部通过独立确认，主集 ≥1.5× 仍为 27/30，Holdout 为 5/6。ReduceSum 分层补偿通过生成验证，仅为工程对照。模型修复首个请求超时，未重试。

代码与脱敏证据在 D:/Job/毕业设计-worktrees/hip-forge-qwen-stability。用 python -m scripts.summarize_qwen_stability 离线复算。80 项定向回归通过。BW1000 隔离目录及原始失败收据保留。GPT 测试暂停。未合并、未删凭据、未签署正式性能。

## 2026-12-29 HIP-Forge v9 终版审计归档，禁止自动重跑

使用独立工作树 `D:/Job/毕业设计-worktrees/hip-forge-v9` 的 `feature/hip-forge-v9`。冻结标签 ed366d3，外围审计 7d6ae93，证据 e879857。未合入 main。[终版四表](../../流程/实施证据/hip_v9_final_freeze_20261229/REPORT.md) · [设计方案第 17 节](../../docs/BW1000多形状HIP源码Agent优化系统设计方案.md#17-hip-forge-v9-深度优化与终版双模型正式冻结实证)

- Qwen prior 9/10，ReduceSum a2 生成失败。GPT prior 8/10，两矩阵题及 GPT single 两题均两次 503。Qwen single 2/2。共 34/40 条主组 Holdout，只有 Qwen Add+ReLU 可配对。十题均值缺测，预实验 4.1209× 独立保留。
- 远端 `/home/ubuntu/tmp/hip-v9-final-freeze-20261229/runs/` 原 nohup 在 log(0) 退出。已仅执行外围 audit，保留 traceback、全部 a1/a2 及凭据文件。按 summary.json 的 attempts 和实际轨迹核验，state.jsonl 不覆盖全部重试。禁止再启动原编排、覆盖收据或将空缺填零。
- L1 62 项通过。远端 13,289 项、本地 109 项清单复算通过，扫描 0 命中。协议 git_head 未识别，核心与配置哈希已对照标签。Card 5 的 IQR 超阈值，维持 formal_performance_eligible=false。若需完整对称结果，须另行批准新协议和独立运行，保留本批全部缺测。

## 2026-12-26 `HIP-Forge v7` 合入 `main` 主线：全 10/10 算子核心 `@SLOT`、分层门控与双模型 24/24 PASS

在 `feature/hip-multishape-agent` 完成 `HIP-Forge v6 → v6.1 → v6.2 → v6.3 → v7`（代码/文档提交至 `d7be5b9`，随后本交接记录一并通过 PR #1 合入 `main` 作为后续研究主线；**未删除** `feature/hip-multishape-agent`，因为本地工作树上仍保留并行未提交改动，未 stash/reset/混提交）。

- **架构演进主线（`v6 → v7`）**：
  - `v6`（`83f9729..4b16a5e`）：取消 TileLang 冻结 G0 依赖，Round-0 从零生成纯原生 HIP `candidate_0` 并接入 `__default__` 路由，与后续多形状优化统一为单轨迹三角色闭环（`10/10 PASS`，`70→85/100`）。
  - `v6.1 / v6.2`（`38596a5`、`3f002ca`）：双基线防退化 Gate 3 + Pareto 冲突拆族信号、L2/HBM 细化分族、连败冷却 + 自适应轮次（拆族 `+2R` 封顶 `12R`）、`reduce_sum_v1` 去偏置与高收益 `unstable` 单次重测、`f32_mmac_lds_f16` 精确路径实卡证伪（`reduce_sum 8/10`、`matmul 9/10`）。
  - `v6.3`（`13b08eb..412b11f`）：移除固定 `1.5x` 门槛改按连续优化空间选组，新增 `OpenAIResponsesTransport` 完成 `gpt-6.2-sol` 高推理 10/10 实测（`3.925x vs PT`），定位出矩阵乘尾部 `@SLOT` 空转（41 次）问题。
  - `v7`（`6e28161..d7be5b9`，11 个提交）：全部 10/10 算子挂接 `core` 计算/访存 `@SLOT`（`8192` 字符）与注释/字符串词法级大括号及宏防护；`optimization/hip_v7_preflight.py` 独立包装豁免 `__launch_bounds__(512/1024)` 与块线程 `constexpr` 误报（未触碰并行改动中的 `optimization/hip_verifier.py`）；`core` 2 次失败锁定、`epilogue` 门控与 1 次失败锁定、首次高收益抖动免冷却、`gate0_slot_locked` 硬拦截；新增 `--regime-mode single` 与独立 `configs/hip_v7_pilot_holdout_v1.json`（已在 `optimization/shape_registry.py` 与 `runner/task_registry.py` 增量注册，不触碰冻结 `paired_agent_holdout_v1.json`）；全部 4 项 Important 与 5 项 Minor 审阅意见已修复，本地与 BW1000 远端 `unittest` 均 `32/32 OK`。
- **BW1000 实测汇总（本地 `.gitignore` 归档 `results/hip_v7_core_slots_20261226/`，96 份脱敏 JSON / 0 密钥泄露；汇总报告 `results/hip_thesis_summary_20261224/REPORT.md` 1.2.4 / 1.2.4b；设计文档第 15 节）**：
  - 隔离 overlay：`/srv/hlk-learning/hip-multishape-v3-20261223/overlay/`（代码已同步至 `7e1d1bb`，`d7be5b9` 仅文档），venv 使用 `/srv/shaowenjie-storage/hlk/env/activate.sh`。全程避开运行本地 `Qwen3.8-Flash-Next` 的 Cards `0–3` 与 `/srv/shaowenjie-storage/hlk`；实卡任务已全部结束，Cards `4–7` 回归空闲。
  - **24/24 审计 `PASS`**（真实 DTK `hipcc` + Gate 2 核心槽位冒烟 `10/10 PASS`）：
    - `Qwen3.8-Flash-Next`（`10/10 prior`）：几何平均 vs PT **`4.1757x`**（较 `v6.1` `3.9152x` `+6.7%`），`66/100 → 95/100`，`core=3/23`、`epilogue=0/0`，`230 req / 869,642 tok`；`softmax_v1` 达 **`4.4454x`**（**超 Oracle `3.6730x` `+21.0%`**，注：`_SLOT_METADATA` 含通用 `gfx936 exp2f` 提示）。
    - `gpt-6.2-sol` 高推理（`10/10 prior`）：几何平均 vs PT **`4.0371x`**（较 `v6.3` `3.9254x` `+2.8%`），`66/100 → 89/100`，`core=5/43`、`epilogue=0/0`（自 `v6.3` 的 `41` 次归零），`217 req / 916,625 tok`；`reduce_sum_v1` 达 **`2.4688x`**（**`10/10` 超 Oracle `2.3319x` `+5.9%`**，`H01/H02 4.11/3.11x` 双超 Oracle）；`matmul` / `matmul_bias_silu` / `rmsnorm` 较 `v6.3` 分别 `+27.1%` / `+29.6%` / `+23.3%`。
    - 无 LLM Oracle 上限：`4.7349x`（`59/100 → 98/100`）；`make_mmac_gemm_kmaj_hip` 仍保留在 `SKELETON_CATALOG` 之外以确保公平归因。
    - 2 算子 `--regime-mode single` 双模型对照（`4/4 PASS`）：`0/4` 触发自主拆族，`reduce_sum_v1` 两模型均因 6/6 全形状抖动停滞在 `0.97x`（vs `prior 1.83x / 2.47x`），证伪纯单组起步替代异构先验分族。
  - 失败重试已透明留档（BW1000 `.seed101_gen_failed` / `.pre_topup_*`）：`qwen38` `seed=101` 的 `reduce_sum` 1-ULP 误差、`add_relu` `6144` token 截断、`residual_rmsnorm` 首轮生成失败均已以 `seed=102` / `12288` token 重跑通过；`gpt-6.2-sol` 前期余额不足中断后全部重跑 `12/12 PASS`。
- **冻结实验状态（截至 2026-12-26）**：**尚未执行正式冻结实验**。全部 24/24 `v7` 运行 `formal_performance_eligible=false`（开发单窗口，仅附带试点未见形状 `hip_v7_pilot_holdout_v1.json` 零调参检查）；`configs/paired_agent_freeze_v1.json` 状态仍为 `protocol_frozen_pending_execution`。
- **并行未提交改动保护清单**：本地工作树保留 21 个未提交修改文件（如 `optimization/hip_verifier.py`、`agent/hip_roles.py`、`agent/integrated_campaign.py` 等）及未跟踪目录 `学习/第六周任务/`、`projects/`、`agent/hip_ten_operator_campaign.py`、`configs/source_optimization_openai_responses.json`、`tests/test_hip_patch_first_contract.py` 等，**未合入 `main`**，切勿 stash/reset/覆盖。
- **下一步候选**：① 改进 `SILU_MAIN_LOOP` 变量/内置函数提示（双模型均 `0/8`，各 4 次 `gate1_compile`）；② 用“粗粒度先验 + 异常形状隔离/逐形状复核”替代纯 `single` 模式，缓解 `reduce_sum`/`rmsnorm`/`layernorm` 的 `tall_narrow` 抖动；③ 对 `v7` 胜出算子补多种子重复或按冻结协议开展正式多窗口冻结评估；④ 如需把并行未提交改动切到主线，先核对与 `main` 的差异再另行分支处理。

## 2026-12-22 多形状原生 HIP 系统升级、LayerNorm 28x 突破与四臂消融实测（feature/hip-multishape-agent）

在 `feature/hip-multishape-agent` 上继续完成第二轮深度加固与 BW1000 实机闭环（隔离目录 `/home/ubuntu/tmp/hip-multishape-agent-20261222/`，严格仅用 Cards 5/6/7，0–3 号卡与 `/srv/shaowenjie-storage/hlk` 未触碰，本地精简回执位于 `results/hip_multishape_pilot_20261222/`，`formal_performance_eligible=false`）：

- **实卡校准 `gfx936` 原语头与工具链加固**：在 `optimization/hip_multishape.py` 新增实卡验证的 `hlk_block_sum_f32` / `hlk_block_max_f32`、`hlk_mmac_f32_16x16x16_f16`（3 参数 `__builtin_amdgcn_mmac_f32_16x16x16f16(vb, va, vc)`，Card 6 实测误差 `2.38e-7`，`C[i*4+(lane>>4), lane&15]` 行主序合并写）、`hlk_dual_round_bias_silu_f16`（IEEE `expf`）；`shape_symbol_map` 支持 `HIP_DIM_*` 别名；`hip_verifier.py` 新增 `PREDEFINED_HELPER_REDEFINED` 拦截；`hip_compiler.py` 启用 `-std=c++17` 解锁全量 `G0` 静态 ISA；`hip_live_runner.py` 打通三路 `hipprof --pmc / --pmc-read / --pmc-write`（含 L2 读写放大率）；`hip_campaign.py` 新增 `ablate` 同卡四臂消融与断点续跑、模型截断容错（`--max-tokens 12288`）；`analysis/hip_multishape_audit.py` 新增 `--ablation-suite` 聚合审计与 Markdown 表格导出。
- **`layernorm_compat_v1` v2（Card 6 `0000:bf:00.0`，5 请求 / 37,114 tokens，PASS）**：Round 1（`wide_aligned`, 1 次修复）`22.27x vs G0`（`dwordx4_ratio +42.9%`），Round 2（`tall_narrow`, 0 次修复）`13.85x vs G0`（`l1_stall -16.7%`）。十形状复测 `L01=27.49x (3.71x vs PT)`、`L02=28.08x (4.45x vs PT)`、`L03=15.20x (2.91x vs PT)`、`L04=24.01x (3.44x vs PT)`、`M02=15.34x (2.37x vs PT)`、`M03=12.59x (8.43x vs PT)`，达标（`>=1.5x vs PT`）由 `1/10` 升至 `7/10`，其余 4 形状零退化。
- **`matmul_bias_silu_v1` v2–v4（Card 5 `0000:b8:00.0`，PASS）**：全 6 族 ISA 与 5 族三路 PMC 采齐。v3 Round 1 的原生 MMAC 内核在 `L03 (512×4096×4096)` 达到 `2,097,150/2,097,152` 匹配（仅 2 个 `__expf` 边界翻转，已修复为 IEEE `expf`）；v3 Round 2 进入 Gate 3 并获 PMC 精准归因后安全 `reject_no_gain`。v4（IEEE `expf`）完成 5 次实卡评估并安全拦截 `nonfinite_output`。
- **`reduce_sum_v1` 同卡四臂消融（Card 7 `0000:9e:00.0`，全部 4 臂 `audit_passed=true`）**：`single_agent` 两轮全部止步于 `gate0_preflight`（0 编译/评估），三个三角色臂（`full_isa_pmc` / `wall_only` / `blind_hip`）均穿透至 GPU 评估并一致在 `L04` 检出 `1.526e-5` 累加误差（严格于 `1e-5`）。

详见 [BW1000多形状HIP源码Agent优化系统设计方案.md](../../docs/BW1000多形状HIP源码Agent优化系统设计方案.md) 第 5–6 节。下一步建议：在 `include/hip_shape_abi.h` 中补充带边界保护的 2D tiled MMAC 骨架 helper 以消除 `nonfinite_output`，随后在 `layernorm_compat_v1` 与 `matmul_bias_silu_v1` 上运行多种子、4 轮以上四臂消融。

## 持续执行规则

- 每次优化方案或控制器增量搭建完成后，自动选择若干具有代表性的算子和多个形状进行验证，再向用户反馈实测结果、比较分母、正确性状态、性能稳定性、失败分类和下一步问题。
- 默认至少覆盖三个算子，每个算子至少包含一个小形状和一个中或大形状。形状必须记录任务来源、dtype、布局和测试用途。实卡测试前扫描八张卡并绑定同一物理 PCI，基线、候选和复测保持同卡。
- 方案尚未修改算子内核时，优先做接口、预检、编译和已有正确源码回归。方案涉及性能路径时，增加同卡完整调用计时和独立确认。基础设施阻断、源码失败、数值失败和性能退化分别记录，不把未完成测试写成收益。

## 2026-12-21 双起点与继承配对小试

已在独立分支 codex/paired-agent-verification 实现并运行 4022132 对应的[配对小试](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#双-g0-和连续继承的同卡对照)。[证据索引](../../流程/实施证据/README.md#双起点与连续继承配对小试)记录 49 次真实模型请求、30 个 BW1000 进程、一次路由错误及补测。远端部署源码未覆盖，本次派发均结束。服务器 23 项定向测试通过，Linux 和 Windows 复算 CSV 字节相同。原分支历史结果不改标。

本次只验证结构化选择。固定规则未被稳定超越。把 LayerNorm 写出并行与缓存分开后，仅缓存反而退化。两次失败后允许重选能恢复，属事后发现。下一步在新形状预登记对照。用户掌握状态未知，可先独立解释 D04 四种实现的写出映射和三窗时间。P7/P8 未变。

## 2026-12-22 后续冻结协议与开发候选封存

已冻结下一轮未见形状对照协议，入口为 `configs/paired_agent_freeze_v1.json`，封存记录为 `流程/实施证据/多算子优化平台/engineering_workflow/operator_skills/all_v2/paired-agent-freeze-v1.json`。协议预登记 MatMul、LayerNorm、ReduceSum 各两个 H01/H02 形状，fixed、blind_single_g0、feedback_single_g0、diverse_recovery 四臂，三个种子，每臂四个候选机会。A/A 两个进程、A/B 三个进程、同卡绑定、完整调用 wall、2/3 主要判据和停止规则均已冻结。当前 `execution.model_dispatched=false`，尚未发起新模型或设备试次。

已用候选绑定三窗口账本生成 `流程/实施证据/多算子优化平台/engineering_workflow/operator_skills/all_v2/development-freeze-v1.json`。窗口 1、3 为 100/100 编译、正确性和严格 wall 通过，窗口 2 原始 99/100 及 ReduceSum L03 1.4891 倍事件保留。当前状态仍是 `development_freeze_candidate`，formal_performance_eligible=false。未完成门禁为 v2 source-bundle 父版配对、gfx936 设备包 ELF 导出、官方隔离发布镜像和正式 operator release manifest。服务器正式工作树仍有人工未提交改动，本轮未覆盖。

## 2026-12-22 留出 shape-set 接入

新增 `configs/paired_agent_holdout_v1.json`，版本 `paired-agent-holdout-v1`，只包含冻结协议中的 MatMul、LayerNorm、ReduceSum 各两个 H01/H02 形状。`optimization/shape_registry.py`、`runner/task_registry.py`、`runner/weekly.py`、`optimization/v2_contract.py` 和 `agent/source_campaign.py` 已支持该注册表，并拒绝未注册的 shape spec。新增 `scripts/prepare_paired_agent_holdout.py` 通过真实 TaskAdapter 生成 readiness，当前状态 `ready_for_server_input_materialization`，三个 task hash 和全局 shape-set hash 已写入 `流程/实施证据/多算子优化平台/engineering_workflow/operator_skills/all_v2/paired-agent-holdout-readiness-v1.json`。

本轮只完成执行前合同接入和离线验证。10 项留出与冻结定向测试通过。没有发送模型请求，没有物化服务器输入，没有 GPU 运行。下一步是 BW1000 八卡准入、同卡保存输入和正式派发前的镜像/设备包门禁。

随后发现原 `hash_files` 将 Windows 反斜杠和 Linux 正斜杠路径直接纳入 task hash，造成同一任务在两端哈希不同。`runner/task_registry.py` 已改为稳定文件加 POSIX 相对路径，并增加 bytecode cache 回归。Windows 与 BW1000 overlay 现在得到一致哈希：MatMul `e61db42d...`、LayerNorm `117f9379...`、ReduceSum `590629c9...`。在服务器隔离 overlay `/home/ubuntu/tmp/paired-agent-holdout-v1-20261222-4c3c26b/` 已完成三项保存输入物化，归档和 manifest 哈希见 `paired-agent-holdout-materialization-v1.json`。没有编译、计时或模型派发，正式服务器工作树未修改。

修复 `v2_lifecycle` 对留出形状仍写死 `S01-lifecycle` 的问题后，服务器同一 overlay 重新生成三个 G0 报告，全部编译和完整正确性通过。runtime 6、PCI `0000:bf:00.0` 上完成每任务两个 A/A，汇总见 `paired-agent-holdout-baseline-aa-v1.json`。MatMul H01/H02 约 1.531/0.845，LayerNorm 约 6.162/7.654，ReduceSum 约 1.237/1.552，均为对 PyTorch 的开发诊断值。新增 `paired_agent_holdout_controller.py` 展开 36 个冻结序列并计算任务级 A/A 晋升线，当前计划状态 `baseline_and_aa_ready_pending_model_dispatch`。模型仍未派发。

## 2026-12-19 普通 MatMul 长 K 非对称 MMAC 路由复测

- 延续全算子 v2 批次，在独立 overlay `/home/ubuntu/tmp/diverse-g0-v1-server-test-20261219/runner-project-round3-allops/` 使用 card5、runtime index 5、PCI `0000:b8:00.0`。正式服务器工作树未修改。
- 针对 L03 `512×4096×4096` 和 L04 `4096×512×4096` 做了单轴对照。将普通 MatMul 的 `128×128×32` 改为宽向 `128×256×32`、长向 `256×128×32`，十形状编译和正确性均通过。完整计时报告 `20261219_223528_272817_d88e4d`，独立同卡复测 `20261219_223900_414183_3e9db1`。两次 wall 几何平均约 `1.233x`、`1.243x`，复测中 L03 `1.361x`，L04 `1.298x`。
- 该收益相对同一报告中的 PyTorch/reference 分母。相对原 MMAC `128×128×32` 候选，L03 由约 `1.225x` 提升到 `1.361x`，L04 由约 `1.178x` 提升到 `1.298x`。相对最初 Scalar G0，提升更大，但不能把两种分母混为一谈。
- 负向单轴实验已保留。矩形 `64×128/128×64` 路由使 L04 明显退化，BK64 低于 BK32，拆分 Bias+SiLU 使大矩阵继续变慢，`256×256` 输出块因寄存器压力严重退化到 L03/L04 约 `0.306x/0.371x`。这些结果作为停止依据，不晋升。
- 融合 MatMul+Bias+SiLU 不复用普通的大块路由。FP32-MMAC 的最终生产策略候选报告 `20261219_224344_712460_c983c1`，十形状正确，wall 几何平均约 `1.327x`，L03/L04 约 `0.841x/0.815x`。融合的 `128×256` 试验报告 `20261219_223611_318449_6ed13e` 将 L03 降到约 `0.479x`，因此保留融合专用 `128×128×32`。一次生成候选的 `NameError`（`fused_tiles` 依赖未注入）报告 `20261219_224132_577008_c2b3e8` 已修复，并由最终正确性报告 `20261219_224220_874282_57fccf` 覆盖验证。
- 补测融合的较小非对称块 `64×128`（L03）和 `128×64`（L04）仍退化，报告 `20261219_225522_416405_b896fe`，L03/L04 约 `0.762x/0.451x`，几何平均约 `1.233x`。这进一步支持融合路径固定 `128×128×32`，暂不继续扩大融合块搜索。
- 融合线程数从 256 调到 512 的控制变量也未通过收益门槛，报告 `20261219_225759_449700_565c32`，L03/L04 约 `0.755x/0.695x`，几何平均约 `1.319x`，低于 256 线程的约 `1.327x`。融合路径停止继续做 tile/线程微调。
- 本地 `optimization/matrix_mmac.py` 现在区分 `tiles()` 与 `fused_tiles()`，普通长 K 路由允许 `128×256`、`256×128`，融合保持 `128×128`。`tests/test_matrix_mmac.py` 增加两类路由断言。Windows 定向 unittest 仍受既有 Linux-only `fcntl` 导入阻断，直接路由断言、Python 语法检查和 `git diff --check` 已通过。
- 最终普通 MatMul 生产策略候选报告 `20261219_224255_281315_e730ae`，正确性为 `provisional_pass`，十形状 timing 完成。当前仍是 `development_only`，未晋升 P7 冻结或正式默认发布。下一步应做 `runner.compare --experiment source-bundle` 的候选/父版配对确认，并在确认前保持融合与普通路由分离。
- 按持续规则做跨算子健康检查。ReduceSum 十形状报告 `20261219_224922_512146_59631d` 和 LayerNorm 十形状报告 `20261219_224950_550170_3a7f5c` 均编译、正确性和 timing 通过，wall 几何平均分别约 `1.059x` 和 `3.328x`。它们未修改源码，只用于确认本轮矩阵路由改动没有造成旁路回归。
- 尝试使用 `runner.compare --experiment source-bundle` 做普通 MatMul 候选/父版正式配对时，工具因直接 runner 报告缺少 `source_candidate_id` 和同一 prepared launcher binding 而拒绝。这是评测协议门禁，不是算子失败。当前保留两次同卡完整复测作为开发证据，正式配对仍待通过登记候选入口重跑。

## 2026-12-19 D08 大方阵 MMAC 路由优化

- 在 `optimization/matrix_mmac.py` 中加入受控的大方阵路由。对 `M,N,K >= 1024` 且 `M,N` 为 128 倍数的 MatMul 使用 `128x128x32` MMAC tile，其他已验证路由保持不变，小形状仍回退 Scalar FMA。新增静态断言覆盖 `1024^3 -> (128,128,32)`。
- 服务器重新扫描 8 张卡后，card4–card7 空闲，沿用 card5，runtime index 5，PCI `0000:b8:00.0`。基线、候选和独立复测均设置 `HIP_VISIBLE_DEVICES=5`、`HLK_DEVICE_INDEX=5`、`HLK_DEVICE_PCI=0000:b8:00.0`。
- 新候选在独立目录 `/home/ubuntu/tmp/diverse-g0-v1-server-test-20261219/runner-project-round2-d08/` 完成 MatMul 八形状编译和正确性验证。候选报告 `20261219_210420_520447_0b4c48`，状态 `provisional_pass`，八形状均通过。
- MatMul 相对 PyTorch/reference 的 wall speedup 为 D01 1.491x、D02 1.528x、D03 1.453x、D04 1.451x、D05 1.140x、D06 1.028x、D07 1.253x、D08 1.248x，几何平均约 1.312x。D08 从上一版约 0.708x 提升到 1.248x。独立复测报告 `20261219_210515_351511_bcef60`，几何平均同为约 1.312x。
- 同卡 Scalar FMA 基线报告 `20261219_210450_090507_af7673`。MMAC 相对 Scalar 的 wall 比值为 D04 3.194x、D05 2.091x、D06 1.917x、D08 6.010x，D01/D02/D07 约 1.00x，说明主要收益来自大形状算法路径而非计时噪声。
- 复查生成 HIP 产物 `.../20261219_210420_520447_0b4c48/generated/kernel_1024_1024_1024.hip`，确认包含 `__builtin_hcu_mmac_f32_16x16x16_f16`，输出索引按 128 tile 展开。当前报告没有动态 occupancy、LDS 或寄存器字段，因此不把静态源码推断写成资源实测。
- 按持续规则在同卡完成 ReduceSum 和 LayerNorm 全 8 形状回归。ReduceSum 报告 `20261219_210728_497884_faac37`，八形状正确，wall 几何平均约 0.931x，短形状仍退化。LayerNorm 报告 `20261219_210748_535041_cb98fc`，八形状正确，wall 几何平均约 2.452x，继续作为正对照。
- Windows 本地 `tests.test_matrix_mmac` 仍受既有 `optimization.jobs` 的 Unix-only `fcntl` 导入阻断。直接路由断言和 `git diff --check` 已通过。服务器候选使用独立 runner 完成真实编译、正确性和计时，未修改正式服务器工作树。
- 对 D08 进一步做同卡 BK 参数筛选，BK16 报告 `20261219_210957_057734_29cbdb`，BK64 报告 `20261219_211025_667018_64617c`，两者均正确。八形状 wall 几何平均分别约 1.307x 和 1.275x，D08 分别为 1.183x 和 1.051x，均低于 BK32 的约 1.312x 和 1.247x。BK32 因此保留，BK16/BK64 不晋升，停止继续扩大该局部搜索。

## 2026-12-19 全算子 v2 形状验收批

- 按持续规则扫描 8 张卡，两次采样均显示 card4–card7 空闲，选择 card5，runtime index 5，PCI `0000:b8:00.0`。本批所有基线、候选和复测设置 `HIP_VISIBLE_DEVICES=5`、`HLK_DEVICE_INDEX=5`、`HLK_DEVICE_PCI=0000:b8:00.0`。设备记录保存在服务器 `runner-project-round3-allops/device-selection.json`。
- 在独立 overlay `/home/ubuntu/tmp/diverse-g0-v1-server-test-20261219/runner-project-round3-allops/` 中同步当前 HEAD `b8a951630863fcff2b400daeae904b87ef9d9062` 的 runner、任务契约、v2 shape registry 和算子源码，未修改正式服务器工作树。
- 10 个核心 v2 任务共 100 个形状完成编译和正确性检查，全部 `provisional_pass`。任务包括 AddReLU、SiLU、SwiGLU、ReduceSum、Softmax、RMSNorm、LayerNorm、Residual+RMSNorm、MatMul 和 MatMul+Bias+SiLU。阶段报告位于 `reports/v2_check`，逐任务报告为 `20261219_212715_440599_486826`、`20261219_212731_086526_392a23`、`20261219_212746_350210_d1b283`、`20261219_212802_507625_8c9c4a`、`20261219_212818_626349_23134e`、`20261219_212836_298828_d42f34`、`20261219_212852_800062_00225d`、`20261219_212910_303411_6125a0`、`20261219_212928_021102_de41b1`、`20261219_212949_089161_bdd9e6`。
- 默认源码 v2 全形状完整调用计时均完成。wall 几何平均分别为 AddReLU `2.036x`、SiLU `1.741x`、SwiGLU `2.240x`、ReduceSum `1.065x`、Softmax `2.275x`、RMSNorm `5.891x`、LayerNorm `3.327x`、Residual+RMSNorm `7.017x`、MatMul `0.417x`、MatMul+Bias+SiLU `0.744x`。默认 MatMul 的 L03 仅 `0.061x`，默认融合 MatMul 的 L03 仅 `0.074x`，确认 Scalar G0 算法起点不足以支撑全形状优化。
- 已验证 MMAC MatMul 候选完成 v2 十形状正确性，两次同卡计时报告为 `20261219_213605_570524_78d207` 和 `20261219_213653_919830_5e268f`，wall 几何平均分别约 `1.074x`、`1.071x`。相对默认 Scalar，L03 约 `15.48x`，L02 约 `5.99x`，L04 约 `6.42x`，M04 尾部形状仍回退 Scalar，约 `0.453x`。
- 首次 FP16 中间累加的融合 MMAC 候选在大形状数值失败，报告 `20261219_213743_428559_70456d`。失败集中在 L01–L04，表现为 FP16 舍入顺序超出原容差。使用显式路由和 FP32 中间累加后，候选报告 `20261219_213841_824313_e52fb9` 通过十形状正确性，两次完整计时报告为 `20261219_213912_563205_7533ba` 和 `20261219_214009_917327_f4610c`，wall 几何平均约 `1.257x`、`1.252x`。相对融合 Scalar，L03 约 `10.36x`，L04 约 `3.47x`。
- v1 runner 的历史开发形状批也已完成 10 个任务计时，实际覆盖 72 个形状。此前进度消息把它写成 80 个，已按报告修正。v1 报告位于 `reports/allops_check` 和 `reports/allops_timing`。
- 原始证据归档为本地 `tmp/2026-12-19-diverse-g0-v1-implementation/2026-12-19-all-operator-v2/allops-v2-evidence-20261219.tar.gz`，SHA-256 为 `9dc75c9837e0e078b6cb137a95a2f43fe905c32d2557e0be3e20a0a39f3e1a51`。本批仍是开发验收证据，未申请 P7 冻结。下一步优先处理 MatMul/融合算子的尾部路由和数值合同，再考虑将 MMAC 候选纳入正式默认路径。

## 2026-12-19 双 G0 模型实测增量

- 已连接 `dcu-hlk` 并重新扫描 8 张 HCU，选择 runtime index 7、PCI `0000:9e:00.0`。五次采样均满足 0% GPU busy 和约 63.97 GiB 空闲显存。设备选择记录在服务器 `/home/ubuntu/tmp/diverse-g0-v1-server-run-20261219-matmul/device-selection.json`。
- 在独立 overlay 中派发两个模型请求。MatMul scalar FMA 候选为 `9fedb48db4827508ba51933f2f1a36c905242e58286dfa3943242d3bd78bc59a`，MMAC fragment 候选为 `7e938452162623906a6ab6d353637d9fef43ed1bcea77a7694fbbcb73e2abf27`。两份源码的算法族结构审计通过，源码哈希和指纹见服务器 `structural-audit.json`。
- 两个候选的同卡直接 runner 编译均失败，未进入数值或计时。scalar FMA 报 TileLang 语义检查拒绝并行循环中的 `tl.tileop.fill`，报告为 `/srv/hlk/reports/evaluations/20261219_201405_554446_d5cd0b/report.json`。MMAC fragment 报 `NameError: name 'i' is not defined`，报告为 `/srv/hlk/reports/evaluations/20261219_201425_914084_796db0/report.json`。
- 隔离 generation 流程另受冻结 Docker 镜像缺失影响，错误为 `No such image: sha256:1d458166e8ae521516dd9a025f100685cf5d2809eeb419539a11d8b66f340242`。group 已记录为 `evaluation_blocked`，没有选出胜者，也没有启动后续 optimization campaign。两个模型响应和失败日志保留在服务器 `/home/ubuntu/tmp/diverse-g0-v1-server-run-20261219-matmul/`。

## 2026-12-19 双 G0 控制器搭建增量

- 本地已把双 G0 改造落成可测试的最小协议。`agent/generation_kernel_checks.py` 增加严格模式，统一拒绝 `with T.Parallel(...)`、未绑定并行索引、并行体内 `T.alloc_fragment/T.alloc_shared` 以及 `T.clear/T.fill`。
- `agent/generation_family_contract.py` 登记 `scalar_fma` 和 `mmac_fragment` 两个 MatMul 算法家族，并提供无执行的源码标记检查和稳定逐形状选择函数。`agent/diverse_generation.py` 保存双家族组状态、等预算候选、基础设施阻断和继承交接。
- `agent/generation_failure.py` 把候选源码错误与基础设施阻断分开记录。`contract_source_v6` 生成流程现在会在 CandidateStore 登记前执行严格预检，配置可通过 `algorithm_family` 注入家族约束。
- 新增配置 `configs/matmul_generation_families_v1.json`、`configs/source_generation_matmul_scalar_fma.json` 和 `configs/source_generation_matmul_mmac_fragment.json`。API 文档与诊断事实补充了 `T.Parallel` 绑定语法和 whole-tile 作用域规则。
- 聚焦测试 `tests/test_generation_kernel_strict.py`、`tests/test_generation_family_contract.py`、`tests/test_generation_failure.py`、`tests/test_diverse_generation.py` 共 15 项通过。Windows 本地运行全部 generation 测试仍被既有 `optimization.jobs` 对 Unix `fcntl` 的依赖阻断，未将该环境问题计为代码失败。尚未重新派发模型或覆盖正式服务器工作树。
- 同一改动已复制到既有服务器临时 overlay `/home/ubuntu/tmp/diverse-g0-v1-server-test-20261219/`，未写正式工作树。服务器 overlay 的新增测试 15 项、既有 `test_generation_flow.py` 9 项、`test_generation.py` 7 项、`test_generation_checked_repair.py` 11 项和 `test_generation_contract.py` 19 项均通过。仅做了 family prompt 离线构造检查，没有重新派发模型或运行 GPU 候选。
- 使用服务器已保存的两个模型响应做离线回放，新严格预检准确重现了 scalar 分支的 `fragment_allocation_inside_parallel` 和 `tile_fill_inside_parallel`，以及 MMAC 分支的三个 `parallel_context_manager`。两个源码都满足各自算法家族标记，说明新门禁能区分“结构差异存在”和“TileLang 作用域非法”。

## 2026-12-19 方案完成后的多算子回归

- 按持续执行规则扫描并绑定 BW1000_H 的 PCI `0000:b8:00.0`，设备映射 runtime index 为 5。一次只设置 PCI 的运行被准入检查拒绝，记录为 `platform_error`，随后按 `HIP_VISIBLE_DEVICES=5`、`HLK_DEVICE_INDEX=5`、`HLK_DEVICE_PCI=0000:b8:00.0` 重跑，未计入算子失败。
- MatMul、ReduceSum、LayerNorm 各自完整 8 形状正确性回归通过。报告分别为 `20261219_204712_244640_70ca0f`、`20261219_204738_633546_819535` 和 `20261219_204751_787665_ffbb51`。
- 同卡完整调用计时也通过，当前默认实现相对参考的 wall 几何平均比分别为 MatMul `0.747x`、ReduceSum `0.948x`、LayerNorm `2.423x`。MatMul 最差 D08 为 `0.210x`，D04–D06 约 `0.46–0.55x`，显示大形状和尾部路径是首要问题。ReduceSum 只有 D04、D08 超过参考，最差 D07 为 `0.788x`。LayerNorm 八个形状均超过参考，最低 D01 为 `1.645x`。
- 这些是当前默认实现的回归基线，不能归因于本次双 G0 控制器改造。下一轮优先用 MatMul 的 scalar/MMAC 双家族做真实结构候选，先解决 D04–D08 的正确性、尾部覆盖和 MMAC 设备图，再对 ReduceSum 检查分段归约和启动开销。LayerNorm 暂作正确性和性能正对照。

## 自适应多轮优化开发小试

[三点开发小试](../../tasks/plan.md#三点开发小试结论)已结束。项目进展2在独立分支 `codex/raw-g0-agent-study` 实施，服务器 `adaptive-01` 已用完 6 次请求，三题均保留初版。MatMul L01 的强版本采用空闲窗口补核。分块编辑修正仅离线回放，未测性能。本次结论未达到冻结申请条件。用户要求只做小试，冻结与完整实验须事先获得明确授权。

## 分轮提案与完整复核

adaptive-02 已在分支 3331c80 完成。结构化联合参数菜单最多提供 12 个代表组合，离线验证 36 个合法变换，16 项回归通过。LayerNorm L03 第一轮从约 31.50 µs 降到约 16.99 µs，接近强 F，第二轮约 17.46 µs 后回退第一轮。MatMul 第一轮历史候选约比父版慢 1.2%，第二轮数值失败。ReduceSum 首轮同图早停。新增四次请求，三题均无超过强 F 的确认收益。未申请冻结。

[M04 生成与交接小试](../../tasks/plan.md#bw1000-小试结果)已结束。新生成的两份正确 G0 在专项入口无法直接识别，换入共同框架后目标设备图和可编辑程序一致。没有修改默认配置或启动新三轮。下一步先让专项入口保留真实 G0，回放 15 份历史交付后再考虑共享首轮的有反馈与无反馈对照。证据位于服务器 `matrix-exploration/g0-guidance-pilot/`。

study-01 全部完成，continue-search.log 为 completed search。`analysis.study_results` 已逐轮复算 15 个起点及 6 对共享首稿，主要判据 2/15、共享首稿 0/6，没有任何目标达到 2/3 的重复性要求。按原停止规则暂停扩大模型调用。每题三个 G0 源码不同，但目标形状共同框架设备图相同，不能把它记成异构算法起点泛化成功。[完整解释](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#十五起点与共享首稿复核)。本轮服务器任务均已完成，无需继续等待或重发。保护本地尚未提交的 operator_queue 相关改动，它们未部署到本批实测服务器。

2026-12-16 [整版复核](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#最终整版结果)完成，combined-02 六窗 92/100，transfer-on-9e 三窗 46/50。transfer-03 中断记录保留，已停其空闲等待进程。study-01 的 15 份首稿均已派发。继续核对 continue-starts-b.log 和 continue-search.log，六窗和迁移已完成，无需重发。

[研发试验](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#分轮提案与归因实测)第二批过门禁，27/30 个新图计时。融合 M04 后续轮次对首轮的三窗最小增益 6.04%，与无反馈同图。原始证据见[索引](../../流程/实施证据/README.md#三轮探索与整版复测)。目标模块为 combined-02，首轮迁移 transfer-02 需保留其数值失败。transfer-03 修复后单列。发生负载争用时按原 PCI 恢复，先查 continue-six、continue-three、continue-starts 日志和对应派发回执，禁止重复派发。study-01 按预注册起点顺序生成，已确认截断允许在原预算内修复，未知状态不重发。

## 2026-12-15 六目标单核搭建

用户要求先搭建，再完整测试。[单核入口与边界](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#六目标单核工程搭建)已接入 shape-search，代码 `498d666`。42 项离线回归通过，六个目标的 17 个映射变体和人工结构改写仅验证了源码与配置。未派发模型或启动 GPU 试验。保留 matrix-feedback 冻结版与 93/100 历史验收。新开发批尚未开始，多发射、工作区和全量迁移不能记为已完成。

## 2026-12-15 M04 分支首测

[单核开发结果](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#m04-单核探索)。T01、T02 已复算与编译对照，T03 至 T05 已打通 M04 单核、探索父版和同卡配对 Profile，仍需补齐检查项。固定对照及三轮均未晋升。7 次模型请求已结束，未启动 30 次开发批。继续用下文 matrix-feedback 冻结清单。第二轮曾继承较慢父版但重复提交，下一步优先约束修复目标与实际改动，验证断点恢复和盲组隔离。

## 2026-12-15 三轮算法探索方案待实施

[实施方案](../../tasks/plan.md#三轮-agent-的算法探索与验证计划)与[清单](../../tasks/todo.md#算法探索实施清单)已登记。本次只做规划，未改源码、未运行模型或上卡。下一步从 T01 只读复核九份矩阵响应与历史 30 份源码决策开始，随后隔离编译错误和 M04 主区与边缘耗时。工程对手沿用下方冻结版，研究对照另用独立验对的 G0。新协议与开发放行条件须在试验前冻结。

## 2026-12-15 三个矩阵形状增量试验完成

[实测与下一步](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#三个矩阵形状的增量试验)。最新开发清单在 shape-search/results/matrix-feedback/frozen/release.json，SHA-256 `d4cda1bd8509cebf297a5dcaf712c97fe44cd52a0c4c8ecc1a4214ca5737d8fb`。6 号卡，M04 采用固定 BK16。三个形状均未超过 1.5×，无后台实验。保留九次请求和两次独立重放，后续协议变更另建试验。全量成绩暂不更新。

## 2026-12-15 首批恢复与模型核体确认

最新[开发候选](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#历史分支恢复与融合-l04-试验)在服务器 shape-search/results/body-diagnostic/frozen/release.json，摘要 `797f2ec66a3ba0af33282a52bdbde9da7c979560178022d5f01767c61d92cd90`。7 号卡历史固定分支三项已恢复，5 号卡融合 L04 单级暂存改写已合入，后两轮未再提速。无后台任务。旧全量仍为 93/100。后续须用新记录验证非方形分块、普通 L01 和 M04。真实计时镜像见主文档，通过进程级 HLK_SCORING_IMAGE 绑定。不得重用旧三轮的输出目录。

## 2026-12-15 复测后的下一阶段设计

[改进方案](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#六窗验收后的改进方案)已写入主文档。本次仅复算历史记录并制定方案，未更换交付版本或启动新实验。下一项为候选归属、重放校验和 A 批历史候选复核。新旧测量和研究对照须分开记录。

## 2026-12-15 六窗全量复测已结束

已合并三处胜出核体并完成 100 个形状的[同卡验收](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#合并版六窗验收)。6 号卡 results/body-acceptance 保留冻结版本、60 份主测及 60 份对照。Add+ReLU M01 参考端波动复核单列，主测 93 项通过。无后台任务。

## 2026-12-15 核体改写实卡复测完成

已在 6 号卡完成两组五个目标并复算，队列结束。详见[五项复测](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#五个目标的同卡复测)。保留独立候选与同卡证据，旧的离线断点已过期。下一步合并并做完整回归，勿把本轮结果直接加到历史达标数。

## 2026-12-15 首批核体改写待实卡

见[断点与恢复入口](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#首批模型改写与断点)。服务器 shape-search/results/body-search 保留 14 个模型回执，已完成离线检查和 4 次修正。25 次准入失败，未跑新候选。下一项从 layer feedback 进入设备阶段，复用原请求预算。没有后台任务。

## 2026-12-15 十算子源码对照

已核对主测 30 份反馈请求及 20 份父版与交付源码，见[改造方案](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#从调度选择到核体改写)和[证据索引](../../流程/实施证据/README.md)。本次只分析与设计，未更改搜索策略或重跑性能。下一项是让模型看到并能改写当前形状真正执行的函数。

## 2026-12-15 继承优化和三组对照完成

见[主测与补测](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#继承最优版本的三组对照)。shape-search/results/inherited-search/controlled 的主测、重新校准、独立复核、迁移、归一化补测都已结束。PyTorch 严格超过 1.5 倍为反馈 92、无反馈 93、固定 95。只有 3 个形状在同组首轮后继续取得可确认的改进。主动探索补测六项增益单列。维持旧证据，避免重复派发。未证明反馈优于固定策略。保留方向、reduce_replay 和第五周学习资料。

## 2026-12-15 调度选择直接对照

已完成 [十算子逐形状调度](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#逐形状调度与自主性对照)，搜索 90ec891，复算 07efb91。服务器 shape-search 的 results/paired-schedules 复用上一批 G0，独立于原始自由补丁结果。主测模型合并候选 59 项稳定获益，36 项双达标，整版回退后分别为 53 和 32。固定策略同为 59 项，双达标 38。直接比较 79 项相同、10 项持平、模型 3 胜 6 负、2 项不稳定。模型未显示整体优势。后续须冻结新几何和不同起点，研究模型能否提出固定调度集合外的机制，保留等预算对照。没有导师盲评，未判断本人掌握程度。

## 2026-12-15 全量开发测试完成

[十题结果](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#十算子完整开发复测)已由 0cb220f 的复算脚本检查。十题 100 形状，PyTorch 达标 74，G0 稳定获益 5，双达标 2。独立 MMAC 七项获益单列。服务器 shape-search/results/all-v2 主队列、补测和独立比较均已结束。历史中断记录保留，勿重新派发。工程下一项是将 MMAC 固定规则接入模型可选动作，并解决 LayerNorm、ReduceSum 无有效候选问题。用户学习状态未知，可先解释同一 MatMul 对两个基准的差异。保留接手时的方向内容和两个未跟踪 reduce_replay 文件。

## 2026-12-14 十算子完整开发复测

[批次说明](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#十算子完整开发复测)对应 shape-search 的 results/all-v2。已提交 f018ee2、66b6c43、9648060、6b684bf。服务器有串行模型请求和设备准入队列，接手时先核对 generate.log、progress.json、queue.log 与实际进程，避免重复派发。results/reduce-crosswidth 的 CPU、静态和历史回放已归档，开发面板实测仍须准入。方向下用户内容及接手时已有的两个 reduce_replay 文件均保留。本人掌握情况未知，可先解释不同 FP32 归约树为何可能同时接近 FP64 却互相超差。

## 2026-12-14 ReduceSum 新源码与行数复测

[新 G0 与扩展测试](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#reducesum-新源码与扩展行数复测)在 shape-search 的 results/reduce-general 完成。19d6fa8 完成编译点适配与扩展门禁，G0 b1988329c563，补偿版 bdbc905694ef。四项稳定获益。4096 行原 G0 超差，不报加速。作业已结束，方向下原改动未动。工程下一步验证新列宽和独立输入。本人掌握情况未知，可先解释 G0 一致性与 FP32 参考误差的区别。

## 2026-12-14 ReduceSum L04 保序归约

[保序归约实测](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#reducesum-l04-保序归约)在 shape-search 的 results/reduce-order 完成，代码 3f7f9a2、45ae3c0。模型版 436df802b43d 通过独立开发复核，固定版最终设备图相同，未证明模型独立增量。保留此前全部版本。测试已结束，方向下用户改动未动。下一步迁移保序规则到不同生成起点。本人掌握程度未知，可先解释 XOR 64 与 Wave 内合并的顺序。

## 2026-12-14 ReduceSum V3

[硬件诊断和组合实测](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#reducesum-v3-硬件诊断与组合搜索)在原 shape-search 的 results/reduce-v3 完成，4d762de、fc3f41f 已推送。两臂同轮找到 L02 dual_v2_t256，专项约 1.03×，整组未过，保留 3fb029cf23a2。未推进其他算子，所有本轮作业已结束。方向下原修改未动。工程下一步分离 L04 归约次序和加载策略。本人学习状态未知，可先用 L02 解释专项与整组噪声门槛。

## 2026-12-14 ReduceSum 精简反馈

[三轮机制切换](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#reducesum-精简反馈与机制切换)在原 shape-search 的 results/reduce-adaptive 完成。b8147ad 限三个反馈指标，沿用 4e06e6ccdb85 和 2ade38c6f859。两次模型与一次控制器，五分支持平，L04 pack4 拒绝。无新增收益。首次旧版对照不稳定，重新准入后持平。作业全部结束。

## 2026-12-14 ReduceSum 新生成起点

[完整复测](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#reducesum-新生成起点完整复测)在原 shape-search 的 results/reduce-endpoint 完成。149bef8 新 G0 4e06e6ccdb85、新组合 2ade38c6f859，与 3fb029cf23a2 十项持平，保留旧版。首次终验 M03 波动超限，独立同卡重测三项获益、双达标 1/10。L02/L04 两轮行分组正确但无收益，尚未证明 Agent 增量。作业结束。

## 2026-12-14 ReduceSum 三分支

[同提案预算对照](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#reducesum-三分支与模型对照)已在原 shape-search 的 results/launch-study/wide 完成。两组选中 3fb029cf23a2，新增 L01 pack2，保留 M03/L03。G0 获益 3/10，双达标 1/10。作业已结束。6689ec1 增加编译资源及修复旁支判定，独立目录验证。旧计划绑定旧源码，下一次实验另行冻结。

## 2026-12-14 ReduceSum 双行组合与启动器

4ebabf7、f19be20 接入 prepared 和多分支继承。原 shape-search 下 results/launch-study 的 start、confirmed、wide 对应新基线、组合和已冻结未执行的宽行计划。fcfc318e8d8f 对同路径 G0 的 M03 1.252–1.289×、L03 1.669–1.673×，其余持平。对 PyTorch 10/10、双目标 1/10。本轮无模型请求，旧留出仅作回归。见[数据](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#reducesum-启动路径与双行组合实测)。作业已结束。

## 2026-12-14 ReduceSum 宽行有限搜索与空核诊断

实卡版本 35d0945。固定和模型各三个提案，五次回退 L04 后重新验对，未新增稳定收益，保留 010515ec16a4。六个预登记开发留出全部回退通过。a273381 加固验收，版本 3 需新冻结。三个同卡进程的空核诊断显示 9/10 个原配置含分配耗时超过双基准目标。下一步独立核对 prepared launcher 和 ctypes，对两条路径分别复测 G0 与候选，主机收益与内核收益分列。L03 需拆分网格调度效应，L04 需核对流量和精度。全部作业结束，未推进 Softmax、正式盲评或多起点消融。见[结果表](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#reducesum-宽行搜索与调用成本实测)和[归档索引](../../流程/实施证据/README.md)。

## 2026-12-14 ReduceSum 逐形状先导完成

生成与质量入口 ee45cb6，逐形状先导 91b9b11。新 G0 b0cc7d0d5056 通过 26+170。固定搜索、两次真实模型排序均选中 010515ec16a4，只有 L03 每块两行，完整调用对 G0 约 1.2×，其余持平。六邻近回退 102/102。全部任务已退出。见[原始记录](../../流程/实施证据/README.md)、[表格及入口](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#reducesum-逐形状选择先导实测)和[未完成项](../../tasks/todo.md#生成-g0-后的优化改造)。该变换绑定一次生成哈希，单阶段三点都测，不能据此主张模型胜过调参。下一步增加独立机制、有限预算跨阶段挑战和预登记留出，保持双基准目标。

## 2026-12-14 优化模块改造设计

仅制定[方案](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#生成-g0-后的优化改造方案)，未改运行逻辑或新增跑卡。[R01–R12](../../tasks/todo.md#生成-g0-后的优化改造) 待实施。先复核 ReduceSum G0 的 L04 质量反例与旧评分回放，再做 M03/L03 无模型变换对照。此前 L02 配对虽全低于 1，候选相对四分位距 11.6%–20.4% 超限，按不稳定处理。后续将逐形状搜索、组合验收与同预算 Agent 消融分开。

## 2026-12-14 ReduceSum 重新生成与验收

独立生成两次，第一次交付在 v2 L04 超差，加入公开长行反例后第二次生成首发通过。G0 9f2c70bb6b86 经两个多轮预算后只有宽行修复版 93043b72125b 通过26项主检查，配对0/10达到1.5×，保留G0。两版各有同一行在两种流下与CPU FP32参考超差，附加检查168/170，同卡参考通过。严格验收未过。详见[逐形状记录](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md)及[证据](../../流程/实施证据/README.md)。本批作业已结束。

## 2026-12-14 Softmax 全自动验收

- 用户要求先完成 Softmax 各形状的全自动闭环与质量验收，暂停下一算子。登记父版闭环已完成，五次真实请求、两份有效候选、两次格式拒绝和一次重复补丁。两个有效候选均做两次 A/A 及三次独立全形状配对，未达每形状 1.5×，保留父版。父版与两候选各 170 项附加检查通过，合计 510 项。
- 固定旧镜像缺失已通过显式冻结可用镜像 `sha256:1dcedaa3229a479a7345d3ee014966b9c24fbdeeebb8dee572665eaf0cbbd67d` 解决。源码编译与设备包评分均在容器中，镜像、PCI、输入及 CPU16 绑定。新增镜像切换拒绝与严格目标传递，55 项 Linux 回归通过。附加验证经历参数、模块路径及 4 GiB 内存限制修复，原始失败记录保留，数值协议未改。
- 历史生成 G0 交接已验。原生成任务 `20261212_200230_603609_8b4edf`、源码 `c61eb2b54f8c…`，交付谱系和哈希已核对，未重生成。v2 新候选 `1747d41e512d…` 已在隔离环境通过 26 项检查。第一轮 G0 闭环两请求、两补丁均数值失败，安全回退，原 G0 最终三进程及 170 项附加检查通过。证据在 `softmax-v2/g0-handoff`，本地同名归档已校验 SHA。
- `aa8bf89` 增补 Softmax v2 的公开错误值与行和反例。第二批 `softmax-v2/g0-feedback` 已终态停止，三请求、两补丁。首稿EOF匹配失败，第二稿标量片段归约导致六形状数值失败，第三稿wave原语多传参数导致编译失败。失败观测已自动进入后续请求，未出现合格优化版。最终回退G0在三个独立完整评测及170项附加检查中通过。详细逐形状结果见[方案](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md)，原始包和摘要在[索引](../../流程/实施证据/README.md)。
- `105502c` 修复EOF匹配，重放原首稿可生成diff，未作内核成功计数。`6289dab` 补wave原语单参数提示与单元素片段范围说明。68项Linux回归通过，最后两项修复尚无新模型验证。所有本批控制器和GPU任务已退出。当前交接、门禁及回退有效，G0自动优化产出和逐形状1.5×均未通过，不推进其他算子。

## 2026-12-14 Softmax v2 首轮

- `8262efb` 加入四个专项与概率检查，`3ede0ef` 加入指数存储轴、行片段预测与反例。Windows 35 项、Linux 52 项回归通过。见[方案](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md)与[证据索引](../../流程/实施证据/README.md)。
- 同 PCI 三窗，256 线程对父版 L01 约 1.137×、L02 约 1.044×、L04 约 1.029×。原位缓存与父版图相同，手工 512 线程退化。保留注册父版。固定镜像缺失，`softmax-wide`、`softmax-cache` 已响应并待审，勿自动批准或重发。独立直接 runner 为开发观测，生成端 G0 和容器闭环仍待验证。下一项 RMSNorm 先核对权重广播、平方和、epsilon、输出舍入与宽行 Profile。

## 2026-12-14 ReduceSum v2 首轮

- `e023f61` 增加四个专项和数据集隔离，`0a476d5` 将阶段、资源、评分和单目标确认范围对齐。Windows 33 项、Linux 51 项相关回归通过。详见[方案](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md)与[证据索引](../../流程/实施证据/README.md)。
- 服务器独立目录的 `reduce-M04`、`reduce-L03-admitted` 均已收到真实模型响应并停在 awaiting_review，不自动重发或批准。固定容器镜像缺失，独立直接 runner 全形状配对后保留注册父版。M04 持平，L03 两行分组对父版三窗约 1.40–1.43×，对 PyTorch 初测 1.87×。L03 模型版有并行写警告，独立手工对照无此警告。未晋升，未完成生成端 G0 联动或多轮自动复测。下一算子为 Softmax 宽行缓存与分工。

## 当前交接增量：2026-12-13 MatMul v2 硬件感知候选第五轮直接复测

- 在服务器隔离 overlay `tmp/2026-12-13-BW1000硬件感知优化验证/v2-overlay` 中继续实施 MatMul v2。source campaign 第五轮候选 `951cec90ce71aae5dbc699a24da25172ee5d703b59951de5d8ce274494c55471` 修复了宽矩阵分派被后续 `threads<=128` 条件覆盖的问题。
- 自动 campaign 的容器入口因缺少 Docker 镜像 `sha256:1d458166e8ae521516dd9a025f100685cf5d2809eeb419539a11d8b66f340242` 退出 125。没有把该次结果算作候选失败。相同源码在隔离 overlay 通过直接 `runner.evaluate` 入口复测。
- 绑定物理卡 `0000:86:00.0`、未屏蔽运行时索引 4、进程内索引 0，shape-set `thesis-dev-v2-shapes`，摘要 `a6060175a1c9f61f20d305aae27d67d1a81cbab105f66c436a3a4948bb7a4a9a`。候选编译通过，22 个正确性案例通过，10 个性能形状完成完整调用 wall 测量。
- 用同卡直接 runner 的父版和候选报告计算父版相对加速。S01 1.030×、S02 1.026×、M01 3.186×、M02 3.179×、M03 1.674×、M04 2.370×、L01 1.649×、L02 9.147×、L03 43.816×、L04 17.423×。8/10 形状达到相对父版 1.5×，S01 和 S02 未达标。相对 runner reference 的比例单独保留，不能替代父版比较。
- 新增证据在 `tmp/2026-12-13-BW1000硬件感知优化验证/server-evidence/`，入口为 `matmul-v2-hw-aware-round05-summary.json`，原始父版、候选报告、候选源码和 campaign 同目录保存。该批仍是 `development_only`，动态 MMAC 利用率、occupancy、DRAM bytes 和活跃寄存器计数未知。
- 下一步应针对小形状设计保持父版回退或低开销专用路径，并补正式 `runner.compare` 配对确认和设备包分派审计。当前已有独立 direct-runner 重跑，但还不能把它写成正式配对确认。不能因大形状显著收益而宣称十形状全部达到 1.5×。
- 已做一个仅针对 S01 的 16×16 tile 诊断候选。22 个正确性案例通过，但相对 runner reference 为 1.453×，低于第五轮候选的 1.482×，已保留为失败诊断，不晋升。该结果支持小形状优先控制启动/调用固定开销并保留父版或成熟库回退。
- 另做 L01 单轴诊断，将 `512×512×512` 的输出列 tile 从 64 改为 128，保持 BM=64、BK=16 和 128 线程。两次直接 runner 复测均通过 22 个正确性案例，相对 runner reference 的 L01 wall 为 1.445× 和 1.448×，比第五轮候选的约 0.75×显著改善，但仍未达到 1.5×，暂不晋升。原始报告和源码在 `server-evidence/matmul-v2-hw-aware-round07-l01-*`。
- 已把 `matmul_bias_silu_v1` 接入同一 v2 overlay 父版评测。同卡编译和 22 个正确性案例通过，10 个性能形状完成测量。相对 runner reference 的 wall 比例为 3.388×、3.496×、1.007×、0.996×、2.073×、0.729×、0.903×、0.362×、0.074×、0.130×，L03/L04 是首要优化对象。报告为 `server-evidence/matmul-bias-silu-v2-parent-report.json`。
- 最后一轮按真实控制流覆盖顺序生成的 L01 修正候选已回传本地，报告为 `server-evidence/matmul-v2-hw-aware-round08-l01-final-report.json`，源码为 `server-evidence/matmul-v2-hw-aware-round08-l01-final.py`，源码哈希 `387939cd514705e4005b5db9e60523b4b0f769eeae30b6a661c6d011604d5416`。22 个正确性案例通过，但 L01 相对 runner reference wall 为 `0.886×`，M04 为 `1.071×`。因此早期 `1.445×/1.448×` 的 L01 结论已撤回，只保留为控制流覆盖风险的历史诊断。当前没有任何正式十形状晋升结论，下一步仍需 L01/M04 单轴实验、设备包审计和 `runner.compare` 配对确认。
- 本轮将 shape family 分派落实到本地 `resource_model` 和 `dispatch_policy`，并测试了源码级 small、square、wide、tall、irregular_tail 路由。r10 通过 22 个正确性案例，但 L01 只有 0.882×、M04 只有 0.509×相对 reference，说明统一分类路由会退化，已保留为反证，不晋升。后续必须对 L01/M04 分别做单轴实测并保留父版回退。相关计划为 `server-evidence/matmul-v2-dispatch-plan.json`，r10 报告和源码同目录保存。
- 2026-12-13 后续单轴搜索已完成并写入 `server-evidence/matmul-v2-single-axis-round09-summary.json`。r12/r13 只改 L01 tile，r14/r15 只改 M04 tile，r16 改全局线程，r17 采用形状专属 launch，r18 组合 L01 大 tile 与局部 256 线程。所有候选均通过编译和 22 个正确性案例。r17 是本批开发阶段最佳组合，L01 相对 runner reference `1.138×`，M04 `1.527×`，相对 v2 父版 10 个形状中 8 个达到 1.5×，相对 reference 7/10 达到 1.5×。L01 仍未达到目标，r17 尚未完成 `runner.compare --experiment source-bundle` 和独立确认，不能晋升正式父版。
- 新增 `optimization.dispatch_policy.audit_matmul_source_dispatch`，并接入 `agent.source_preflight.validate_sources`。它会在模型候选进入编译前检查 `_pick_tile` 的形状分支是否位于线程默认分支之后，防止形状参数被后续通用条件覆盖。新增测试后相关 v2 测试为 23 个用例通过，资源与协议回归合计 20 个用例通过。
- 继续完善其余算子方案。`resource_model` 新增行算子的 `row_shape_family`、`row_dispatch_plan` 和尾部填充浪费预测，`dispatch_policy` 新增 `build_row_dispatch_table`，硬件指导会把这些分派计划注入 ReduceSum、Softmax、RMSNorm、LayerNorm 和 Residual+RMSNorm 的 Agent 上下文。方案文档补充了按算子、形状族、机制、参数轴和回退路径的首轮执行顺序。相关回归为 48 个测试通过、22 个子测试通过，`compileall` 通过。

## 当前交接增量：2026-12-12 汇报三项主线重组（当前阅读入口）

- 用户要求先暂停实验并整理分享报告；当前原位维护的唯一成果是 [`学习/第四周任务/韩灵康_第四周学习与任务汇报.md`](../../学习/第四周任务/韩灵康_第四周学习与任务汇报.md)。本轮没有启动模型/GPU任务、没有提交或推送；用户明确表示需要推送时会另行通知。
- 报告现在按三项核心工作及两项扩展重组，每项都使用“方案→实验→问题与处理→结论”：Harness 三轮自主工具实验、算子生成系统、生成与优化联动；八算子大形状父版/优化版扩展；MMAC 矩阵乘扩展。第一人称只描述已核对的系统操作和证据，不把助手运行通过写成本人已掌握。
- 本轮报告核验：5个一级章节、11张表、28个本地链接和3张正文图片；文档底部保留六项后续改进方案，并补充实际优化路线及五个真实案例。报告 SHA-256：`349186a28432797a9aa1b7d4081574c847943e08d8f3dc76f5aecaa6962ac4a4`。来源集合核验 SHA-256：`0168a2aeeca5a2fa5a067e705c6d5702410c90fcd600f440e605f2d9a7404d9d`。
- 数据口径：Harness 39请求/54工具/5候选/2正确/0晋升/469272 tokens；生成八题首稿与预算内交付表，固定源码复验666次数值+666次生命周期全部通过、4个负例拒绝；联动两题各小中大三档，最终大形状对G0 ReduceSum 1.6374–1.6565×、Softmax 2.1374–2.1399×，小中持平；八算子大形状17获益/1持平/9退化；MMAC 27项正确性检查无超差、PyTorch直接配对范围已列入正文。
- 八算子大形状性能表明确是父版/优化版计时，PyTorch只作正确性参考，完整PyTorch大形状计时缺口已在报告中说明；MMAC/PyTorch范围由既有原始配对倒数得到，无新增实验。原报告备份、脚本、图片和证据均保留于既有任务/temp及证据目录。
- 2026-12-13 已按用户指定名称生成教师分享包：[`韩灵康_第四周学习训练与核心证据.zip`](../../学习/第四周任务/韩灵康_第四周学习训练与核心证据.zip)。包内328个清单文件，展开约81.9 MB，ZIP约3.8 MB，报告链接已在包内验证，SHA-256：`e99f56c30b82d1e7878f2f483975ad4878d7fa3a8f57a0a21b60c593a5ab9c3d`。未带出缓存、隐藏评价数据、真值或密钥，未提交或推送。


## 当前交接增量：2026-12-10 GitHub 仓库建设

- 2026-12-12 用户最新要求**暂停继续推进，先整理已完成内容并同步原分享报告**。已停止独立学习根`learning/harness-improvement/`控制器及试次进程（原进程组3523490，已退出），`batch-state.json`为`paused_by_user`，禁止自动继续或重发未知请求。预登记六次A/B/C，仅ReduceSum A实际启动：7请求、6响应、8工具、0新候选，第7请求结果未知；B/C和Softmax未启动。已完成计时契约/首轮证据/C臂预检与实际变化反馈、5次提交统一预算、搜索结束恢复保护；14项CPU回归及整链19项、留出30数值+30生命周期自检通过。固定旧G0/采用版各三窗显示prepared路径下ReduceSum小形状1.743–1.804×、Softmax小1.736–1.747×/中1.553–1.556×，原ctypes路径均持平；属于宿主调用路径诊断，非新模型优化或生产发布。Softmax C3/C4各三次核Profile约13/53µs，ELF未报告spill，具体因果未定。已同步[原分享报告扩展五](../../学习/第四周任务/韩灵康_第四周学习与任务汇报.md#week4-generation-optimization-three-scales)、[学习实施计划10.1](../../学习/第四周任务/韩灵康_第四周学习与托管实施计划.md#learning-harness-improvement-plan)和[实验入口](../../学习/第四周任务/生成与优化实验/README.md#harness-improvement)，原章节/三档数据保留。公开[改进对照证据](../../学习/第四周任务/生成与优化实验/改进对照证据/manifest-sha256.json)50项＋清单，含冻结方法10文件；隐藏最终输入/种子/真值留远端，生产321项摘要未变。旧8个学习维护文件冻结于`历史实现/三档测试/`，旧三档终态不重开；未提交推送，报告需要推送时用户另行通知。

- 2026-12-12 重新授权的生成→第四周Harness三档测试已全部完成，纯学习线、未提交推送。ReduceSum/Softmax统一测D07 7×1003、D03 128×1024、D04 512×4096，FP16开发契约，完整八形状19项及专项检查，最终G0/PyTorch双基线三窗。ReduceSum生成ID `20261212_183621_552677_3d90b1`两请求交付G0 `df91cf577793…`，优化25请求/25工具/2源码，C1 `e825c8768835…`最终采用；C2仅改Python包装、设备图重复，不能计作独立有效内核优化。Softmax生成ID `20261212_200230_603609_8b4edf`首请求交付G0 `9eeb77f0bfc5…`，优化20请求/29工具/4源码；C1占位函数编译失败，C2缓存FP32整行/指数获益，C3线程128→256继续获益并最终采用 `a2c11eaff216…`，C4改512线程大形状对C3仅0.2551×而淘汰。最终两题小中对G0均持平；大形状ReduceSum对G0 1.6374–1.6565×、对PyTorch 1.0943–1.1125×，Softmax对G0 2.1374–2.1399×、对PyTorch 5.2124–5.2383×。最终12次A/A每次三形状均通过，门槛3%；Softmax独立行和396次通过。可信ctypes调用含正常分配、PyTorch Softmax含FP32/FP16转换，不等同工程prepared路径。已恢复证据切片、Profile分析和分类成本，7项CPU回归/GPU整链自检通过，按阶段取卡锁、模型等待不持卡锁。PCI 0000:86:00.0，独立运行根本批 `learning/three-scales/`终态completed，无在跑控制器；旧未知请求未重发，上轮38项证据保留。公开90项文件+清单导入[三档测试证据](../../学习/第四周任务/生成与优化实验/三档测试证据/summary.json)，摘要逐项核对，无最终隐藏种子/输入/真值。生产清单321项一致；原Harness和两个EGG文件未改。原汇报新增精简扩展五，原任务/图表保留；详见[当前入口](../../学习/第四周任务/生成与优化实验/README.md)。以后先读终态，不重复启动本批。

- 2026-12-12 用户要求撤回本次生成→第四周Harness→双基线学习扩展，之后再新增。已移除报告扩展五及相关当前待办，停用独立实验入口；原第四周Harness、报告三项任务/四项扩展、既有算子生成项目、共享Skill及毕设主线保留。原设计、五份候选、提示/账本/计时留在[已撤回实验目录](../../学习/第四周任务/生成与优化实验/README.md)供历史追溯，不自动继续、重发超时请求或新增实验；用户再次安排后重新设计。独立运行根为 `/srv/shaowenjie-storage/hlk-learning/week4-generation-harness-20261212`，本轮只停用其新增入口，未改写原证据。未暂存、提交、推送；EGG两个既有文件未动。

- 汇报全篇精简（2026-12-11，当前阅读版）：用户要求所有任务减少实验描述，现报告保留六章/四扩展、八图和核心结果表，正文描述按排除表格/链接的中文计数8491→1975字，约减77%。五张原始实验表逐字保留，生成八题成绩回查JSON，39链接通过。旧长稿仅在已有temp目录保留恢复快照，现维护文件不分叉；来源与当前摘要见原实施计划第9节。无新实验、未暂存/提交/推送，其他EGG文件未动。下列新增扩展说明按历史改稿过程理解。

- 汇报新增扩展（2026-12-11）：按用户要求，在现有第四周汇报第五章新增“扩展四：搭建简单的算子生成项目，接入模型并验证生成结果”，原三项扩展和任务次序保留。回查generation_parallel_writes14原归档、模型后端与配置，讲清生成/实机验对/反馈修复/交付流程。八题表区分七题原批次14/28首稿、25/28预算内与OP07最终4/4；固定源码16进程、666数值+666生命周期通过及4负例拒绝另列，不冒充生成成功率。并行写入12/16→16/16、LayerNorm尾列17/20→20/20与融合矩阵源码/协议问题分别解释。历史12月4日前实验不改标本周实测，无新模型/GPU/服务器实验；24个新增表值和60链接已核对。来源摘要和报告摘要记于原实施计划第8节。仅本地修改，无暂存/提交/推送；只读fetch因TLS握手失败。用户“任务报告需要推送时再通知”继续有效，其他任务的EGG文件未动。

- 汇报修订增量（2026-12-11）：用户指定WorkBuddy工作树的学习/第四周任务/gemini作为参考，已完整读取code_artifact.md与五图，复制至本地同任务gemini/并逐文件SHA-256核验；原位改写既有第四周汇报，保留“学习→任务一/二/三→三项扩展→收获”结构，每项内部讲实现、测试、数据、问题处理与结论。采用三层架构/工具/轨迹叙事，校正模块职责、A/A依赖、R08调用顺序、成本因果和速度比/延迟百分比。新增09/10两张核对后的PNG，取代Mermaid，原六图沿用；七形状MMAC完整表保留。43项数字、54工具事件及51链接核验，两新图已查看。来源与六个输入哈希在原实施计划第7节，过程文件复用既有temp目录。用户要求任务报告仅本地修改，需要推送会明确通知；本轮未提交/推送、无设备或模型实验。其他任务的EGG文档修改和egg_icml2026.md均未动。

- 用户确认：毕设工程是主线，也是后续研究本方向的起点；学习是配套过程，允许工程先行、本人逐步追赶，不设两条同等优先级主线。
- 私有仓库已建立并首次同步：<https://github.com/computerslearner/bw1000-operator-agent>，默认分支 `main`，导入检查点标签 `bootstrap/github-2026-12-10`。项目入口为根目录 `README.md`，日常同步规则见 `docs/仓库协作说明.md`。正式源码沿用根目录模块布局。
- 只读采集服务器 `/srv/shaowenjie-storage/hlk` 当前 448 项核心源码与配置，采集时 HEAD 为 `1deb7f63c0d1a948bea990a620f4de89386114f8`，有未提交改动，状态采集前后稳定。本地 14 项重叠源码与远端相同。原始文件哈希见 `docs/repository-source-manifest.json`。
- 毕设和学习的原 Git 历史都保留为合并祖先，导入前标签为 `archive/bw1000-before-github` 与 `archive/learning-before-github`。学习练习与记录正文保持字节不变，仅调整 `.gitattributes` 禁止自动换行；原 Git 元数据和 bundle 保存在忽略的 `tmp/2026-12-10-GitHub仓库搭建/`。
- 本轮不运行 GPU 或模型实验，未改写服务器工作树、Git 历史、依赖或在跑任务。旧摘要中的 `28/64` 等断点未在本轮重新确认，不作为当前运行事实。
- 第四周已有任务/汇报和 `.superpowers` 的本地执行记录，保留原身份；助手实验完成不代表本人掌握。当前本人学习状态仍需教学时根据实际操作确认。
- 下一项工程工作：先核对工程 `tasks/todo.md`、相关原始证据和 Antigravity 尚未落盘的决定，再选择一个工程任务；服务器切换 GitHub 版本前先只读比较，不直接 pull 覆盖。
- 下一条学习动作：沿用第四周块内 ReduceSum 任务，根据本人实际进度确定一条动作，不代填已掌握。
- 验证增量：原 Linux 软件基线 518 项/5 项错误，根因是工程上下文测试的契约根目录未一起替换。修正测试初始化后在服务器内存加载，518 项通过，原部署文件未修改。独立 Git 归档检出仍出现冻结投影配置原部署路径/派生哈希绑定及缺少空 `temp/` 的问题，单列到工程待办；不取消校验或重写旧实验来取得通过。
- 入库核验：1,992 个文件与本地字节一致；221 个原学习文件中仅 `.gitattributes` 作迁移配置调整，练习与记录正文不变；23 个维护入口链接可在仓库定位。450 项服务器采集源码的哈希、原 HEAD 和 Git 状态摘要复核一致。两份原 Git 历史与候选文件的凭据扫描未检出实际凭据。
- 2026-12-10 相关工作增量：已检索并阅读 EGG（arXiv:2606.26758v1）的阶段策略、三角色交接、消融及附录提示，见 `方向/EGG与BW1000毕设工程对照分析.md`。当前建议优先完善既有控制器的阶段约束、上下文交接与条件化专家先验；未实现这些增量、未跑新模型/GPU 实验。未定位可核验的作者官方代码仓库。保留既有数值、证据与确认协议，EGG 的 NVIDIA 指标/阈值和 top-k 展望不直接当作 BW1000 事实或本项目新颖性。

以下保留 2026-12-06 的历史交接摘要及来源索引；具体事实按当时记录理解，不自动作为当前状态。

---

- **项目根目录**：`D:\Job\毕业设计`
- **同步基线时间**：`2026-12-06 20:25`（覆盖 Codex 最新会话至 `2026-12-06 16:34`）
- **数据来源**：`C:\Users\34462\.codex\sqlite\codex.db`（共 14 条会话索引）+ 本地 8 份最新 `.jsonl` 会话全文 + 项目内 `AGENTS.md`
- **长期约束入口**：必先遵守本项目根目录 [AGENTS.md](../../AGENTS.md)（含 v2.0 统一算子规范、v6 完整工程主线、5090 学习与 BW1000/DCU 正式工程边界、8 卡同卡绑定与实证口径）

---

## 一、当前最新进度总览（做到哪一步了）

截至 `2026-12-06`，本项目已在 **“学习实训（第 1–3 周）+ BW1000/DCU 工程评测与优化平台（v6）”** 两条线上取得实质性阶段成果：

1. **第三周任务（`11/30 – 12/06`）已收口打包**：
   - 完成 Benchmark 原始样本、BW1000 选卡与设备上限测量（FP32 FMA 计算吞吐 + 跨缓存大数组复制持续带宽）、六组 Profile 与 Roofline、ReduceSum 两轮真实模型请求/响应/补丁与复测、R04 回放以及八算子扩展实验摘要。
   - 核心生产轨迹与 Skill 已打包并校验：`D:\Job\毕业设计\学习\第三周任务\韩灵康_第三周核心生产轨迹与Skill.zip`（约 5.6 MiB，解压后从 `README.md` 开始看）。
   - 项目内置两套自研 Skill 已落地于 `.agents/skills/`：
     - `bw1000-operator-profile`（当前 `v1.0.1`，R04 实测用的 `v1.0.0` 快照已随包保存）
     - `bw1000-operator-optimization`（含 elementwise / layernorm / matmul / matmul-bias-silu / qwen2-rmsnorm-bf16 / reduce-sum / residual-rmsnorm / rmsnorm / softmax 参考与校验脚本）
2. **项目自建最终盲评与证据归档完成（版本 `bw1000-project-blind01`）**：
   - **五基础算子 5/5 正确，3/5 达到完整八形状 GM ≥ 1.2×**（三独立评分进程支持）：
     - `Add+ReLU`：三进程 GM `2.3766 – 2.4001×`
     - `ReduceSum`：三进程 GM `2.3130 – 2.3261×`
     - `Softmax`：三进程 GM `1.7756 – 1.7957×`
     - `MatMul`：仍慢于库（`torch.mm`）
     - `RMSNorm`、`LayerNorm`：性能稳定性尚未确认
   - 证据包已回传本地并完成哈希校验（公开包 `4,778` 成员、私有评价包 `765` 成员，公开包 SHA-256：`86c3c7c15152484df1ce78f45eb2f31cb130ca1b5911dcb873394cb489950865`；隐藏样本/种子/真值留在服务器评价侧）。
   - M3 匹配实验、M4 成本核算已完成；E3/E4 如实保留缺项与负结果（不支持校准方法普遍更优）。
3. **独立 MatMul 专项优化方案已完成调研与实验设计（待上机验证）**：
   - 文档：`D:\Job\毕业设计\流程\md\BW1000_独立MatMul优化方案.md`
   - 已核对 BW1000 硬件属性（80 CU）与公开开发形状实测：
     - `384×384×384`（FP16）：自研标量回退 `30.2 µs` vs 同卡 `torch.mm` `11.7 µs`（差距 `~18.5 µs`，首轮重点验证矩阵乘加指令 + `64×64` vs `32×32` 输出分块）
     - `96×96×96`：自研 `6.3 µs` vs `torch.mm` `6.7 µs`（小矩阵回归对照，防退化）
     - `127×18944×3584`：已启用矩阵指令，`224 µs` vs `111 µs`（下一步查数据搬运与主循环）
4. **远端多轮优化任务断点（来自 `毕设任务指导` 2026-12-05）**：
   - 最近确认进度为 **`28/64`**，交接闭环 **`5/8`**，当时 `RMSNorm` 第二种子的 `F3` 正处于第二轮运行中（因 SSH 短暂断开停在只读状态查询，未重启远端控制器）。
5. **汇报材料与 TileLang vs 手写 HIP 边界澄清（来自 `毕设任务-实施` 2026-12-04）**：
   - 已厘清百万元素 Add+ReLU 融合核的实测差异边界：TileLang 融合 HIP（128 线程/块、每线程 2 元素、4096 块、`float2` HCU buffer、项目适配器）完整调用 `15.323 µs`；手写融合 HIP（128 线程/块、每线程 1 元素、8192 块、标量读、`ctypes` 调用）完整调用 `27.974 µs`；两者尚未放进同一调用/计时窗口做单因素对照，报告中不可把两组拼成连续优化。

---

## 二、未完成项与下一步接力清单（可直接接着做）

按优先级排序，打开 Antigravity 后可直接选其中一项推进：

1. **P0 — R07 严重退化（慢约 2.44×）的单因素因果拆解**：
   - 128 列候选同时改了循环次数（64→128 轮）、读取方式（双元素→标量）和累加链（双部分和→单部分和）。下一步应设计**单因素控制变量实验**并检查生成 HIP/机器指令，不要凭直觉继续加候选。
2. **P0 — `rocprof` 实际显存流量（DRAM 字节）校准**：
   - 当前采集配置在 `64/128 MiB` 复制对照下**未通过全卡实际流量校准**（`韩灵康_第三周学习与任务汇报.md` 已明确标为“实际 DRAM 流量未知”）。需核对 `gfx936` 指标定义、计数实例聚合范围与 DTK 推荐采集方法。
3. **P1 — 核时间与完整调用时间线对齐**：
   - R06（核 Profile 慢、完整调用平）与 A05（融合核快、正常调用慢）均暴露测量边界差异；注意**独立采集的核时间与完整调用不能直接相减当作 CPU 开销**，需读完整时间线拆解参数准备、输出分配、提交与设备执行。
4. **P1 — 独立 MatMul 首轮上机实验**：
   - 按 `BW1000_独立MatMul优化方案.md` 在 BW1000 同卡验证 `384³`（`64×64` vs `32×32` 输出分块）与 `96³` 小矩阵回归对照。
5. **P1 — 检查远端 `28/64`（RMSNorm F3）与 v6 剩余闭环**：
   - 只读查询服务器 `/home/ubuntu/hlk`（或 `/srv/shaowenjie-storage/hlk`）最新状态；后续仍待完成：**导师签认、独立人员上机复核、L40 独立对照**。
6. **P2 — 汇报与知识消化**：
   - 按用户要求准备面向老师的阶段汇报（如只需展示基础框架阶段时注意按汇报口径裁剪）；重点手推并消化三个代表案例：`Add+ReLU`、`ReduceSum`、`Softmax`。

---

## 三、关键产出文件索引（已核实路径）

- **项目约定**：`D:\Job\毕业设计\AGENTS.md`
- **长期工程主线 (v6)**：`D:\Job\毕业设计\流程\md\pro\韩灵康_BW1000毕业设计完整工程_v6\韩灵康_BW1000毕业设计完整工程_v6\README_完整工程说明_v6.md`
- **统一算子规范 v2.0**：`D:\Job\毕业设计\流程\share\本周共享算子统一任务规范_v2.0.md`
- **第三周主计划 / 任务单 / 汇报 / 打包成果**：
  - `D:\Job\毕业设计\学习\第三周任务\韩灵康_第三周学习与前期查验补收计划.md`
  - `D:\Job\毕业设计\学习\第三周任务\韩灵康_第三周任务单.md`
  - `D:\Job\毕业设计\学习\第三周任务\韩灵康_第三周学习与任务汇报.md`
  - `D:\Job\毕业设计\学习\第三周任务\韩灵康_第三周核心生产轨迹与Skill.zip`
- **盲评 `bw1000-project-blind01` 证据目录**：
  - `D:\Job\毕业设计\流程\实施证据\多算子优化平台\engineering_workflow\operator_skills\v6_evaluation01eport.md`
  - `...\v6_evaluation01\delivery.md`、`opaque-evaluation-cases.csv`、`recompute_m2.py`、`evidence.zip`
- **MatMul 专项优化方案**：`D:\Job\毕业设计\流程\md\BW1000_独立MatMul优化方案.md`
- **项目专属 Skills**：
  - `D:\Job\毕业设计\.agents\skills\bw1000-operator-profile\SKILL.md`
  - `D:\Job\毕业设计\.agents\skills\bw1000-operator-optimization\SKILL.md`

---

## 四、已确认的工程铁律与踩坑提醒

- **不混淆口径**：不把 5090/CUDA 的 warp/tile/Nsight 结论当作 BW1000/gfx936 事实；不把助手跑通等同于用户已掌握；不把负结果（如两轮 ReduceSum 候选未确认收益）为了出加速而改判定标准。
- **同卡绑定**：8 卡服务器每次测试前先查负载/显存/PCI 映射，基线、候选、复核绑定同一物理卡；换卡须新建运行记录并重测参考。
- **不直接相减计时**：独立采集的 `hipprof` 核时间与完整调用时间不可直接相减算 CPU 开销；`rocprof` 未校准前不得声称测出真实 DRAM 流量。
- **远端谨慎**：SSH 断连时只重查只读状态，不擅自重启远端控制器或重发模型请求。

---

## 五、Codex 全部 14 条历史会话索引（含原始 `.jsonl` 路径）

需要追溯某次旧对话原文细节时，可按下方路径精准检索（勿整文件倾倒进上下文）：

| 更新时间 | 创建时间 | 会话标题 | 本地 `.jsonl` 路径 |
|---|---|---|---|
| 2026-12-06 16:34 | 2026-12-06 09:05 | 说明算子优化 Skill 用途 | `C:\Users\34462\.codex\sessions\2026\12\06ollout-2026-12-06T09-05-23-01a248e2-5835-78a3-95b0-f7a2989e577c.jsonl` |
| 2026-12-05 21:32 | 2026-11-30 14:16 | 第三周任务 | `C:\Users\34462\.codex\sessions\2026\11\30ollout-2026-11-30T14-16-02-01a22b18-9b23-7762-b044-efb4572c1996.jsonl` |
| 2026-12-05 03:04 | 2026-11-27 15:16 | 毕设任务指导 | `C:\Users\34462\.codex\sessions\2026\11\27ollout-2026-11-27T15-16-03-01a21bdc-79df-7511-8eb5-60944be7d876.jsonl` |
| 2026-12-05 02:17 | 2026-12-02 22:20 | 项目进展 | `C:\Users\34462\.codex\sessions\2026\12\02ollout-2026-12-02T22-20-28-01a23720-d51f-79c1-8a30-f98e70c435b8.jsonl` |
| 2026-12-05 01:36 | 2026-12-01 20:13 | 梳理毕设进展与后续搭建 | `C:\Users\34462\.codex\sessions\2026\12\01ollout-2026-12-01T20-13-29-01a23186-38d7-72e0-b05c-7996c2d8234e.jsonl` |
| 2026-12-04 16:32 | 2026-11-30 01:38 | 毕设任务-实施 | `C:\Users\34462\.codex\sessions\2026\11\30ollout-2026-11-30T01-38-08-01a22862-bb3e-7110-a23f-3793be2e3670.jsonl` |
| 2026-12-04 12:24 | 2026-11-23 11:54 | 第二周任务 | `C:\Users\34462\.codex\sessions\2026\11\23ollout-2026-11-23T11-54-15-01a2068a-477e-7f10-a5d7-0a27facf7371.jsonl` |
| 2026-11-29 19:44 | 2026-11-29 10:31 | 判断学习报告进度 | `C:\Users\34462\.codex\sessions\2026\11\29ollout-2026-11-29T10-31-38-01a22524-cd6f-76e0-93ea-796a7259939d.jsonl` |
| 2026-11-23 11:51 | 2026-11-15 20:19 | 规划 SSH 中转配置方案 | *(仅存 `codex.db` 索引)* |
| 2026-11-22 13:14 | 2026-11-21 18:42 | 连接内网服务 | *(仅存 `codex.db` 索引)* |
| 2026-11-21 19:42 | 2026-11-16 14:12 | 梳理毕业设计中的 Agent | *(仅存 `codex.db` 索引)* |
| 2026-11-17 15:53 | 2026-11-02 13:30 | 评估毕业论文方向与研究生衔接 | *(仅存 `codex.db` 索引)* |
| 2026-11-15 20:15 | 2026-11-13 19:40 | 整理毕业设计项目分享文档 | *(仅存 `codex.db` 索引)* |
| 2026-11-12 19:04 | 2026-11-10 15:48 | 搭建BW1000算子实验环境 | *(仅存 `codex.db` 索引)* |

## 2026-12-19 连续继承第二轮 LayerNorm 结构改写复测

- 连续继承 campaign `ci-r2-layernorm` 已完成 1 次模型请求和 1 次补丁请求。候选 `f4ccbc6c802d89423f9c7723d2f5e368c0bf8fa3cd93f0b403e78d95412f468d` 只为 D04 `512×4096` 增加专用 reduction_structure builder，其他七个形状继续走父版路径。候选全 8 形状编译和正确性检查通过，报告为 `reports/evaluations/20261219_213033_940777_8a974c/report.json`。
- 候选在新的同卡完整 runner 复测中仍为 `provisional_pass`。同卡绑定 runtime 7、PCI `0000:9e:00.0`，报告为 `reports/evaluations/20261219_213515_405787_97c4a8/report.json`。该报告的相对参考计时只作候选健康检查，不作为相对父版收益。
- 以父版报告 `20261219_203727_982345_6742a3` 与独立复测候选做 `source-bundle` 配对，三项代表形状均重新采样。D04 父版 24.506 µs、候选 12.969 µs，候选相对父版约 `1.919×`。D07 父版 12.691 µs、候选 12.659 µs，约 `0.981×`。D08 父版 46.052 µs、候选 46.046 µs，约 `0.999×`。配对报告分别为 `reports/comparisons/20261219_213610_486532_d0d107/report.json`、`20261219_213616_676409_2b793e/report.json` 和 `20261219_213623_054240_571e47/report.json`。
- 这轮结果支持算法结构改写在 D04 有实测收益，并且没有扩散到 D07、D08。该结果仍是开发阶段的同卡复测，未晋升正式 incumbent，未完成独立冻结验收，也没有进入 ReduceSum 或 MatMul 下一轮。
- 下一动作保持暂停。若继续，先对 D04 结构改写做一次近常量、常量和尾列数值回归及设备图复核，再决定是否晋升候选。若 D04 回归保持通过，才将同样的阶段约束推广到其他算子。

## 2026-12-19 有限策略空间实施结果

- 新增 `optimization/strategy_space.py`，版本 `operator-strategy-space-v1`。它把多轮源码优化约束为按算子族和阶段登记的有限策略，包含 LayerNorm、ReduceSum、MatMul 及其余已登记算子族的最小菜单。策略带有机制、允许轴、适用形状、收益机制和反证条件，空适用形状不会进入模型菜单。
- 新增 `optimization/cost_model.py`，版本 `strategy-cost-model-v1`。它用正确性优先的离散里程碑奖励和有限探索优先级压缩历史，不能替代同卡完整调用。
- `agent/source_campaign.py` 新增 `--strategy-space`。启用时必须同时绑定硬件快照、operator skill 和 continuous inheritance，模型必须返回注册 `strategy_id`。控制器校验策略、机制、单轴和形状交集，并冻结策略空间版本。patch/repair/duplicate/operation_failed 事件保存 strategy_id，下一轮上下文可据此更新排序。
- 归约机制菜单加入 `reduction_structure`，融合类算子加入 `fusion`。硬件快照、预测/实测边界、正确性和同卡配对门禁不变。
- 定向验证通过：`python -m unittest tests.test_strategy_space tests.test_cost_model tests.test_hardware_route tests.test_hardware_guidance tests.test_continuous_inheritance tests.test_dispatch_stage_protocol tests.test_role_prompts`，25 项通过、1 项既有跳过；新增文件和修改文件通过 `py_compile` 与 `git diff --check`（MMAC 人工修改文件未纳入本轮 check）。
- 完整 Windows `unittest discover` 仍有既有环境阻断，主要是 Linux-only `fcntl`、PCI 路径冒号和 symlink 权限，另有一个无关的 CRLF/LF 断言失败。尚未启动 GPU campaign，策略空间上线后的第一次 BW1000 运行不作为正式冻结证据。
- 下一动作：在 BW1000 绑定真实硬件快照，先用 LayerNorm `ln.cache_reuse`、ReduceSum `rs.wave_tree/rs.multirow`、MatMul `mm.mmac_intrinsic` 做少量代表形状同卡测试。命令模板：
  `python -m agent.source_campaign start <id> --baseline <report> --hardware-snapshot <hardware.json> --operator-skill --continuous-inheritance --strategy-space --stage algorithm_structure`
- 追加提交 `b36a37e` 将最差形状回归纳入代价模型。已记录的 `worst_time_regression > 3%` 会把该策略奖励置为 `-1`，防止几何平均掩盖单形状退化。

## 2026-12-19 策略空间模型补丁与 shape-scope 门禁

- `agent/source_campaign.py` 的策略 schema 已从嵌套 `oneOf` 改为每个策略一个完整顶层分支。实测证明旧嵌套 schema 会让 Qwen/vLLM 只输出 strategy 字段而丢失 action、parent_id 和 edits，新的 33 项服务器定向测试通过。
- 当策略空间非空且仍有 patch 预算时，guided decoding 不再暴露 stop。系统提示明确要求先选择适用 strategy_id 提交源码补丁，缺少 Profile 不能作为停止理由。
- 新增 `agent/source_preflight.py::validate_shape_scope`。当模型声明 `candidate_scope=shape_family` 且只改部分形状时，源码必须新增包含每个受影响登记几何的 `if/elif` dispatch guard，避免把局部实验误写成全局修改。`tests/test_generation_flow.py` 增加正反例。
- 服务器独立测试 `34` 项通过。完整 GenerationFlow 批次另有 `docs/hcu_generation_api.md` 未同步导致的既有环境错误，未计入本轮代码失败。
- 真实模型 ReduceSum 小试 `strat-rs-forcepatch-v2` 选择 `rs.multirow` 并生成可编译源码。直接 runner 同卡 PCI `0000:9e:00.0` 十形状正确性通过。父版/候选配对报告 `20261219_231856_302196_33206d` 与独立复测 `20261219_232003_962865_3a3179`，相对父版几何平均约 `1.036x/1.032x`，L03 约 `1.411x/1.403x`，其他形状约 `0.989–1.017x`。候选未晋升默认路径，因官方冻结 Docker 镜像缺失而保留 development-only。
- 第二次强制 `rs.wave_tree` 生成候选 `983a9ced...`，直接 runner 在首个形状编译阶段被 TileLang 数据竞争与 ReduceOp layout 检查拒绝。该失败确认了编译门禁能过滤不合法的 wave-local 归约，未进入计时。
- 下一步优先用新 shape-scope 门禁重试具有明确 dispatch 的 ReduceSum 策略，随后再把同一控制器迁移到 LayerNorm/MatMul。官方隔离镜像恢复前，直接 runner 证据只能作为开发证据，不能晋升正式冻结。

## 2026-12-20 全量优化循环与冻结前验收

- 继续使用隔离 overlay `/home/ubuntu/tmp/diverse-g0-v1-server-test-20261219/runner-project-round3-allops/`，固定 runtime index 5、PCI `0000:b8:00.0`，正式服务器工作树未覆盖。
- ReduceSum 新增 `kernels/hcu/reduce_sum_fp16.py` 的精确 `4096×1024` 四行归约路由。两次同卡复测 L03 约 `1.56–1.58×`，L04 四行分组退化到约 `0.64×`，dual-load 也无收益，因此只保留 L03。
- MatMul 新增 MMAC 路由进入默认维护源码，并增加可选 rocBLAS 后端。新增 `scripts/matrix_fp16_library.cpp`、`scripts/build_matrix_fp16_library.sh`，`HLK_MATRIX_FP16_LIBRARY` 与 `HLK_MATRIX_FP16_FLAGS` 由 `runner/environment.py` 传给 worker。未绑定库时自动回退 MMAC。
- rocBLAS FP16 输出路径在同卡全量正确性通过。独立报告 `20261219_234937_174381_60ab04`、`20261219_235013_047906_016dcd`。绑定库后的 MatMul 大中形状达到约 `1.9–7.4×`，S01/S02/M03 保持 MMAC 形状分派。
- flags=4 试验使 M03 退化到约 `1.29×`，已回退到 flags=0。融合 rocBLAS+epilogue 的数值版失败，持久 FP32 workspace 版本虽正确但大形状明显退化，均不进入默认融合源码。
- 最终全量窗口执行 `run_v2_timing.sh`，10 个任务、100 个 v2 形状全部编译和正确性通过，73/100 形状达到相对 PyTorch `1.5×`，27 个未达标。冻结前机器汇总位于本地 `tmp/2026-12-19-diverse-g0-v1-implementation/2026-12-19-optimization-round2/final-preflight/development-freeze-preflight.json`，判定 `development_preflight_failed_target`，所有报告仍 `formal_performance_eligible=false`。
- 当前未达标集中在 SiLU 小中形状、ReduceSum 9 个形状、Softmax S01/S02/M01、普通 MatMul S01/M03、融合 MatMul M01/M02/M04/L01–L04。不能宣称达到“所有形状至少 1.5×”，也不能申请正式 P7 冻结。
- 下一步不再继续无证据微调已反证的 tile/线程轴。优先方向是为融合 MatMul 建立数值保持的单发射库或设备专用后端，为 ReduceSum/Softmax/SiLU 评估宿主调用与小形状可达上限，并在满足全形状门槛后再做正式冻结。

## 2026-12-20 原生后端连续优化结果

- 继续在隔离 overlay `/home/ubuntu/tmp/diverse-g0-v1-server-test-20261219/runner-project-round3-allops/` 使用 runtime index 5、PCI `0000:b8:00.0`，未覆盖正式服务器工作树。新增 `scripts/elementwise_reduce_library.cpp`、`scripts/build_elementwise_reduce_library.sh`、`scripts/small_matmul_library.cpp` 和 `scripts/build_small_matmul_library.sh`，并把可选库环境变量接入 `runner/environment.py`。
- 融合 MatMul 的 rocBLAS + HIP Bias/SiLU epilogue 两次十形状窗口均正确，几何平均约 `3.69x`，10/10 达标。SiLU 原生 HIP kernel 两次窗口约 `1.94–1.97x`，10/10 达标。Add+ReLU 与 SwiGLU 原生 HIP kernel 分别约 `2.42x` 与 `2.58x`，均 10/10 达标。
- 普通 MatMul 加入小矩阵原生路径后，最新全量窗口 9/10 达标。M03 `256×512×256` 三次独立复测约 `1.43–1.46x`，仍未过门槛。ReduceSum 原生方案因长行舍入和性能失败全部不晋升。Softmax 原生候选只对部分大形状有效，默认源码不替换。
- 使用全部当前维护源码和可选库的最新 100 形状窗口统计为 88/100 达标。任务计数为 AddReLU 10/10、SiLU 10/10、SwiGLU 10/10、ReduceSum 2/10、Softmax 7/10、RMSNorm 10/10、LayerNorm 10/10、Residual+RMSNorm 10/10、MatMul 9/10、融合 MatMul 10/10。该窗口仍为 `development_only`，不能申请正式 P7/P8 冻结。
- 未达标形状集中在 ReduceSum 的 8 个形状、Softmax 的 S01/S02/M01 和 MatMul 的 M03。小形状 ReduceSum/Softmax 已显示接近或低于 PyTorch 参考的启动开销下限，不能通过改变容差或计时分母伪造达标。继续优化前应先做可达上限和协议审计，避免再次陷入局部线程调参。

## 2026-12-20 自动闭环实测与当前停止判定

- 本轮在 BW1000 同卡完成了 10 个候选的完整 D 形状评测。卡 5 PCI `0000:b8:00.0` 的报告依次为 AddReLU `20261220_013440_283644_0bef9e`、ReduceSum `20261220_013453_666429_b71a01`、Softmax `20261220_013507_286258_7a0731`、RMSNorm `20261220_013520_695230_b3ecdd`、MatMul `20261220_013535_080568_e032dc`、Residual+RMSNorm `20261220_013556_269777_e79e35`、MatMul+Bias+SiLU `20261220_013611_241580_2daddd`、LayerNorm `20261220_013634_473253_c09da9`、SiLU `20261220_013649_499602_69937d`、SwiGLU `20261220_013658_323920_dc7f40`。全部候选编译和正确性为 `provisional_pass`。
- 当前全形状 wall 结果中，AddReLU、RMSNorm、Residual+RMSNorm、LayerNorm、MatMul+Bias+SiLU 达到 8/8 超过 1.5。SwiGLU 只有 G01 约 1.454，MatMul 的 D03/D04 约 1.468/1.445，Softmax 的 D01/D02/D03/D07 约 1.012/1.063/1.480/1.103，ReduceSum 8 个形状均未达到 1.5，SiLU 4 个形状均未达到 1.5。
- MatMul v8 tiny64 候选在卡 4 PCI `0000:86:00.0` 独立完整复测报告为 `20261220_013955_721268_1c110f`，结果 D01/D02/D03/D04/D05/D06/D07/D08 为 `1.486/1.553/1.476/1.447/1.754/1.708/1.533/1.902`。D04 在多种 tile、线程和 shared/fragment 变体中稳定约 1.43–1.45，暂按硬件/编译路径瓶颈停止盲搜。
- MatMul+Bias+SiLU 候选在卡 4 的独立复测报告为 `20261220_014030_295055_f65b53`，8/8 仍超过 1.5。Softmax 历史候选在卡 4 的复测报告为 `20261220_014016_873207_44dadf`，小形状仍不足。
- `torch.mm` 半精度库调用曾在单轮评测中达到 1.54–3.99，但随机高动态范围复核显示相对 FP32 累加参考在 512³/1024³ 有超过容差的元素，已标记为精度违规诊断，不进入发布候选。
- 模型闭环实际运行了 `matmul_d04_campaign_20261220`、`matmul_d04_registered_20261220` 和 `matmul_d04_host3_20261220`。模型提出了 K tile 扩大、D04 独立 shared 路由和 128×128 tile 等结构改写，但前两轮受服务器缺失冻结 Docker 镜像阻断，host fallback 下的 D04 shared 候选在 device export 阶段失败，当前父版没有被替换。
- 为解除基础设施阻断，`optimization/isolation.py`、`optimization/device_worker.py`、`optimization/device_export.py` 和 `runner/environment.py` 增加了进程级 `HLK_ISOLATION_MODE=host` 回退。回退仍使用候选登记、任务契约、设备包和完整正确性门禁，默认容器策略未改变。服务器 host fallback 已通过一个 MatMul 候选的完整 provisional correctness 检查。
- 当前仍不能申请正式冻结。冻结前必须先解决 ReduceSum、Softmax、SiLU 的小形状瓶颈，或按正式停止规则登记这些形状的 BW1000/PyTorch 参考不可达，并完成同卡 `runner.compare --experiment source-bundle`、独立进程确认、发布入口接入和设备包审计。

## 2026-12-20 Softmax 可选原生分派与全量回归

- 在既有隔离 overlay `/home/ubuntu/tmp/diverse-g0-v1-server-test-20261219/runner-project-round3-allops/` 继续使用 runtime index 5、PCI `0000:b8:00.0`。新增 `scripts/softmax_fp16_library.cpp`、构建脚本及 `HLK_SOFTMAX_FP16_LIBRARY` 可选绑定，`kernels/hcu/softmax_fp16.py` 仅对已测 M01/M02/M03/M04/L01/L02/L04 走原生路径，S01/S02/L03 保留 TileLang 回退。
- 维护源码、库编译、全 10 形状正确性和完整调用计时均通过。全量窗口报告目录为 `reports/evaluations/20261220_023139_185409_dbb2f7` 至 `20261220_023346_202317_3b2caf`，按 wall 门槛统计 91/100。Softmax 为 8/10，ReduceSum 为 4/10，普通 MatMul 为 9/10，其余任务 10/10。该批仍为 `development_only`。
- 同卡独立确认报告为 Softmax `20261220_023527_304911_beb4ab`、ReduceSum `20261220_023538_193642_617409`、MatMul `20261220_023554_945713_cda71b`。独立结果分别为 8/10、2/10、9/10。ReduceSum 分组候选两次复测在 L02/L04 的 1.5x 附近跨窗波动，未晋升。M03 MatMul 仍约 1.44x，未跨过门槛。Softmax S01/S02 约 1.0–1.1x，属于短行启动下限问题。
- 本地 `tests.test_native_backends` 5 项通过，维护源码语法和 diff 检查通过。没有申请 P7/P8 冻结。下一步应先完成失败形状的可达上限审计与正式停止规则登记，再决定是否进入候选发布和冻结前配对门禁。

## 2026-12-20 连续优化第三轮：原生分派与冻结前总账

- 继续使用隔离 overlay `/home/ubuntu/tmp/diverse-g0-v1-server-test-20261219/runner-project-round3-allops/`，固定 runtime index 5、PCI `0000:b8:00.0`，正式服务器工作树未覆盖。维护源码与库在服务器重新编译后做了完整正确性和正常调用计时。
- Softmax 合并到 `scripts/elementwise_reduce_library.cpp` 的 `softmax_fp16_opt` 后，S01、S02 也启用原生短行分派。两次同卡完整复测分别为报告 `20261220_025249_226825_a37f87` 和 `20261220_025316_052657_fbbae1`，均为 10/10，墙钟几何平均约 2.24×。
- MatMul 的 M03 `256×512×256` 曾在 MMAC 局部路径出现数值失败和 1.44× 左右的收益。当前源码把 M03 显式纳入 FP32 累加 rocBLAS 路径，报告 `20261220_031930_969038_5fc50a` 与独立复测 `20261220_032003_275395_6894d9` 均正确、10/10，M03 分别约 2.257× 和 2.220×。曾试验的 FP16 累加入口已撤销，不改变数值合同。
- Add+ReLU 复测确认必须显式绑定 `HLK_ELEMENTWISE_LIBRARY`。绑定后报告 `20261220_032104_732361_2d1da9` 为 10/10，墙钟几何平均约 3.30×。
- 清理后的完整窗口报告为 `20261220_033033_104645_b3aa63` 至 `20261220_033222_806582_3664f8`。10 个算子、100 个 v2 形状全部编译和正确性通过，按完整调用 wall 门槛为 **97/100**。AddReLU、SiLU、SwiGLU、Softmax、RMSNorm、LayerNorm、Residual+RMSNorm、MatMul、MatMul+Bias+SiLU 均为 10/10。ReduceSum 为 7/10，L02、L03、L04 仍低于 1.5×，本窗口分别约 0.993×、1.035×、0.758×。
- ReduceSum 针对 L02/L03/L04 做了 wave64、half2、分组和 hipCUB 试验。分组和 hipCUB 试验分别暴露跨窗退化或数值错误，已从默认源码撤销。当前保留数值通过的向量化路径和 L04 的 wave64 回退，不把单窗口收益写成稳定收益。
- 所有报告仍为 `development_only`，`formal_performance_eligible=false`。当前项目已经具备生成、候选管理、多轮优化、原生后端、全形状评测和独立确认闭环，但尚未达到 100/100，不能申请正式 P7/P8 冻结。剩余问题已收敛为 ReduceSum 长行的设备/参考上限审计，而不是继续盲目扩大线程和 tile 搜索。
## 2026-12-20 库绑定开发冻结候选

在隔离 overlay `/home/ubuntu/tmp/diverse-g0-v1-server-test-20261219/runner-project-round3-allops/` 使用运行时 index 5、PCI `0000:b8:00.0`，显式绑定 `elementwise_reduce_fp16.so`、`mixed_gemm_fp16.so`、`mixed_gemm_fused_fp16.so` 和 `small_matmul_fp16.so` 后完成三次独立全量窗口。每次包含 10 个算子和 100 个登记形状，均为 100/100 编译通过、100/100 正确性通过、100/100 wall speedup 严格大于 1.5×。

- 窗口 1 汇总目录为 `experiments/full-window-bound-1/`，最低 wall speedup 为 ReduceSum L02 `1.527480×`。
- 窗口 2 汇总目录为 `experiments/full-window-bound-2/`，最低 wall speedup 为 ReduceSum L02 `1.523530×`。
- 窗口 3 通过仓库入口 `scripts/run_full_window_bound.sh` 执行，汇总目录为 `experiments/full-window-bound-3/`，最低 wall speedup 为 ReduceSum L02 `1.512792×`。
- 三轮所有任务报告的源码哈希一致，均绑定 `0000:b8:00.0`。源码和设备库 SHA-256 已写入 `final-preflight/development-freeze-preflight.json`。
- 该结果是开发冻结候选。报告仍处于 `formal_performance_eligible=false`，因为当前环境没有官方隔离发布镜像和正式发布入口。未绑定后端库的窗口不纳入本候选。

## 2026-12-20 候选绑定全形状冻结前复核（PCI 0000:bf:00.0）

- 在隔离 overlay `/home/ubuntu/tmp/diverse-g0-v1-server-test-20261219/runner-project-round3-allops/` 将十个当前维护源码按各自 v2 任务哈希登记到 `CandidateStore`。候选评测使用 64 位 `source_candidate_id`，报告同时记录 `source_manifest_sha256`，不再使用只有 16 位运行候选标识的直接源码证据。
- 绑定 runtime index 6、PCI `0000:bf:00.0` 和六个原生库后，候选绑定窗口 1 与窗口 3 均为 10 个算子、100 个形状，编译 100/100、正确性 100/100、wall speedup 100/100 严格大于 1.5。两个可纳入冻结统计的窗口最低 wall speedup 为 `1.5207309678×` 和 `1.5155069319×`。
- 候选绑定窗口 2 原始结果为 99/100，只有 ReduceSum L03 为 `1.4891196701×`。该原始事件已保留，没有改写。随后同卡独立重跑三次 L03 为 `1.5145578017×`、`1.5232599899×`、`1.5517229800×`，用于说明临界形状存在计时波动。
- 候选绑定证据和三次窗口汇总位于 `tmp/2026-12-19-diverse-g0-v1-implementation/2026-12-19-softmax-stability-and-freeze-preflight/candidate-bound-card6/`。新的冻结前账本位于 `tmp/2026-12-19-diverse-g0-v1-implementation/2026-12-19-optimization-round2/final-preflight/development-freeze-preflight.json`，schema `development-freeze-preflight-v3`。
- 当前仍是 `development_freeze_candidate`，不能称为正式 P7/P8。原因是官方隔离发布镜像、gfx936 设备包导出审计、v2 source-bundle 父版配对入口和正式 operator release manifest 尚未完成。Windows 本地 CandidateStore 定向测试仍有既有 CRLF/LF 环境失败，服务器实测候选绑定与 manifest 审计已通过。

- AddReLU 候选的 HLK_ISOLATION_MODE=host 设备包导出已实际尝试，但 TileLang 导出返回空 binary 列表并触发 HCU invalid-address VMFault，未产生 gfx936 ELF。日志保存在 tmp/2026-12-19-diverse-g0-v1-implementation/2026-12-19-softmax-stability-and-freeze-preflight/candidate-bound-card6/device-export-audit-addrelu.log，该事件归类为设备导出基础设施阻断。

## 2026-12-22 HIP 反馈 Agent 形状组合契约加固

- 在第六周 HIP 源码反馈 Agent 试点中，首个修复候选仍保持拒绝状态。它通过 L04 编译与正确性，但设备包和静态 ISA 与 G0 相同，三次配对变化为 `-0.026%`，没有性能收益。没有再次调用模型或上卡。
- 新增 `optimization/hip_portfolio.py`，为形状特化 HIP 建立 `hip-shape-portfolio-v1` 路由清单。新候选通过 `provenance.shape_scope` 绑定一个 shape ID。历史 v1 G0 只能作为显式 `legacy_frozen` 控制形状回退，不能被静默跨形状复用。新增 `optimization/hip_patch_normalizer.py`，保留原始补丁哈希并记录规范化哈希与原因，仅修复传输层的换行、Markdown fence 和 hunk 计数问题。
- `学习/第六周任务/hip_agent/controller.py` 已支持形状参数和 portfolio 创建，README 与 `experiment_plan.json` 已记录当前状态。定向 HIP 相关测试 28 项通过，组合和规范化测试 8 项通过。当前尚未生成新的真实三形状 portfolio，G0 仍是唯一有效父版。
- 本轮未提交的既有工作树修改仍包括 `agent/hip_campaign.py`、`agent/hip_roles.py`、`agent/source_campaign.py`、`optimization/continuous_inheritance.py`、`optimization/hip_multishape.py`、`optimization/hip_seed_extractor.py`、`optimization/hip_live_runner.py`、`tests/test_hip_live_runner.py`、`学习/第六周任务/three_round_agent/` 及第六周学习计划文件。提交时只选择本次 HIP 形状契约相关文件。
- 下一工程动作是用 L04 候选、L03 G0 和 M04 G0 组成并审计真实 portfolio manifest，然后才允许下一次单反馈模型请求。仍需遵守正确性先于性能、同一物理 PCI 和动态未知字段不推断的约束。
- 已完成源码路由预审。只读导入服务器已有 L03/M04 G0 HIP 后，三形状 portfolio ID 为 `1486814cd24438d45d9d8474d5670c4b241e9a834a32ad1659c2f2fd7cdee8d5`，清单位于第六周过程目录的 `shape-g0-portfolio-preflight.json`。清单复用了既有 G0 捕获的设备包哈希，但没有触发新编译、正确性或性能验证，不能作为候选发布或冻结依据。
- 随后修正 `optimization/hip_candidates.py`，使 shape-scoped G0 打补丁后自动把 `shape_scope.role` 从 `fallback` 记录为 `candidate`，回归测试已通过并提交为 `df26c14`。下一次真实模型请求仍未执行。

## 2026-12-23 多形状单 Agent 控制层首版

- 新增 `optimization/hip_shape_regimes.py`、`optimization/hip_metric_router.py`、`optimization/hip_skill_cards.py` 和 `agent/hip_single_agent.py`。系统现在可以为每个 shape 生成几何 regime，压缩为最多四个关键指标，并在同一个模型服务的 diagnosis、plan、code、repair、decision 模式之间传递一个 shape 和一张 skill card。
- ReduceSum 已登记形状条件化路由。对齐长归约可进入向量化候选，少行长归约可进入 split-reduction 候选，不规则尾部进入安全尾部路径。CU、带宽和 stall 等动态字段缺失时保持 unknown，并要求补测。
- 新增 diagnosis 和 strategy JSON schema。定向测试 17 项通过，未进行消融、真实模型请求或新的设备测试。下一步是把 shape-aware context 接入现有反馈候选闸门，再做一个 ReduceSum 形状的单次联调。

## 2026-12-24 形状感知反馈控制器接通

- 提交 `cacb432` 已将 `agent/hip_shape_feedback.py` 接入现有 `FeedbackCampaign`。它锁定一个目标 shape、一个 skill card、最多四个关键指标、完整父版 HIP 源码和 shape-specific candidate gate。
- 诊断和策略响应会核对 route 的 shape/regime/skill/axis/evidence。代码或修复响应经过补丁规范化、机制族和候选作用域闸门，provenance 保存上下文哈希和路由证据。
- `ShapeAwareFeedbackController.invoke_model` 复用 `agent.model_backends` transport，但本轮没有真实模型请求。`controller.py` 新增 `shape-context` 与 `shape-apply-response` CLI。
- `python -m unittest discover -s tests -p ''test_hip*.py'' -q` 通过 47 项。该结果只是控制层离线验证，尚无新的编译、正确性或同卡性能证据。
- 工作树中其他未提交修改仍由此前实验保留，提交时没有纳入。

## 2026-12-24 提示词卡与形状候选管线完成

- 提交 `5180ad9` / `1c8cea3` 新增 `agent/hip_prompt_cards.py`、`agent/hip_shape_orchestrator.py` 和 `agent/hip_shape_pipeline.py`。
- 提示词卡把 EGG/CudaForge 的流程思想和已有 BW1000 方案压缩为五种模式，提供 ReduceSum、MatMul、尾部、并行和访存的 shape-aware 短提示。未测动态字段仍要求 unknown。
- 形状候选管线固定 `compile → correctness → same-card timing`，失败阶段不会继续，计时不达标保留 G0。新增 decision 与 feedback JSON schema，并修正 schema 的 xgrammar 类型声明。
- HIP 相关回归为 55 项通过，新增控制层定向测试为 22 项通过。模型 transport 相关额外测试在 Windows 因既有 `optimization/jobs.py` 导入 Linux-only `fcntl` 失败，未修改该无关问题。
- 尚未进行新的真实模型请求、BW1000 编译、正确性或性能测试。工作树中此前未提交实验修改仍保持未纳入本轮提交。

- `89d6876` 修复 `optimization/hip_profile.load_profile` 对已归一化 `hcu-hip-profile-v1` 二次归一化会丢失静态 MMAC/launch 事实的问题。新增回归测试，实测 L04 shape-context 现在可根据 `static_mmac_instructions=0` 路由到 `matrix_instruction_probe`，上下文生成已用本地导入的 G0、Profile 和硬件快照做过 CLI 验证。

## 2026-12-23 多形状 HIP 微核模板库 v2/v2.1 与四算子全量实卡突破（`feature/hip-multishape-agent`）

- 在不触碰并行会话未提交文件（`agent/hip_campaign.py`、`agent/hip_prompt_cards.py`、`agent/hip_roles.py`、`agent/hip_shape_feedback.py`、`agent/source_campaign.py`、`agent/hip_ten_operator_campaign.py`、`optimization/continuous_inheritance.py`、`optimization/hip_metric_router.py`、`tests/test_hip_campaign_and_audit.py`、`tests/test_hip_live_runner.py`、`学习/第六周任务/*`）的前提下，完善了 `optimization/hip_multishape.py`、`optimization/hip_isa_pmc.py`、`optimization/hip_verifier.py`、`optimization/hip_live_runner.py`，并新增 `optimization/hip_gfx936_library.py`、`scripts/hip_deep_optimize.py`、`tests/test_hip_gfx936_library.py`。
- 实卡严守隔离（避开 `0–3` 号卡 Qwen3.8 与 `6` 号卡 Codex 并行任务，仅使用 `4/5/7` 号卡及服务器 `/home/ubuntu/tmp/hip-multishape-agent-20261222/`）。通过官方 `runner.evaluate` + 同卡 `2 A/A + 3 A/B` `runner.compare` + 三路 `hipprof` PMC + 零调参 `paired_agent_holdout_v1.json` 评测（全部 `formal_performance_eligible=false`）：
  - `layernorm_compat_v1`（Card 4）：`1/10 → 10/10`，`24.8616x vs G0`（`0.2734x → 6.7097x vs PT`），holdout `H01=8.365x PT`、`H02=7.901x PT`。
  - `reduce_sum_v1`（Card 7）：`1/10 → 10/10`，`2.1015x vs G0`（`1.1194x → 2.3319x vs PT`），`kahan_f32` 全族 `lds=0`，holdout `H01=3.341x PT`、`H02=2.826x PT`。
  - `matmul_v1` v2.1（Card 5）：`1/10 → 10/10`，`4.8256x vs G0`（`0.5210x → 2.5030x vs PT`），`L03=163.08us (54.383x G0 / 3.639x PT)`、`L04=252.479us (10.610x G0 / 2.121x PT)`、`M04=27.532us (2.478x G0 / 1.672x PT)`，holdout `H01=2.358x PT`、`H02=2.601x PT`。
  - `matmul_bias_silu_v1` v2.1（Card 7）：`3/10 → 8/10`，`3.7165x vs G0`（`0.7114x → 2.6593x vs PT`）；自动检测并拦截 4 族 `f16_mmac` 双舍入越界（含 `M01` `uniform-s59007-negA` `max_err=0.0195312`），自动回退 `f32_mmac`，在 0 误差的 `small_decode`/`irregular_tail` 保留 `f16_mmac`。
- 详情见 `docs/BW1000多形状HIP源码Agent优化系统设计方案.md` 第 7 节；本地精简证据存于 gitignored `results/hip_deep_opt_20261223/`。下一步可将该模板库作为代码骨架接入 `agent.hip_campaign ablate` 做多种子、多算子统计显著消融，并视需拓展 `softmax_v1` 短行与 `matmul_bias_silu_v1` `L03/L04` 性能边界研究。

## 本轮 HIP 反馈闭环第一批改进

- 在保护并行会话既有未提交修改的前提下，补充了 `agent/hip_campaign.py` 的可选控制器锁定模式。`--lock-target-regime` 会在模型调用前按已测加速比、完整调用时间和历史 Gate 失败记录选择一个目标 regime，模型改变目标时登记 `TARGET_REGIME_LOCKED`，不进入 Coder、编译或正确性阶段。
- 每轮新增 `controller_context.json` 和 measurement policy。`--enforce-measurement-policy` 可拒绝缺少机制所需硬件事实的候选并登记 `measurement_required`。`blind_hip` 和 `wall_only` 的策略字段保持反泄露，不暴露隐藏指标名称。
- `build_coder_payload` 现在绑定父版源码 SHA-256、目标 shape 集合和 ABI/数值/生命周期保持合同。`build_debugger_payload` 现在携带原性能假设、primitive、目标 shape、父版源码哈希和禁止新优化轴的合同。Debugger 可回传 `preserved_hypothesis`、`performance_risk` 与 `new_optimization_axis`，这些信息写入轮次回执。
- `agent/hip_ten_operator_campaign.py` 已支持把两个新门禁传入独立尝试。默认不自动打开，避免改变当前服务器后台任务的历史口径。当前远端调度器仍在 `/home/ubuntu/tmp/hip-ten-operator-long-task-v1c-20261224` 运行，最近只读状态为 68/100、5 个算子完整达标，ReduceSum 最新为 2/10。没有重启、覆盖或重发该后台任务。
- Windows 本地 HIP 定向回归为 29 项通过，`compileall` 通过。全量 `pytest -q` 在收集旧实验目录时被既有 Windows-only `optimization.jobs` 的 `fcntl` 导入阻断，未将该环境问题归因于本轮修改。当前工作树仍有大量既有未提交文件，本轮未提交或推送。

## 2026-12-26 patch-first Coder 与超时审计改进

- `agent/hip_roles.py` 新增 `CODER_PATCH_SCHEMA`。`agent/hip_campaign.py` 和 `agent/hip_ten_operator_campaign.py` 新增可选 `--patch-first-coder`，要求 Coder 返回带父版哈希的单文件 `kernel.hip` unified diff。控制器会在临时树应用补丁，并拒绝缺少双文件头、hunk、实际变更行、父版哈希或入口符号不一致的响应。默认关闭，旧入口和旧实验口径保持不变。
- `analysis/hip_multishape_audit.py` 允许超时后的 pending LLM receipt 被记录为 `passed=false`，避免审计阶段 traceback。`tests/test_hip_patch_first_contract.py` 覆盖补丁应用、哈希/符号锁定、schema 和未知派发审计。
- `LiveModelRoleDispatcher` 现在在 dispatch deadline 或网络异常时写入 `status=model_result_unknown`、异常类型和短消息，再向上抛出异常。这样未知派发结果可恢复、可审计，不会被误当成已完成响应。
- 本地 HIP 定向回归 33 项通过。独立 overlay `/home/ubuntu/tmp/hip-feedback-patch-first-20261226/` 做了两次真实联调。第一次 Coder 只返回 `--- a/kernel.hip`，被补丁应用门禁拒绝。第二次 Coder 请求超时，G0 保留，审计报告记录 `pending_receipts`。这些结果没有产生候选编译、正确性或性能晋升。
- 随后第三次独立联调使用 card4（PCI `0000:86:00.0`）和同一 patch-first 方案。Judge 返回，Coder 超时，`request-state.json` 正确写入 `model_result_unknown`，`turn.json` 为 `model_dispatch_timeout`，审计正常输出 `passed=false` 和 pending receipt，最终候选仍为冻结 G0。
- 之后在 card5（PCI `0000:b8:00.0`）完成完整十形状 ReduceSum 联调，Coder 返回截断 JSON，记录 `model_output_truncated`。在 card7（PCI `0000:9e:00.0`）改用逐行 diff 数组和最小 hunk 约束，模型仍生成 hunk 损坏或 `extern C` 替代 `extern "C"`，补丁应用门禁拒绝。card5/card7 结果分别位于 `/home/ubuntu/tmp/hip-feedback-patch-first-20261226/results/real-run-card5-full`、`real-run-card7-full`、`real-run-card7-lines` 和 `real-run-card7-minimal`。三张卡均没有候选编译、正确性或性能晋升，当前阻塞点是模型最小 unified diff 可靠性。
- 远端旧 scheduler `/home/ubuntu/tmp/hip-ten-operator-long-task-v1c-20261224` 仍未重启、终止、覆盖或重新派发。新代码尚未部署到旧运行目录。

## 2026-12-26 gpt-6.2-sol 入口冲突修复与实卡结果

- 配置 `configs/source_optimization_openai_responses.json` 使用 Responses API 的 `gpt-6.2-sol`，token 仅通过进程环境变量传递。
- card5 首次失败的根因是 Judge 的 `launch_plan.symbol=reduce_sum_multi_row_wave_group` 与冻结 G0 实际入口 `reduce_sum_fp16_kernel` 冲突，模型按矛盾上下文生成了不可应用补丁。
- `build_coder_payload` 已从父版 `extern "C" __global__` 入口提取唯一权威符号，并覆盖 Judge launch plan。新增回归后 HIP 定向测试 34 项通过。
- 同一 overlay card5、PCI `0000:b8:00.0` 的 `results/real-run-card5-gpt62-v4` 已通过 Gate 0、hipcc、正确性和同卡确认。`balanced_aligned/M01` 两次确认约 `2.082x`、`2.133x`，审计通过。`formal_performance_eligible=false`，仍是开发证据。
- 该结果说明失败不能简单归因于模型太弱。修正上下文合同后，模型已能生成可编译且有收益的 HIP patch。旧十算子 scheduler 和正式服务器目录均未修改。

## 2026-12-27 Gate-3 形状分裂闭环与 gpt-6.2-sol MatMul 续测

- `agent/hip_campaign.py` 现把已通过 Gate 0、hipcc、完整正确性和同卡 Gate 3 的 `split_candidate` 自动物化为 child regime。获益形状绑定候选 HIP，退化形状保留父版路径，下一轮优先继续 child。父 regime 不会因混合收益被误晋升。
- `agent/hip_roles.py` 现让 child regime 继承其几何父 regime 的已验证 gfx936 MMAC 先验。single-agent 的 Gate 0/1/2 失败还可在同一轮应用已验证 skeleton，避免重复消耗模型轮次。新增测试后 HIP 相关回归为 90 项通过。
- card7 隔离实卡批次 `/srv/hlk/temp/hip-gpt62-targeted-matmul-card7-split-v11-results` 首轮真实模型结果为 `L03=13.6646x`、`M01=0.9299x` 相对父版，系统创建 `wide_long_k_m_high`，M01 继续走 G0。card4 批次 `/srv/hlk/temp/hip-gpt62-targeted-matmul-card4-child-v12-results` 形成同一分裂，并额外晋升 `tall_long_k`，其 `L04=4.3696x`、`M02=1.4058x` 相对父版。所有数字均是开发证据，尚未改标为正式性能证据。
- card5 旧 overlay 批次继续保留为模型语法失败对照，未覆盖。新的控制器代码只写入隔离 overlay，未修改正式服务器目录或冻结 G0。
- 当前未完成项仍是把 child portfolio 机制推广到十个算子及完整十形状，且每个形状必须以最终组合 portfolio 相对 PyTorch/reference 达到 `1.5x`，经过同卡独立确认后才能报告目标完成。

## 2026-12-27 融合 MatMul 数值修复与同轮 skeleton 修复

- `agent/hip_campaign.py` 的自动修复器现在能从 TileLang G0 Python anchor 使用任务 ABI 默认入口符号，并正确解析两种 `__launch_bounds__` 位置。修复器会在同一轮 Gate 0/1/2 失败后重试已验证 skeleton，保留原模型收据并记录 `controller_auto_repair`。
- MatMul+Bias+SiLU 的中大 regime 自动切换到 `f32_mmac + transposed_vec2 + pad=2 + 128x64x32`，避免 `f16_mmac` 双舍入误差和 64 KiB LDS 超限。紧凑生成器中的行内 `#pragma unroll` 仅在修复源中剥离以恢复 hipcc 合法性。
- card7 批次 `/srv/hlk/temp/hip-gpt62-targeted-matmul-bias-silu-card7-f32-v20-results` 真实通过三类 regime。`tall_long_k` 的 L04/M02 相对父版 `4.3637x/1.7165x`，`wide_long_k` 的 L03/M01 为 `6.5863x/2.3032x`，`irregular_tail` 的 M04 为 `3.6577x`。所有候选都通过 Gate 0、hipcc、完整正确性和同卡 Gate 3，仍标记为开发证据。
- 该批次尚未覆盖 `small_decode`、`medium_cu_fill`、`large_square` 的可晋升结果，故融合算子尚未达到十形状目标。v15/v17/v18 的失败收据保留在隔离目录中，作为 f16 数值失败、LDS 超限和模型语法失败的诊断证据。

## 2026-12-27 ReduceSum 与 LayerNorm 真实续测

- ReduceSum card4 批次 `/srv/hlk/temp/hip-gpt62-targeted-reduce-sum-card4-v21-results` 已从冻结 G0 经过真实模型和同卡 Gate 形成 `decode_short`、`balanced_aligned`、`irregular_row_tail` 三个晋升 regime。相对父版收益分别为 S01/S02 `2.817x/2.876x`，M01 `2.045x`，M04 `2.092x`。`wide_aligned` 的候选在 Gate 0/2 失败，仍保留 G0。
- LayerNorm card5 批次 `/srv/hlk/temp/hip-gpt62-targeted-layernorm-card5-v22-results` 已完成四轮。`wide_aligned` 晋升 L01/L02/L04/M02 `22.112x/14.976x/17.526x/25.568x`，`irregular_row_tail` 晋升 M04 `37.319x`，`tall_narrow` 晋升 L03/M03 `15.095x/6.611x`。这些是相对父版的开发证据，完整 portfolio 相对 PyTorch/reference 的最终十形状统计仍需独立汇总与确认。

## 2026-12-27 从零生成到 HIP 优化试验

- 新增 `--archive-path` 和 `HLK_G0_ARCHIVE_SHA256` 支持，使隔离的独立生成源码可以作为本次 HIP campaign 的 G0，默认冻结归档不变。`py_compile`、`git diff --check` 和 HIP campaign 回归通过。
- 本次用 gpt-6.2-sol 新生成 Add+ReLU 与 ReduceSum。生成服务第一次返回 429/503，随后得到源码，但旧生成评测入口绑定的 Docker 镜像 `sha256:1d458...` 已不存在。绕过旧 Docker 后，Add+ReLU 的 TileLang/HIP 编译仍失败，ReduceSum 被 TileLang Semantic Check 拒绝并行循环中的 `tl.tileop.copy`。两者均没有合法 G0，不能统计优化收益。
- Softmax 使用已有独立生成并通过交付的历史源码回放作为 G0，结果位于 `/srv/hlk/temp/from-zero-hip-v1/replay_softmax_optimized`。真实四轮模型优化后最终 portfolio 含 `decode_short` 和 `tall_narrow_m_low`，完整十形状最终相对 PyTorch/reference 为 L01/L02/L03/L04 `2.5476x/2.8764x/1.9721x/2.2430x`，M01/M02/M03/M04 `1.7915x/2.8215x/2.5405x/2.1083x`，S01/S02 `2.6652x/2.0964x`，全部十形状通过正确性和同卡复测。
- 该 Softmax 结果证明“独立生成源 → G0 实卡 → HIP Agent 优化”链路可运行，但属于历史生成源回放，不能表述为本轮新生成成功。当前新生成阶段的主要瓶颈是生成源码的 TileLang 合法性与旧 Docker 评分入口失效。

## 2026-12-27 从零生成链路修复与 Add+ReLU 实卡结果

- `agent/generation.py` 增加 Add+ReLU FP16 `T.max/T.min` 检查、ReduceSum 并行循环 tile 操作检查和一维 `T.Kernel((grid,), ...)` 检查。提示词同步加入 HCU 类型、作用域和 launch 语法规则。
- `optimization/device_worker.py` 修复 host fallback 报告收口。host 运行现在能把全局 report 同步回 score 阶段，并避免对已有目标目录重复 rename。`generation_validation.py`、`generation_evidence.py`、`generation_abi_validation.py` 支持 host fallback 下直接使用真实 device package 路径。
- gpt-6.2-sol 新生成的 Add+ReLU 候选 `644126e1676a0eca78be4873d0ae2a991cf42b86fbbbcc88ec26e48aa2a97097` 已通过 G0 全形状编译和正确性。独立额外输入验证的 host 路径仍在修复中，因此当前生成交付状态保留为 validation_unknown。
- 该候选已接入 HIP campaign，结果位于 `/srv/hlk/temp/from-zero-hip-v1/add_relu_g0_to_hip_v2`。真实四轮后最终组合 portfolio 包含 `aligned_throughput` 和 `unaligned_tail`，最终十形状相对 PyTorch/reference 为 L01/L02/L03/L04 `3.2272x/3.0201x/2.9169x/2.9646x`，M01/M02/M03/M04 `1.5802x/4.2653x/4.2355x/4.2266x`，S01/S02 `1.5261x/1.5909x`，全部通过完整正确性和同卡性能复测。
- ReduceSum 新生成重试已定位到模型仍生成 `T.Kernel((M,), ...)`，静态规则已扩展到该任务。其修复候选还受 direct-source host package 路径影响，尚未进入 HIP campaign。

## 2026-12-27 EGG 融合入口首版搭建

- 新增 [agent/integrated_campaign.py](D:/Job/毕业设计/agent/integrated_campaign.py)。它把独立 Generation Mode、候选 `candidate_0`、G0 archive 封装和现有 `agent.hip_campaign run` 串成一个入口。生成阶段通过后才启动 HIP 优化，生成失败信息写入 `integrated_manifest.json`。
- 融合入口默认使用 host fallback 并保留运行级设备绑定，接受 `--generation-config`、`--generation-budget`、`--model-config`、`--rounds`、`--card` 和 `--archive-path` 等参数。候选 archive 已用 Add+ReLU 生成候选实测封装通过。
- README 已加入 integrated campaign 运行命令。远端 `tests.test_generation` 9 项通过，新增模块和生成/评测改动通过 `py_compile`。

## 2026-12-27 融合入口 Responses 兼容与真实成功批次

- 融合入口现在要求生成候选先完成独立源码交付验证，`validation_unknown`、额外输入失败或直接 callable 失败都不会进入 HIP G0。新增 Responses API 请求快照解析和模型回执 lineage 校验，host fallback 直接使用候选真实源码和设备包路径。
- `agent/hip_campaign.py` 的 `--model-url` 默认值改为空，使用 `--model-config` 中的端点，避免默认 `127.0.0.1:8003` 覆盖 `gpt-6.2-sol` 配置。融合入口增加 `OPENAI_API_KEY` 预检，缺少凭据时在 HIP dispatch 前停止。
- BW1000 隔离 overlay `/srv/hlk/temp/hip-feedback-patch-first-20261226-srv-v2` 上，生成 run `20261224_204434_546650_c1cbfa` 使用 `gpt-6.2-sol` 生成 Add+ReLU FP16。首稿因 HCU FP16 `T.max` 静态规则失败，第二次修复通过 G0 编译、完整正确性、额外输入和直接 callable 验证。候选 `05f620362d671b038c140656cd187a564815799aae614d30c54c745874d51300`，独立交付为 `provisional_pass`，验证 PCI `0000:bf:00.0`。
- 成功 HIP continuation 目录为 `/srv/hlk/temp/from-zero-hip-v1/integrated_campaign_v1/add_relu_gpt62_r5_hip`。4 轮 `single_agent`、4 次模型请求、3 次有效编译/评测、30604 tokens，审计 `passed=true`，晋升 `aligned_throughput`、`decode_tiny`、`unaligned_tail`。最终候选 `8dd73e372ade68d2687e2f3b6356c39258c8b496e02c5941cadb7c68508d9b99` 在同卡十形状正确性通过。
- 最终相对 PyTorch/reference 的 wall speedup 为 L01/L02/L03/L04 `3.2083/3.0194/2.9147/2.9638x`，M01/M02/M03/M04 `4.2372/4.2263/4.2778/4.1945x`，S01/S02 `4.2775/4.2473x`，几何平均 `3.7058x`。相对独立生成 G0 的几何平均为 `1.8123x`，十形状全部高于 `1.5x`。结果仍是 development evidence，`formal_performance_eligible=false`。
- 远端新增融合和 Responses 回归共 23 项通过。完整 `test_hip_campaign_and_audit` 仍有一个旧断言失败，原因是当前 shape-regime 分裂返回 `tall_long_k_m_high`，旧测试仍期待空 variants。r3 因未继承 API key 只产生 dispatch 失败，不计入成绩，r5 使用同一 G0 archive 完成成功 HIP continuation。

## 2026-12-28 ReduceSum 融合实测与继续搜索

- ReduceSum 从零融合 run `20261224_222512_151328_76b417` 使用 `gpt-6.2-sol` 首次模型请求即通过生成静态规则、G0 编译、完整正确性、额外输入和直接 callable 验证。候选 `6f677c7c1f86fd88fdb9f4f7b7480df5b6a7fd928835ace9d36d1fd558989be2`，独立交付绑定 PCI `0000:bf:00.0`。
- HIP 第一轮目录 `/srv/hlk/temp/from-zero-hip-v1/integrated_campaign_v1/reduce_sum_gpt62_r1/hip_optimization` 审计通过，晋升 `balanced_aligned`、`decode_short`、`irregular_row_tail`。最终十形状全部正确，wall 相对 reference 几何平均 `1.6402x`，相对生成 G0 几何平均 `1.3687x`，超过 `1.5x` 的形状为 6/10。L03/L04/M02/M03 是主要性能瓶颈。
- 使用同一生成 G0 archive 的第二轮搜索目录 `/srv/hlk/temp/from-zero-hip-v1/integrated_campaign_v1/reduce_sum_gpt62_r2` 完成 6 轮、5 次有效编译/评测、60465 tokens，审计通过。最终相对 reference 几何平均 `1.6451x`，相对 G0 `1.3754x`，没有实质突破长行/中等形状瓶颈。第 5、6 轮 `wide_aligned` 候选因 L04 绝对误差 `1.335144e-5` 超过 `1e-5` 被 Gate 2 拒绝，证明归约顺序和数值合同是当前主要约束。
- `agent/integrated_campaign.py` 新增 `summarize_hip_output`，自动把十形状 `final vs reference`、`G0 vs reference`、`final vs G0` 和几何平均写入 manifest。新增 `--archive-path` 可在已验证生成 G0 上追加 HIP 搜索，不重复生成源码。

## 2026-12-28 Softmax 从零融合实测

- Softmax 第一次启动 `20261224_224423_573842_d02f0c` 因命令中凭据尾部多出一个字符返回 `model_result_unknown`，没有进入源码或 HIP 阶段，原始回执保留，未自动重发同一 run。
- 使用正确凭据的新生成 run `20261224_224443_030112_52fb21` 经过 3 次模型请求后通过 TileLang G0 编译、完整正确性、额外输入、直接 callable 和独立交付，候选 `284a6e12659a62b2e5f039f9e6d1c64c6e553a1d6be50c4ccd6d09a3bacd849c` 绑定 PCI `0000:bf:00.0`。
- 首轮 HIP 目录 `/srv/hlk/temp/from-zero-hip-v1/integrated_campaign_v1/softmax_gpt62_r2/hip_optimization` 审计通过，但生成 G0 在短形状上很慢，最终只有 5/10 形状超过 `1.5x`，几何平均 `0.6235x`。这说明源码生成正确不等于生成性能好。
- 追加同一生成 G0 的 6 轮 HIP 搜索目录 `/srv/hlk/temp/from-zero-hip-v1/integrated_campaign_v1/softmax_gpt62_r3`，5 次有效编译/评测、70782 tokens，审计通过并晋升 `balanced_aligned`、`decode_short`、`irregular_row_tail`、`tall_narrow`、`wide_aligned`。最终相对 reference 的 wall speedup 为 L01/L02/L03/L04 `2.0819/1.9663/1.4679/2.2309x`，M01/M02/M03/M04 `1.9147/2.6002/2.1093/2.3874x`，S01/S02 `2.5932/2.0112x`，几何平均 `2.1104x`，9/10 形状高于 `1.5x`。L03 是唯一剩余未达标形状。
- Softmax 最终结果仍是 development evidence，`formal_performance_eligible=false`。G0 参考收益很低，最终 portfolio 相对该生成 G0 的几何平均改善约 `31.86x`，反映的是模型从低性能初版源码重建 portfolio 的能力，不应与 Add+ReLU 的 G0 质量直接比较。

## 2026-12-28 Level-3 MatMul+Bias+SiLU 实测

- 矩阵专用生成配置在 Responses API 下完成 `MatMul+Bias+SiLU` 从零生成。生成候选 `c53327c66ba6452c9d74ee7ecff1a664caaab23159e6af32593c02b5165711e9` 通过 8 个基础形状、额外输入、直接源码调用、FP16 product/bias 两项舍入见证和四个公开长 K 投影案例，验证 PCI `0000:bf:00.0`。基础和额外验证的输出均为 `provisional_pass`。
- 为了让该候选进入 HIP，修复了 Responses 源码通道 lineage、numeric probe、rounding audit、公开 projection 和 engineering shape check 的 host fallback 路径。矩阵专用工程套件仍有一项独立的 projection-width 证据路径绑定问题，导致 integrated deliver 尚未自动通过，因此本次 HIP 以同一已验证候选手动调用 `create_g0_archive` 后运行，未把它写成完整 integrated manifest 成绩。
- HIP 目录为 `/srv/hlk/temp/from-zero-hip-v1/integrated_campaign_v1/matmul_bias_silu_gpt62_r5/hip_optimization`。4 轮 `single_agent`、3 次有效编译/评测、92980 tokens，审计 `passed=true`，晋升 `wide_long_k` 和 `tall_long_k`。模型在长 K 和中型矩阵上产生了真实收益，短形状和大方阵保持 G0 或略有变化。
- 最终相对 reference 的 wall speedup 为 L01/L02/L03/L04 `0.3840/0.1527/1.2068/0.7326x`，M01/M02/M03/M04 `2.0202/1.5400/1.1495/0.3723x`，S01/S02 `3.3984/3.4782x`，几何平均 `0.9799x`。相对生成 G0 几何平均 `2.2339x`。10/10 形状通过完整正确性，超过 `1.5x` 的形状为 M01、M02、S01、S02 四个。
- 轮次证据显示 `wide_long_k` 的 regime 几何最小收益 `10.5808x`，`tall_long_k` 为 `5.1955x`。另两轮分别因 `sizeof` launch 表达式被 Gate 0 拒绝，以及大方阵产生 `nonfinite_output` 被 Gate 2 拒绝。该算子验证了系统能够针对长 K 形状使用不同策略，但也暴露出生成 G0 质量和大方阵数值/启动策略仍是主要短板。

## 2026-12-28 HIP-Forge v8 Qwen3.8 收口

- 独立工作树：`D:/Job/毕业设计-worktrees/hip-forge-v8`，分支 `feature/hip-forge-v8`。本轮修复已提交 `92a7b57 fix(v8): handle debugger truncation and retry missing trajectories`，L1 离线测试 **62/62 OK**。此前 v8 提交包括 `34ab6cc`、`ea1f8fd` 及 Task 0.1–4.1 相关提交。待网络恢复后重试 `git push origin feature/hip-forge-v8`，不合入 main。
- BW1000 隔离根：`/home/ubuntu/tmp/hip-forge-v8-20261227/`。仅使用本地 Qwen3.8-Flash-Next `http://127.0.0.1:8003/v1`，Cards 0–3 禁用。Card 5 / CPU 112 完成补缺和 Track B Oracle，当前 Cards 4–7 已空闲。
- 终版审计：口径 A **10/10 PASS**，几何平均 `4.047085x`，核心 `@SLOT` `8/22`，正式 Holdout `20`。L3 三算子结果和历史对比见 `流程/实施证据/hip_v8_qwen_freeze_v1/REPORT.md`。
- L5 消融：18 个收据中 `15 PASS / 3 GENERATION_FAILED`。失败原始目录和 a1->a2 补跑均保留，skill_on 在部分算子压缩方差但降低均值，未做美化。
- 口径 B：`matmul_v1` 和 `matmul_bias_silu_v1` 代理均 PASS，独立 Oracle-v8-ext 均有 `deep_opt_result.json`、`sweep_summary.json`、`oracle_metadata.json`。B 数据不进入 A 总表。`matmul_v1` 原 VMFault a1 保留，a2 PASS。
- 脱敏归档：`流程/实施证据/hip_v8_qwen_freeze_v1/`，包含 `protocol_record.json`、`health_probe.json`、`summary.json`、`REPORT.md`、`manifest.sha256`、`state.jsonl`、最终算子收据和 Track B Oracle 文件。归档 manifest 已独立 `sha256sum -c` 通过，secret_scan_hits=0，`formal_performance_eligible=false`。
- 设计方案已追加第 16 节《HIP-Forge v8 系统级升级与 Qwen3.8 全流程实证》。下一步只剩网络可用时推送分支并由人工审核是否合入 main，或另行安排 gpt-6.2-sol 对比。不得把本轮历史对照数字当作外部 API 调用证据。

## 2026-12-28 HIP-Forge v9 深度优化与 Qwen3.8 Probe/L3 进度

- 独立工作树：`D:/Job/毕业设计-worktrees/hip-forge-v9`，分支 `feature/hip-forge-v9`，当前提交 `a132840`，已推送 `origin/feature/hip-forge-v9`。未修改 main、v8 工作树或历史证据。
- 统计修复提交 `29f2164` 已修正 Track B 的 `kmaj` 识别（precision 前缀或 `layout=kmaj_half_lds`）和 kept 口径，并支持 Agent trajectory 计数。定向 v8/v9 基础测试合计 `32/32 OK`。
- Probe A/B/C 已在 BW1000 Card 5 / CPU 112 / `HLK_FORBID_CTYPE_FALLBACK=1` 完成。Probe A 继续采用 `kmaj_f32_mmac` 与受控 split-k，Probe B 保留 IEEE fallback，Probe C 选择 LayerNorm rpb=4、Softmax 不默认 rpb>1。详细证据见 `docs/superpowers/plans/2026-12-28-hip-forge-v9-probe-findings.md`。
- L3 远端隔离目录 `/home/ubuntu/tmp/hip-forge-v9-20261228/runs/l3/` 已自然完成。SiLU、SwiGLU、Softmax、LayerNorm 审计均 PASS，几何均值分别为 `3.8086x`、`4.9221x`、`3.3860x`、`4.9695x` vs PyTorch。MatMul+Bias+SiLU 原始 Round-0 收据保留为 `GENERATION_FAILED`，失败在 Gate 2 正确性，未用 0.0 填充均值，也未伪装为 PASS。
- 编排器原先把审计 stdout 写入 `audit.stdout.json` 并记录 `NO_AUDIT`。已在四个完成目录中无损补齐 `audit.json`，并在 `state.jsonl` 末尾追加 `audit_reconciled` 对账记录，原始状态和失败收据均保留。
- L3 对比报告：`docs/superpowers/plans/2026-12-28-hip-forge-v9-l3-results.md`。正式性能资格仍为 `false`。BW1000 当前无 v9 进程，Cards 0–7 利用率均为 0%。
