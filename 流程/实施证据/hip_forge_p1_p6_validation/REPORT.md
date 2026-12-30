# HIP-Forge 阶段一（P1–P6）改造与 BW1000 四卡实测验收

**结论**　已完成 `P1–P5` 主工程通用改造并全部提交，通过本地全量 `L1` 回归与静态反作弊检查（`hits: []`），并在 BW1000 空闲 `Cards 4–7`（自动拒绝被本地 `Qwen3.8 vLLM TP=4` 占用的 `Card 3`）完成两轮真实端到端 `Qwen3.8-Flash-Next`（`--from-scratch`、无默认值能力目录）验证。核心机制 **`repeated_error_escalation` 在 `reduce_sum_v1` 上连续两轮真机触发并引导模型自主从零修复（`gd3` 升级 `double + hlk_block_sum_f64` 通过）**，`matmul_v1` 三轮零报错晋升 3 个分族（`2.6529×` vs G0），`lds_bytes`/`vgpr_spill_count` 已真实上报。当前维持 `formal_performance_eligible=false`，**停靠在阶段一 → 阶段二决策门**。

[阶段一/二总方案](../../../docs/superpowers/plans/hip-forge-multi-agent-generalization.md) · [多卡运行器](../../../scripts/run_p6_multicard.py) · [静态工程上限对照](../hip_forge_qwen_freeze_admission/REPORT.md)

## 1. 提交链与改动范围（分支 `feature/hip-forge-agent-generalization`）

|工作包|提交|核心改动|本地测试|
|---|---|---|---|
|环境修复|*(回滚 9 个 DTK-26 文件)*|定位段错误根因为误用 `vllm-dcu`（DTK 26 / `torch 2.9`）而非项目 `.venv`（DTK 25.04.2 / `torch 2.5.1`）|实卡 `PREFLIGHT_OK 2.5.1 6.3.25405`|
|**P1**|`84e4895`|接入无默认值 `describe_capability_catalog`（键与选项按种子洗牌、显式跨参数约束、三角色过滤只读元数据键）；新增中性非默认 `matmul_v1` `edge_mode="clamped_outer_tail"`|`18/18 OK`|
|**P2**|`d801f15`|新增 `optimization/hip_geometry_routing.py`（纯几何/对齐/并行度特征、≤2 次分裂且防单点夹逼规则树校验、改名乱序不变性、边界探测）|`4/4 OK`|
|**P3**|`0000de9`|新增 `optimization/hip_feedback.py`（统一资源反馈与缺失字段显式标记 + 重复同类误差签名自动升级分层排查提示，接入 `gen_debugger` 与 `debugger`）|`22/22 OK`|
|**P4**|`09c78e5`|新增 `--fair-single-agent`（给予 `single_agent` 同等自修复与结构化反馈，记入 `single_agent_requests`）、硬预算上限 `--max-llm-calls/--max-total-tokens/--max-wall-s`、真实分族停滞触发 `evaluate_stagnation_triggers`（移除 `roof_util < 0.65`）|`23/23 OK`|
|**P5–P6**|`1f64f28`、`9b18b3b`|校验评测边界（零修改 `shape_gates.py`、`tasks/*`、锁定 `runner/`）；新增 `scripts/run_p6_multicard.py`（3–7 卡探测、海光 `rocm-smi` MiB 显存解析、反作弊扫描）|`86/86 OK`|
|实测修复|`f446d8c`|补回 `_CAPABILITY_PROMPTS` 中纯中立 Wave64/HIP ABI 与语法契约（`HIP_DIM_*`、禁 `__shfl_*_sync`、预包含 `hlk_*` 签名）；`_sanitize_isa` 保留 `lds_bytes` 与 `vgpr_spill_count`|`11/11 OK`|

## 2. 反作弊与设备准入核验

- **静态反作弊扫描**：`STATIC_ANTI_CHEAT: {"hits": [], "clean": true}`（新模块零形状编号硬编码，零历史源码复用，零预设赢家默认值）。
- **锁定文件核验**：`git diff c245e5d..HEAD -- optimization/shape_gates.py runner/contract.py runner/evaluate.py runner/compare.py runner/device_package.py tasks/` 输出为空。
- **动态卡探测（3–7 卡）**：`{"admitted": [4, 5, 6, 7], "rejected": {"3": "free_vram=2.5GiB<40GiB"}}`——自动保护本地 `Qwen3.8 vLLM TP=4`（Cards 0–3）。收尾时 Cards 4–7 均 `0%` 空闲。

## 3. BW1000 真实 Qwen3.8 端到端实测（`--from-scratch`, `rounds=3`, `catalog_seed=5107`）

### 第一轮（`runs/p6_multi_agent`，修复 `_CAPABILITY_PROMPTS` 前，原样保留）

|算子 / 臂|卡|生成结果|优化结果（vs G0 / vs PT）|请求 / Token|关键观测|
|---|---|---|---|---:|---|
|`reduce_sum_v1` / M|4|**`gd3` PASS** (`vgpr=13`)|`1.3539×` / `1.4988×` (4/10)|12 / 37,444|`gd1`/`gd2` 均 `1.52588e-5` → `gd3` **`esc=True`** → Qwen 主动升级 `double + hlk_block_sum_f64` 通过；R2 自主晋升 `wide_aligned` (`2.1112×`)|
|`residual_rmsnorm_v1` / M|6|`gd1` PASS (`vgpr=32`)|`0.9903×` / `6.9325×` (10/10)|10 / 29,789|因缺纯 ABI 文档，R1 误用 CUDA `__shfl_*_sync`|
|`rmsnorm_v1` / M|5|`FAILED` (4/4 preflight)|—|4 / 11,886|因缺纯 ABI 文档，漏 `HIP_DIM_*` 与 launch 语法|
|`matmul_v1` / M|7|`G0 timed_out`|—|—|同因导致初版内核太慢|

### 第二轮（`runs/p6_v2_multi` + 同卡配对 `p6_v2_fair_single_reduce_sum`，提交 `f446d8c`）

|算子 / 臂|卡|生成结果|优化结果（vs G0 / vs PT）|请求 / Token|`lds_bytes` / 溢出 / 关键观测|
|---|---|---|---|---:|---|
|`reduce_sum_v1` / M|4|**`gd3` PASS** (`vgpr=13`)|`1.3380×` / `1.4826×` (4/10)|12 / 43,449|`gd1=128` → `gd2=64` → **`gd3 esc=True` → `256` PASS**；R1 晋升 `wide_aligned` (`2.0961×`, **`lds=0, spill=0`**)；R3 `d1` 一轮修通 `compensated_levels=6`|
|`matmul_v1` / M|7|**`gd1` PASS** (`vgpr=26`)|**`2.6529×`** / `1.1398×` (2/10)|8 / 37,934|R1/R2/R3 **3/3 一次通过、零修复、零 `defaults` 报错**，晋升 `wide_long_k (7.82×)`、`tall_long_k (5.46×)`、`large_square (9.42×)`（`lds=10240, spill=0`）|
|`residual_rmsnorm_v1` / M|6|`FAILED` (1 compile + 3 preflight)|—|4 / 15,938|抓到预检误报：`__shared__ float s_sum[1024];` 被 `SINGLE_SHAPE_HARDCODED_DIMENSION (1024)` 拦截|
|`rmsnorm_v1` / M|5|超时 (`rc=1`)|—|—|4 路并发打 `8003` 时 `gen_debugger` 触发 `180s timed out`|
|`reduce_sum_v1` / 公平 S|4|`FAILED` (4/4 Gate 2)|—|4 / 12,624|同卡同种子同预算；`gd2 esc=True` 后改写引入 `S01 max_err=29.9528`，原样保留|

## 4. 阶段一 3.3 门槛评估（诚实停靠）

|门槛项|状态|说明|
|---|---|---|
|硬性安全、防泄露与复现|**通过**|86/86 L1 回归通过，静态反作弊零命中，锁定文件零改动，Card 3 自动隔离|
|接口完备与可追溯|**基本通过（剩 2 个小尾项）**|无默认值目录、纯几何路由、`lds_bytes`/`vgpr_spill_count`、硬预算、公平单 Agent 与真实停滞触发均已通；待修：① `SINGLE_SHAPE_HARDCODED_DIMENSION` 豁免 `__shared__` 静态数组上限；② 4 路并发时提高 `timeout_s` 或限制 LLM 并发度=2–3|
|自主可用性（`D5` 9/10）|**尚未执行完整 10 题 `D5`**|本次仅完成 4 个痛点算子 `rounds=3` 冒烟，证明 `reduce_sum_v1` 与 `matmul_v1` 机制打通；进入正式阶段二前须按方案先完成 **D2–D5**（`32+16+20` 开发验证）或由人工决定精简矩阵|
|计时与正式盲测|**未启动**|维持 `formal_performance_eligible=false`，原始收据保存在 BW1000 `/home/ubuntu/tmp/hip-forge-p1-p6-20261230/`|
