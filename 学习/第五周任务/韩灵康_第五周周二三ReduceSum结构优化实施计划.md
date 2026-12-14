# 第五周周二至周三：ReduceSum 结构优化与新版 Skill 落地实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在 `learning/week5` 分支完成第五周周二至周三的核心任务：先将周一实测硬件规律与第四周反例写回 `bw1000-operator-optimization`（`SKILL.md` 与 `references/reduce-sum.md`）并冻结新旧版本哈希，再基于第四周 Harness 补齐第五周要求的“提案落地预检、禁止单改线程数、源码/二进制判重与 Skill 追踪”，最后在 BW1000 HCU4（`0000:86:00.0`）上由 Agent 自主完成一次 `ReduceSum`（目标 `R07 4×16384`，副作用检查 `R05 1×4097`、`R06 128×4097`）结构优化托管实验并归档完整证据（同时可直接作为周五“新版 Skill 臂”对照轨迹）。

**Architecture:** 在 `learning/week5` 分支原位更新 `.agents/skills/bw1000-operator-optimization/`（旧版哈希锚定于提交 `dfdb96d` 供周五对照），在 `学习/第五周任务/ReduceSum结构优化/harness_v5/` 中复用并扩展第四周 Tool-Calling Harness（不改写第四周历史目录，也不改写 BW1000 生产部署 `/srv/shaowenjie-storage/hlk`）。远端真实 Agent 会话运行于独立目录 `/srv/shaowenjie-storage/hlk-learning/week5-reducesum-agent/`，只读挂载周一冻结的 `environment.json`、`hardware_snapshot.json`、`parent_baselines_monday.json` 与 `hipprof_reduce_R07_pmc_trace.txt`，固定预算最多 2 个有效结构候选、同卡 A/A 与三独立进程完整调用配对（同时报父版/候选与 PyTorch/候选）。

**Architecture Diagram:**

```mermaid
graph TD
    subgraph "周一冻结硬件证据（只读输入）"
        M1["设备与环境基线/environment.json & hardware_snapshot.json"]
        M2["parent_baselines_monday.json (R05/R06/R07 wall + hipprof)"]
        M3["raw_records/hipprof_reduce_R07_pmc_trace.txt (VGPR=24, LDS=512B, L2=2.57%)"]
    end

    subgraph "Task 1: 新版 Skill 更新（learning/week5）"
        S1[".agents/skills/bw1000-operator-optimization/SKILL.md"]
        S2["references/reduce-sum.md (3条结构路线 + 线程数持平反例)"]
        S0["旧版 Skill 锚点: commit dfdb96d (供周五旧版臂对照)"]
    end

    subgraph "Task 2: 第五周 Harness 落地检查（harness_v5）"
        H1["structural_validator.py (证据ID/非仅改线程/变量遮蔽/同槽写/尾列保护)"]
        H2["week5_reducesum_runner.py (注入周一硬件包 + 新版Skill哈希 + 编译后HIP/启动/判重 + 三窗父版与PyTorch配对)"]
    end

    subgraph "Task 3–4: BW1000 HCU4 实机托管与归档"
        R1["远端独立会话 /srv/shaowenjie-storage/hlk-learning/week5-reducesum-agent/"]
        O1["学习/第五周任务/ReduceSum结构优化/README.md & summary.json & timing/*.csv"]
    end

    M1 --> H2
    M2 --> H2
    M3 --> H2
    S1 --> H2
    S2 --> H2
    H1 --> H2
    H2 --> R1
    R1 --> O1
```

**Tech Stack:** Python 3.10（BW1000 `.venv/bin/python`）、海光 DTK `25.04.2`（`gfx936` / `hipcc` / `hipprof`）、PyTorch `2.5.1+das.opt1.dtk25042`、TileLang-Hygon `0.1.12+cuda.git28bb2c7e`、vLLM OpenAI Tool-Calling 接口（`Qwen3.8-Flash-Next`，遵循共享准入锁）。

**Spec:** [韩灵康_第五周任务单.md](韩灵康_第五周任务单.md)（§二.2、§二.4、§三、§四、§五.2）与 [设备与环境基线/README.md](设备与环境基线/README.md)

## Global Constraints

- **生产隔离与旧证据只读**：远端运行全部置于 `/srv/shaowenjie-storage/hlk-learning/week5-reducesum-agent/`；`/srv/shaowenjie-storage/hlk` 仅通过 `PYTHONPATH` 只读导入（全程 `PYTHONDONTWRITEBYTECODE=1`）；第四周目录 `学习/第四周任务/` 不改写。
- **同卡绑定与数值契约**：沿用周一空闲物理卡 **HCU4（PCI `0000:86:00.0`，`HIP_VISIBLE_DEVICES=4`）**，开跑前再次执行 8 卡扫描确认该卡空闲；任务沿用第四周 FP32 `op02_f32_weekly_v2`（父版 `kernels/hcu/reduce_sum_fp32.py`，`block=256, threads=128`），目标 `R07 (4×16384)`，副作用检查 `R05 (1×4097)` 与 `R06 (128×4097)`，参考 `torch.sum(x, dim=-1, keepdim=True)`。
- **结构优化硬要求**：至少提交 1 个真正改变**数据搬运、归约层次或并行映射**的候选（如长行多块拆分两阶段归约、寄存器累加 + wave64 shuffle、或对齐向量化加载 + 标量尾列保护）；**仅修改 `threads` / `block` 数值的候选不计入本项**。
- **周五 A/B 对照可复用边界**：本次会话固定模型、工具、初始源码、可见数据、预算（**最多 2 个候选**）并完整保存实际加载的 Skill 版本与 SHA-256、工具回执、补丁、成本与轨迹，以便周五直接复用本轨迹作为“新版 Skill 臂”，仅需补跑“旧版 Skill 臂”。
- **验收与反证口径**：完整调用（含正常输出分配与同步）为主指标，先过全部正确性门禁（含 4097 尾列、正负抵消、全零、生命周期），再做同卡 A/A 校准（`g = max(3%, 3d)`）和三次独立进程配对，逐形状报 `median`、`p90`、父版/候选和 PyTorch/候选，核时间单列。至少一个目标稳定获益且其余无退化才替换父版；若核时间下降而完整调用持平或退化，拆解新增发射/分配代价并有据回退，同样算完成本周任务。

## Review Focus

1. **模型提交“只改 `threads` / `block` 默认值”试图蒙混结构优化**：若模型仅把 `threads=128` 改为 `256` 或 `1024`、未改变数据搬运/归约层次/并行映射——`structural_validator.py` 必须通过 AST 结构对比识别“仅超参改动”并前置拦截，提示模型选择具体结构机制（Task 2 单元测试覆盖）。
2. **变量遮蔽、多 lane 写同槽与 4097 尾列越界/漏算**：第四周首轮因 `threads` 变量遮蔽编译失败、第二轮 C1 因多 lane 写同一部分和槽被拒——`structural_validator.py` 必须在编译前静态检查变量遮蔽、并行写同槽和 `< n` 尾列保护（Task 2 单元测试覆盖）。
3. **两阶段拆分归约引入额外发射/临时缓冲区但只在单形状有效、导致 R05/R06 退化**：若候选对短行 `R05 (1×4097)` 也走两阶段拆分，额外发射和临时分配会拖慢短行——新版 Skill 明确要求“长行拆分、短行保留单核路径”，配对器必须对 `R05/R06/R07` 全部做三窗检查且任何形状三窗退化都禁止替换父版（Task 1 & Task 2 覆盖）。
4. **相同启动参数或不同 Python 包装生成等价设备码导致浪费测速预算**：只改注释/变量名/Python 包装不会改变实际 HIP 设备码——编译后必须同时核对实际生成 `.hip` 内容哈希、启动 grid/block 和源码差异，重复设备码直接判重跳过配对并反馈模型（Task 2 单元测试覆盖）。
5. **与周五旧版 Skill 对照的公平性污染**：若本轮把事后结论或非公开数据硬编码进系统提示词，周五对比就会失真——系统提示词保持通用框架，所有硬件优化规律只放在 `.agents/skills/bw1000-operator-optimization/` 中，运行开始时冻结 `skill_bundle_sha256` 与 `evidence_manifest_sha256`（Task 1 & Task 2 覆盖）。

---

### Task 1: 更新 `bw1000-operator-optimization` Skill（`SKILL.md` 与 `references/reduce-sum.md`）

**Files:**
- Modify: `.agents/skills/bw1000-operator-optimization/SKILL.md`
- Modify: `.agents/skills/bw1000-operator-optimization/references/reduce-sum.md`
- Test: `学习/第五周任务/设备与环境基线/tests/test_check_bw1000_env.py`（回归确认 Skill 哈希清单仍可正常计算）

**Interfaces:**
- Consumes: 周一实测数据（`设备与环境基线/environment.json`、`parent_baselines_monday.json`、`hipprof_reduce_R07_pmc_trace.txt`）与第四周反例（`学习/第四周任务/韩灵康_第四周学习与任务汇报.md`）
- Produces:
  - 更新后的 `SKILL.md`：在顶部增加“**调用开销 → 并行度 → 访存与同步 → 计算与资源**”四层硬件诊断流程、对应调用的工具和判定依据；
  - 更新后的 `references/reduce-sum.md`：增加结构化规则表（每条写明适用形状、触发证据、建议改动、反例与停止条件），覆盖 ① 长行多块拆分（短行回退）、② 寄存器累加 + wave64 shuffle + 跨 wave 合并、③ 对齐主段向量化加载 + 标量尾列保护，并把“仅调线程数持平”“R08 核时间降 12.5% 但完整调用持平”写为显式反例；
  - 记录旧版 Skill 锚点（提交 `dfdb96d`，bundle SHA-256）与新版 Skill SHA-256。

**Steps:**
- [ ] **Step 1: 记录当前旧版 Skill（提交 `dfdb96d`）的精确 SHA-256 锚点**
  确认 `.agents/skills/bw1000-operator-optimization/SKILL.md` 与 `references/reduce-sum.md` 在更新前的哈希。
- [ ] **Step 2: 更新 `SKILL.md` 与 `references/reduce-sum.md`**
  按 §四.1 要求补齐四层诊断顺序、工具依据、ReduceSum 三条硬件结构路线、反例与停止条件（保持简洁、可被模型在有限上下文内直接引用）。
- [ ] **Step 3: 运行现有环境检查单测回归并核对新版 Skill SHA-256**
  Run: `PYTHONDONTWRITEBYTECODE=1 python -m unittest discover -s 学习/第五周任务/设备与环境基线/tests -v`
  Expected: 7/7 PASS，且新版 Skill SHA-256 与旧版不同。
- [ ] **Step 4: 提交 Task 1**
  `git add -- .agents/skills/bw1000-operator-optimization/SKILL.md .agents/skills/bw1000-operator-optimization/references/reduce-sum.md` 并提交。

---

### Task 2: 构建第五周 ReduceSum 落地检查器与托管运行入口（`harness_v5`）

**Files:**
- Create: `学习/第五周任务/ReduceSum结构优化/harness_v5/structural_validator.py`
- Create: `学习/第五周任务/ReduceSum结构优化/harness_v5/week5_reducesum_runner.py`
- Create: `学习/第五周任务/ReduceSum结构优化/tests/test_structural_validator.py`

**Interfaces:**
- Consumes:
  - 第四周 `学习/第四周任务/算子托管证据/harness/` 的 `agent_loop.call_model_with_guards`、`ledger.RunLedger` 与基础 AST 校验；
  - 周一硬件基线 `学习/第五周任务/设备与环境基线/{environment.json,hardware_snapshot.json,parent_baselines_monday.json}` 与 `raw_records/hipprof_reduce_R07_pmc_trace.txt`；
  - Skill 目录 `.agents/skills/bw1000-operator-optimization/`（支持通过 `--skill-dir` 切换新版/旧版，为周五 A/B 对照直接复用！）。
- Produces:
  - `validate_week5_proposal(parent_source: str, candidate_source: str, proposal: dict, registered_evidence_ids: set[str]) -> tuple[bool, list[str], dict]`
  - `compute_compiled_fingerprint(hip_source: str, launch_params: dict, candidate_source: str) -> dict`（源码与编译产物联合判重）
  - CLI：`PYTHONDONTWRITEBYTECODE=1 python week5_reducesum_runner.py --out <dir> --skill-dir <dir> --hardware-dir <dir> --max-candidates 2`

**Steps:**
- [ ] **Step 1: 编写 `test_structural_validator.py` 单元测试（红灯）**
  覆盖 6 组用例：
  1. 缺少 `parent_evidence_ids` 或引用未登记证据 ID → 拒绝；
  2. 仅修改 `threads=128 -> 256` 或 `block=256 -> 1024`（无结构变化）→ 明确拒绝 `thread_or_block_only_change`；
  3. 局部变量遮蔽启动参数 `threads` → 拒绝 `parameter_shadowing`；
  4. `T.Parallel` 内多 lane 写同一部分和槽（如 `shared[0] += ...`）→ 拒绝 `multi_lane_same_slot_write`；
  5. 去掉 `< n` 尾列保护 → 拒绝 `missing_tail_guard`；
  6. 合法结构改动（如两阶段多块归约或向量化/wave-shuffle 归约，带完整证据 ID 与推翻条件）→ 通过，且 `compute_compiled_fingerprint` 能识别等价 HIP 设备码。
- [ ] **Step 2: 运行测试确认失败（红灯）**
  Run: `PYTHONDONTWRITEBYTECODE=1 python -m unittest discover -s 学习/第五周任务/ReduceSum结构优化/tests -v`
  Expected: `ModuleNotFoundError`。
- [ ] **Step 3: 实现 `structural_validator.py` 与 `week5_reducesum_runner.py`**
  - 在 `week5_reducesum_runner.py` 中暴露与第四周一致的 7 类工具（增加周一硬件快照与 `hipprof --pmc` 证据注册、编译后 HIP + 启动参数回执、源码/二进制判重、三窗配对同时输出 `父版/候选` 与 `PyTorch/候选` 及原始 CSV）；
  - 通过 `--skill-dir` 参数化 Skill 来源，保证周五可直接用同一 runner 跑旧版 Skill 对照。
- [ ] **Step 4: 运行单元测试确认 6/6 PASS（绿灯）并提交 Task 2**
  Run: `PYTHONDONTWRITEBYTECODE=1 python -m unittest discover -s 学习/第五周任务/ReduceSum结构优化/tests -v`
  Expected: 6/6 PASS。提交代码与测试。

---

### Task 3: 在 BW1000 HCU4（`0000:86:00.0`）运行真实 Agent ReduceSum 结构优化会话

**Files:**
- Remote Run Dir: `/srv/shaowenjie-storage/hlk-learning/week5-reducesum-agent/run_new_skill/`
- Local Archive: `学习/第五周任务/ReduceSum结构优化/evidence_new_skill/`（含 `run_summary.json`、`trajectory.json`、`model_ledger.json`、`skill_manifest.json`、候选源码与 `proposal.diff`、正确性回执、三窗 `timing/*.csv`、`hipprof` 摘要）

**Interfaces:**
- Consumes: Task 1 新版 Skill、Task 2 `harness_v5`、周一 HCU4 硬件基线、BW1000 `Qwen3.8-Flash-Next` 模型服务（走共享准入锁，不抢占其他排队请求）
- Produces: 1 条完整的 Agent 自主结构优化轨迹（最多 2 个有效候选），逐形状完成正确性门禁、A/A 校准、三窗父版与 PyTorch 配对、独立 `hipprof` 核时间与资源核查、以及最终保留/替换父版裁决。

**Steps:**
- [ ] **Step 1: 上机前核查 HCU4 空闲状态与 vLLM 端点可达性**
  扫描 8 卡确认 `0000:86:00.0` 仍空闲（`gpu_busy <= 10%`、`free >= 8 GiB`），并检查模型端点准入状态。
- [ ] **Step 2: 上传 `harness_v5` 与新版 Skill 快照至远端独立目录，执行无模型请求的离线自检**
  验证 runner 在 BW1000 上能正确加载周一硬件基线、编译父版、通过 20 项正确性检查与 A/A 校准，不触发模型请求。
- [ ] **Step 3: 启动真实 Agent 托管会话（预算最多 2 个有效结构候选）**
  全权由 Agent 自主读证据、选方向、提补丁、修编译/数值错误、发起配对确认与最终取舍；若中途发生异常或人工介入，逐条记录步骤与原因。
- [ ] **Step 4: 若出现“核时间下降但完整调用持平”，补充发射/分配代价拆解并拉回全部公开证据**
  将远端轨迹、源码 diff、正确性、逐形状三窗计时 CSV、`hipprof` 与成本账本回传至 `学习/第五周任务/ReduceSum结构优化/evidence_new_skill/` 并校验 SHA-256。

---

### Task 4: 整理 ReduceSum 结构优化实验记录、验证并推送 `learning/week5`

**Files:**
- Create: `学习/第五周任务/ReduceSum结构优化/README.md`
- Modify: `学习/第五周任务/韩灵康_第五周任务单.md`（仅在末尾进度索引追加 ReduceSum 实验记录链接）

**Interfaces:**
- Consumes: Task 3 回传的 `evidence_new_skill/` 全部原始记录与周一硬件基线
- Produces: 符合 §五.2 交付要求的完整 ReduceSum 实验记录（父版与候选源码差异、硬件证据、正确性、逐形状三窗 median/p90 与父版/候选、PyTorch/候选对照、核时间单列、Agent 轨迹摘要、模型调用与 Token 成本、最终取舍及人工介入说明，同时登记为周五“新版 Skill 臂”基线）。

**Steps:**
- [ ] **Step 1: 编写 `学习/第五周任务/ReduceSum结构优化/README.md`**
  按“周一硬件诊断 → Agent 提案与源码改动 → 正确性门禁 → 三窗完整调用（父版/候选 & PyTorch/候选）与核时间 → 成本与取舍结论”完整呈现，所有数据均从 `evidence_new_skill/` 原始文件核对。
- [ ] **Step 2: 更新任务单末尾进度索引并运行全量验证**
  检查 `学习/第五周任务/` 下全部单元测试 PASS、全部 JSON 合法、全部 Markdown 链接有效、无凭据/临时缓存误入暂存区。
- [ ] **Step 3: 分批提交并推送至 `origin/learning/week5`**
  代码与实验证据分开提交，推送至 `origin/learning/week5`。
