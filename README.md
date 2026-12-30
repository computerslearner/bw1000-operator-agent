# HLK BW1000 算子与 Agent 工程（`main` 主线：`HIP-Forge v7`）

## 十题冻结前验收

已知主集 97/100、既有留出 20/20 达到 1.5×，40 次全量评测均通过。SiLU L04 自对照波动超过预登记上限，停在冻结前验收。该批证据用于评估已锁定的源码组合。 [实测报告](流程/实施证据/hip_forge_qwen_freeze_admission/REPORT.md)

## ReduceSum 长归约开发验证

ReduceSum 主集向量版观察为 9/10 达到 1.5×，L03 的延后补偿通过独立确认。L04 及旧组合整题稳定性仍是冻结阻塞。 [实测报告](流程/实施证据/hip_forge_qwen_long_reduce/REPORT.md)

## Qwen3.8 深入优化与冻结设计 · 2026-12-30

[实测报告](流程/实施证据/hip_forge_qwen_deep/REPORT.md) · [冻结实验方案](docs/superpowers/plans/2026-12-29-hip-forge-qwen-stability.md)

MatMul 主集达到 10/10 个形状 ≥1.5×，融合算子为 8/10，ReduceSum 为 3/10。归约仍有五个已知形状慢于 PyTorch。新冻结暂缓，v9 终版 Qwen 的 9/10 算子完成率保持不变。

## Qwen3.8 稳定性开发验证 · 2026-12-29

[实测报告](流程/实施证据/hip_forge_qwen_stability_20261229/REPORT.md) · [方案](docs/superpowers/plans/2026-12-29-hip-forge-qwen-stability.md)。独立分支 `feature/hip-forge-qwen-stability`，未变更冻结主表。RMSNorm、Residual RMSNorm 和 MatMul 的六个变更形状全部通过独立确认，主集 ≥1.5× 仍为 27/30，Holdout 为 5/6。ReduceSum 分层补偿通过生成验证，仅为工程对照。模型修复首个请求超时，未重试。

## feature/hip-forge-v9 · 2026-12-29 终版审计已归档，验收未通过

Qwen prior 9/10，GPT prior 8/10，Holdout 34/40，single 2/4。补跑额度已用尽，十题几何均值留空，正式性能资格保持关闭。下文 v7 描述对应 main 的历史基线。

[终版四表](流程/实施证据/hip_v9_final_freeze_20261229/REPORT.md) · [设计方案第 17 节](docs/BW1000多形状HIP源码Agent优化系统设计方案.md#17-hip-forge-v9-深度优化与终版双模型正式冻结实证)

> **main 历史基线：`HIP-Forge v7`**（已通过 PR #1 合入 `main`，`b016b35`）——全 10/10 算子纯原生 HIP 从零生成 + 多形状骨架/`core @SLOT` 分层门控优化闭环。**尚未执行正式多窗口冻结实验**（当前 24/24 `v7` 运行均为开发评测 `formal_performance_eligible=false`；[`configs/paired_agent_freeze_v1.json`](configs/paired_agent_freeze_v1.json) 仍为 `protocol_frozen_pending_execution`）。

## 当前主线速览（从这里开始）

| 目的 | 唯一入口 |
|---|---|
| 主线设计文档与 `v7` 完整结果 | [BW1000 多形状 HIP 设计方案（第 15 节为 `v7`）](docs/BW1000多形状HIP源码Agent优化系统设计方案.md) |
| 交接档案（接手先读顶部 `2026-12-29`） | [codex-handoff.md](.agents/memory/codex-handoff.md) |
| 协作约定与设备/安全规则 | [AGENTS.md](AGENTS.md)、[仓库协作说明](docs/仓库协作说明.md) |
| 主线代码入口 | [`agent/hip_skeleton_agent.py`](agent/hip_skeleton_agent.py)、[`optimization/hip_gfx936_library.py`](optimization/hip_gfx936_library.py)、[`optimization/hip_v7_preflight.py`](optimization/hip_v7_preflight.py) |
| 审计与汇总脚本 | [`analysis/hip_skeleton_audit.py`](analysis/hip_skeleton_audit.py)、[`analysis/hip_thesis_summary.py`](analysis/hip_thesis_summary.py) |
| 试点未见形状 / 既有冻结研究协议 | [`configs/hip_v7_pilot_holdout_v1.json`](configs/hip_v7_pilot_holdout_v1.json)、[`configs/paired_agent_freeze_v1.json`](configs/paired_agent_freeze_v1.json) |
| `v7` 已提交证据包 | [HIP-Forge v7 证据归档](流程/实施证据/hip_v7_core_slots_20261226/README.md) |
| 本地实验汇总与历史归档 | `results/README.md`、`results/hip_thesis_summary_20261224/REPORT.md`、`results/hip_v7_core_slots_20261226/`（服务器或本机保留） |

### 当前 `v7` 关键实测（BW1000，`24/24 PASS`，`formal_performance_eligible=false`）

| 方案 / 模型 | 10 算子几何平均 `vs PyTorch` | `>=1.5x` 达标形状 | 核心 `@SLOT` / 尾部 `@SLOT` | 亮点与边界 |
|---|---:|---:|---:|---|
| **`Qwen3.8-Flash-Next`（`v7 prior`）** | **`4.1757x`**（较 `v6.1` `+6.7%`） | **`66/100 → 95/100`** | `3/23` / `0/0` | `softmax_v1` `4.4454x`（超 Oracle `+21.0%`；提示含通用 `exp2f` 方向） |
| **`gpt-6.2-sol` 高推理（`v7 prior`）** | **`4.0371x`**（较 `v6.3` `+2.8%`） | **`66/100 → 89/100`** | `5/43` / `0/0` | `reduce_sum_v1` `2.4688x`（`10/10`，超 Oracle `+5.9%`，`H01/H02` 双超）；尾部空转自 41 归零 |
| 无 LLM Oracle 上限（公平对照） | `4.7349x` | `59/100 → 98/100` | — | `make_mmac_gemm_kmaj_hip` 仍保留在 `SKELETON_CATALOG` 之外 |
| `single` vs `prior`（2 算子对照，4/4 PASS） | — | — | `0/4` 触发拆族 | `reduce_sum_v1` 双模型在 `single` 下均停滞在 `0.97x`，证伪纯单组替代异构先验 |

### 主线 `v7` 标准命令（BW1000 空闲卡 4–7，禁触 0–3）

```bash
# 运行单个算子 v7 从零生成 + 优化（本地 Qwen3.8-Flash-Next 示例）
python -m agent.hip_skeleton_agent run \
  --task softmax_v1 --card 5 --from-scratch --rounds 0 \
  --enable-slot-patch --allow-custom-splits --regime-mode prior \
  --holdout-spec configs/hip_v7_pilot_holdout_v1.json \
  --out results/hip_v7_dev/softmax_v1

# 独立收据审计 & 生成汇总报告
python -m analysis.hip_skeleton_audit results/hip_v7_dev/softmax_v1
python -m analysis.hip_thesis_summary --root . --out results/hip_thesis_summary_20261224
```

### 模块与分支定位（一眼区分主次）

| 类别 | 路径 / 分支 | 状态与说明 |
|---|---|---|
| **主线核心** | `main`、`agent/hip_skeleton_agent.py`、`optimization/hip_gfx936_library.py`、`optimization/hip_v7_preflight.py`、`optimization/hip_multishape.py` | **当前活跃研究主线（`v6 → v7` 统一于此）** |
| **公共评测底座** | `runner/`、`tasks/`、`configs/thesis_dev_v2_shapes.json`、`configs/hip_multishape_regimes_v1.json` | 复用既有编译、正确性与计时契约 |
| **历史设计 / 辅助** | [v6 完整工程](流程/md/pro/韩灵康_BW1000毕业设计完整工程_v6/韩灵康_BW1000毕业设计完整工程_v6/README_完整工程说明_v6.md)、[v2 实施方案](docs/BW1000硬件感知多轮Agent优化v2实施方案.md)、[EGG 对照分析](方向/EGG与BW1000毕设工程对照分析.md)、[工程计划](tasks/plan.md) / [待办](tasks/todo.md) | 长期目标与历史方案依据 |
| **历史入口 / 兼容** | `agent/run.py`、`agent/search.py`、`agent/source_campaign.py`、`agent/hip_campaign.py`、`agent/integrated_campaign.py` | 保留兼容与历史对照，不再作为 `v7` 默认主入口 |
| **历史证据 / 学习** | [实施记录](流程/md/韩灵康_BW1000毕业设计_实施记录.md)、[证据索引](流程/实施证据/README.md)、[学习工程](学习/算子优化与Agent实训/README.md)、[衔接计划](学习/第二周任务/韩灵康_第二周学习与毕设衔接计划.md) | 只读追溯与个人配套学习（不与主线实测混标） |

---

## 源码与成果归属

根目录 `agent/`、`optimization/`、`runner/`、`kernels/`、`tasks/`、`configs/`、`tests/` 等是正式工程源码；保持服务器既有模块布局。`流程/` 保存设计依据、实施材料和证据入口；其中的历史源码快照不作为新的维护入口。`学习/` 保存练习和学习记录，不以助手运行通过代替本人掌握。

交叉成果通过源码提交、任务编号、数值契约、设备身份和原始证据关联。同一次实验保留一个原始归档位置；教学简化版明确标注来源版本。每项学习只提供一条当前动作，不要求工程等待学习进度。

---

## 历史说明、导入基线与早期入口（保留归档）

### GitHub 导入基线（2026-12-10）

- 私有仓库：<https://github.com/computerslearner/bw1000-operator-agent>。
- 核心源码从 `/srv/shaowenjie-storage/hlk` 只读采集，包含原提交 `1deb7f6` 之后尚未提交的当前源码；448 项文件的原始身份见 [导入清单](docs/repository-source-manifest.json)。与本地重叠的 14 项源码字节一致。
- 毕设与学习的原 Git 历史均保留在合并祖先中；`archive/bw1000-before-github` 和 `archive/learning-before-github` 可定位导入前版本。学习工程不再作为嵌套 Git 仓库独立提交，练习与记录正文保留原始字节；换行属性统一为不自动转换。
- 服务器原工作树、Git 历史、运行任务及环境依赖均未改写。首次推送不代表服务器已经切换到 GitHub 主分支；后续接入先按协作说明核对未提交改动。
- 大型原始证据、模型权重、安装包、editable 依赖源码及本机凭据由原位置保管。克隆仓库不等于恢复 BW1000 环境或已部署候选；需要先恢复对应依赖和证据。
- 部分冻结投影配置绑定原部署绝对路径及派生哈希，独立检出尚不能直接通过完整软件测试；已记录迁移待办，保留旧实验校验。详见[软件验证与适用环境](docs/仓库协作说明.md#软件验证与适用环境)。
- 本次完成版本管理与交接结构建设，不产生新的 GPU 性能证据，也不改变既有实验的验收状态。

以下保留从服务器导入的运行说明及历史实施增量。带日期的状态按其记录时点理解；当前任务以工程待办、交接档案和对应证据为准。

---

当前已通过G1环境验收，并完成首题FP32 Add+ReLU的独立开发评测。代码由Codex协助实现，使用者应亲自理解、修改和复现；公共评测工具不作为个人研究创新。

## 工程结构

本项目在 `/srv/shaowenjie-storage/hlk` 持续建设，按工程模块维护。新增文件须服务于实现、验证或复现；目录按需创建。

| 目录 | 职责与当前实现 |
|---|---|
| `kernels/hcu/` | BW1000/DCU 内核。基线为 `add_relu_fp32.py` 和 `reduce_sum_fp32.py`，实验候选为 `reduce_sum_fp32_buffer.py`，使用 TileLang 的 HCU 后端生成 HIP 内核 |
| `kernels/cuda/`（规划） | NVIDIA CUDA 内核；有实际实现时再创建，不复制 5090 教学工程 |
| `tasks/<task_id>/` | 独立参考实现、输入清单、数值与计时契约；可执行任务为历史 `add_relu_fp32_v1` 及独立的 `op01_f32_weekly_v2`、`op02_f32_weekly_v2` |
| `runner/` | 设备核验、编译、正确性、正常调用计时、进程控制与报告；Agent 复用这一入口 |
| `agent/` | 保留Add+ReLU的`run.py/model.py`；v6增量由`search.py`调度，`registry.py`登记策略，`feedback.py`整理Profile，`advisor.py`调用模型，`backend.py`连接评测，`mcp_server.py`提供本地工具接口 |
| `configs/` | `agent_add_relu.json`保留旧入口；`agent_reduce_sum.json`登记OP02策略、候选、预算、计时门槛和模型 |
| `tests/` | CPU 单元测试与 `fixtures/` 错误反例；实机集成使用独立 CLI 显式执行 |
| `schemas/` | 评测报告格式；原始报告仍保留环境、任务、源码与 runner 哈希 |
| `results/agent/<run_id>/` | 每次 Agent 的 `trajectory.json`：配置、决策、反馈、成本与最优候选 ID |
| `reports/evaluations/<run_id>/` | 独立评测原始报告、候选快照、生成的 HIP 源码和工作进程日志 |
| `env/`、`scripts/` | 固定环境、设备映射、补丁和必要的安装/检查入口 |
| `third_party/`、`runtime/`、`packages/` | 环境重建依赖；editable 安装依赖的源码与构建产物必须保留 |
| `docs/` | 必要的工程说明与决定记录；不为每个动作增加教学讲义 |
| `temp/`、`.cache/`、`logs/` | 集中存放过程产物、工具缓存与日志，不作为核心源码 |

`kernels/add_relu_fp32.py` 仅保留旧导入兼容，实际实现唯一维护于 `kernels/hcu/add_relu_fp32.py`。旧 runner 路径会在保存快照前解析到实际 HCU 源码，避免只记录一层导入包装。`examples/` 为既有入口，保留兼容，不再扩展为逐课工程。

HCU 和 CUDA 按编译目标区分；海光 PyTorch 中的 `torch.cuda` / `device="cuda"` 是 HIP 兼容接口，不代表这里在运行 NVIDIA CUDA。未来新增后端还须实现相应 runner 与设备校验，单独建立目录不代表后端已支持。

调用链：`configs → agent → runner → kernels/hcu`；`runner` 依据 `tasks` 中的独立参考验算，结果回到 `agent`，原始证据写入 `reports`。

## 运行

### 融合生成与 HIP 优化入口

融合入口把独立源码生成和 HIP 多形状优化放在同一条候选谱系中。第一轮生成得到 `candidate_0`，通过生成正确性后自动封装为隔离 G0 archive，后续调用现有 HIP campaign。最终报告以 PyTorch/reference 为主要性能参照，候选父子关系保存在 integrated manifest 和 HIP trajectory 中。

```bash
python -m agent.integrated_campaign \
  --task add_relu_fp16_v1 \
  --out temp/integrated/add_relu_v1 \
  --generation-config configs/source_generation_contract.json \
  --generation-budget 3 \
  --model-config configs/source_optimization_openai_responses.json \
  --card 4 --rounds 6 --max-repairs 1
```

开发环境默认使用 host fallback，并绑定 `HIP_VISIBLE_DEVICES`、`HLK_DEVICE_INDEX` 和 `HLK_DEVICE_PCI`。生成候选还必须通过额外输入和直接 callable 的独立交付验证，状态为 `validation_unknown` 时不会进入 HIP campaign。`gpt-6.2-sol` 的 Responses 配置会沿用配置文件端点，运行前需在进程环境提供 `OPENAI_API_KEY`，入口会在 HIP dispatch 前检查凭据。

已有生成 G0 通过交付验证后，可以用 `--generation-run-id` 配合 `--archive-path` 继续 HIP 搜索，不重复调用源码生成模型。融合 manifest 会登记每个形状相对 reference 和相对 G0 的收益。

```bash
cd /srv/shaowenjie-storage/hlk
source env/activate.sh
python examples/add_relu_fp32/check.py
python -m runner.evaluate --candidate kernels/hcu/add_relu_fp32.py --block 256 --threads 128
```

第一条只检查正确性；第二条在正确性通过后计时。终端打印report.json的绝对路径。报告目录唯一，不覆盖先前运行。默认旧任务固定读取tasks/add_relu_fp32_v1四件套，CLI不能传入更宽松容差或最终测试路径。

### MatMul 的可选库后端

BW1000 环境可以用 `scripts/build_matrix_fp16_library.sh` 编译 rocBLAS 后端，再设置 `HLK_MATRIX_FP16_LIBRARY` 指向生成的 `.so`。MatMul 的中大形状会在库可用时使用 FP16 输入、FP32 累加、FP16 输出的 rocBLAS 路径，短形状和未绑定库时保留 MMAC 及标量回退。库路径仍需按同卡完整正确性和计时协议重新验证。

错误反例：

```bash
python -m runner.evaluate --candidate tests/fixtures/missing_tail.py --fixture
```

预期返回correctness_failed和非零退出码，计时not_run。这个结果表示反例被检出，不表示平台故障。fixture始终不参加性能排名。

## Agent 基本实现

### 硬件感知优化入口

在 BW1000 上先用 `python -m runner.hardware <目录>` 采集当前物理卡的 `hardware.json`，再把快照绑定到源码优化 campaign。

```bash
python -m agent.source_campaign start matmul-hw-aware \
  --baseline <基线评测报告> \
  --hardware-snapshot <目录>/hardware.json \
  --operator-skill --target-speedup 1.5 --mode F3
```

v2 十形状开发评测使用独立 shape-set 摘要，保留 v1 默认评测不变。

```bash
python -m runner.evaluate --task matmul_v1 --scope all \
  --shape-spec configs/thesis_dev_v2_shapes.json \
  --candidate kernels/hcu/matmul_fp16.py
```

### 多形状原生 HIP 源码优化入口（基于 `2b1d4ef` 冻结 `G0`）

```bash
python -m agent.hip_campaign inspect-regimes --task matmul_bias_silu_v1
python -m agent.hip_campaign extract-seeds --task matmul_bias_silu_v1 --out temp/hip_seeds
python -m agent.hip_campaign preflight --task matmul_bias_silu_v1 --regime tall_long_k --hip-file <kernel.hip> --launch-json <launch.json>
python -m analysis.hip_multishape_audit <run_dir> --output <run_dir>/audit.json
```

也可以在受控服务器环境设置 `HLK_HARDWARE_SNAPSHOT`。campaign 会冻结快照摘要和 PCI/架构身份。模型请求会收到 wavefront、CU、线程上限、LDS、寄存器、理论带宽上限、工具链、候选计划和动态字段状态，并且按每个登记形状生成算术强度、grid、wave、tile/LDS 预算、尾部状态、瓶颈假设、回退路径和反证条件。每轮 patch 或 repair 必须提交一个机制族、一个修改轴、作用形状、硬件证据、形状分派和带 `source=prediction` 的资源预测。静态 MMAC 指令只作为编译证据，动态 MMAC、occupancy、带宽和寄存器活跃度缺失时保留为 unknown。

硬件指导遵循“诊断→机制→单轴修改→设备包审计→完整调用测量”的阶段顺序。`--target-speedup 1.5` 是相对当前父版的逐形状完整调用 wall 门槛，候选必须满足每个登记形状至少 1.5 倍才可进入确认；达不到的形状会登记为 `infeasible` 并保留回退路径。相对 PyTorch 或成熟库的结果独立报告。

默认采用固定顺序，只评测基线一个配置；包含编译、24 例正确性、正常调用计时和轨迹保存：

```bash
python -m agent.run --max-attempts 1
```

基线占用一次预算。配置登记两个参数配置：`baseline` 为 block256/threads128，`block512` 为 block512/threads128，两者使用同一份内核。它们是参数候选，不是两个优化算法；当前没有晋升新的默认实现。

真实模型选择入口（两次评测包含必测基线，这条命令仅检查正确性）：

```bash
python -m agent.run --policy live --max-attempts 2 --check-only
```

模型使用用户指定的 `Qwen3.8-Flash-Next`，地址及 max_tokens1024、temperature0.7 在配置中维护；请求关闭思考，不流式返回。若后续服务需要认证，仅通过 `HLK_MODEL_API_KEY` 环境变量传入，不能写入配置或报告。工作进程环境不传递模型密钥。

模型只选择登记候选 ID，不能直接执行生成代码。固定/模型策略复用 runner；失败评测计一次尝试，不稳定或任务/环境/形状不一致的结果不参与排名。正常计时评分采用各形状候选时延中位数的几何平均，相对本次基线计算比值；只检查正确性时 score 与最优候选均为空。选择结果仅写入轨迹，不自动修改默认内核。模型请求次数、服务报告的 token、usage 未知次数、请求耗时、评测/编译耗时及总墙钟分别记录。这个默认预算是框架联调配置，不是正式 fixed/live 公平对照协议。

模型空间当前只有一个非基线配置。真实调用通过只能说明接口与执行链可用，不能证明搜索或策略优势。所有运行保持 `formal_performance_eligible=false`。

## 测试

```bash
python -m unittest discover -s tests
python scripts/validate_runner.py
```

unit测试不执行设备计算；第二条串行执行三次真实正确候选评测和两个错误反例，会新增独立原始报告。开发计时采用多组正常调用摊销墙钟时间，输入和编译在计时外，输出分配及完整计算在计时内；参考/候选交替先后顺序。详情见reports/runner_validation.md。

## 范围与后续

- CLI及本地MCP工具只执行登记的已审阅模板，子进程控制不构成任意生成代码的安全沙箱。
- 编译缓存当前强制关闭，编译时间单独记录；没有实现跨环境缓存复用。
- 独占设备与正式测试清单尚未确认，所有测量标为development_only。
- 已接入受限候选选择与Qwen接口，v6增量见文末：新增hipprof反馈、策略切换、预算和回退；完整源码生成、更多算法策略和正式研究实验仍独立建设。
- 工程框架工作分支为 `feature/dcu-engineering-core`；提交由 Codex 署名，保存在服务器仓库，未推送远程。
- 当前环境与补丁见env/activate.README.md；不要删除editable安装依赖的third_party/tilelang-hygon目录。

## 工程框架首次验证（2026-11-26）

- 31 项软件测试通过，覆盖原有评测器与新增预算、失败处理、后端路径、模型响应及排名边界。
- 固定策略真实 DCU 验证：一次基线评测，通过24例正确性及正常计时，轨迹为 `results/agent/20261126_122515_692337_09909d/trajectory.json`。
- Qwen 真实联调：一次模型决策选择 `block512`，基线与候选各24例通过；使用 `--check-only`，不产生性能优胜者。原始轨迹为 `results/agent/20261126_122533_855453_fa16b8/trajectory.json`，成本记录补充后的复验轨迹为 `results/agent/20261126_122814_549549_2bdeb4/trajectory.json`。
- 指定设备核验为 BW1000_H、PCI `0000:b8:00.0`（HCU5）；共享设备采样不是独占证明。
- 本轮沿用历史 DCU `add_relu_fp32_v1` 开发任务及原容差，没有将其改标为共享规范 v2.0。后续按 v2.0 建立独立契约并校准/登记容差，保留旧证据。

## OP01/F32-v1 接入共享规范 v2.0（2026-11-26）

独立任务位于 `tasks/op01_f32_weekly_v2/`：`reference.py`、`cases.json`、`eval_config.json`、`tolerance_record.json`。规范原文保存在 [docs/本周共享算子统一任务规范_v2.0.md](docs/本周共享算子统一任务规范_v2.0.md)，其原始文件字节SHA256纳入配置和报告。复用 `kernels/hcu/add_relu_fp32.py`，没有改写旧任务或其历史证据。

本周 DCU 指定 A04/A05 两个形状的完整评测入口：

```bash
python -m runner.evaluate --task op01_f32_weekly_v2
```

同一个算子扩展到全部8个开发形状：

```bash
python -m runner.evaluate --task op01_f32_weekly_v2 --scope all
```

加 `--check-only` 仅检查正确性。普通输入按每个形状/seed独立初始化CPU生成器，在[-1,1)连续生成A、B，使用seed2026/2027；正负组合、全零与生命周期检查单列。输入在 `results/inputs/weekly-v2.0-op01-f32-v1/` 保存并校验生成器、文件和张量内容哈希，后续运行优先加载已有输入。

容差启动值atol=rtol=1e-6，状态为provisional；通过时只返回provisional_pass，不自动冻结或晋升。此版本任务报告使用schema1.1，历史任务仍为1.0。正确性后才进入正常输出分配的完整调用计时，输入生成、搬运、编译和检查均在计时外；独立Event单次与wall组均值使用3轮、每轮20次预热、50个Event样本与5组×50次wall，保存seed17实际调度、中位数和nearest-rank p90。

每次报告目录输出 `report.json`、`coverage.csv`、`raw_timing.csv`（check-only或错误项不生成虚假计时文件），另保留候选快照、生成HIP与worker日志。采样失败、未运行或数值失败保持实际状态，不用零耗时代替。

本轮36项软件测试通过；全部8形状、16个普通输入、2项专项及1项两次调用检查共19项通过，最大绝对误差0；8形状保存2640行计时CSV和8行覆盖表。最终报告：`reports/evaluations/20261126_125557_797793_935980/report.json`。多数小形状慢于PyTorch参考；A08一次wall观测约1.28倍，而Event约0.81倍，方向不同，尚未完成独立确认，不能写成已确认加速或瓶颈结论。

旧漏尾反例在默认block256下因N31小于一块而构建失败，原记录保留；用其支持的block16运行后，正确检出numeric_fail且timing=not_run，报告为 `reports/evaluations/20261126_125439_669115_4692f6/report.json`。不把构建失败冒充数值检错通过。

Agent默认仍使用此前的历史任务联调配置；本轮新增的是v2.0独立评测入口，没有混用两版评分或发起新模型搜索。容差共同登记/冻结、独立复跑、Profile诊断及Agent的v2.0任务适配继续分步推进。

## OP02/F32-v1 ReduceSum接入（2026-11-26）

核心源码：`kernels/hcu/reduce_sum_fp32.py`；独立任务四件套：`tasks/op02_f32_weekly_v2/`；任务适配：`runner/weekly_op02.py`。OP01和OP02共用`runner/weekly.py`中的输入归档、接口/生命周期检查和报告流程，共用原timing模块的Event/wall协议；编译器以完整(M,N)区分不同矩阵，避免同N不同行数的编译对象混用。原OP01任务定义和保存输入未改，新的runner_hash与历史测量保持独立。

首版每行一个HCU block，`block=256`表示列分段长度，`threads=128`表示线程数。逐段加载到FP32累加片段，再调用TileLang的HCU归约，输出`[M,1]`；不存在降精度或用PyTorch求和代替候选内核。参考是同设备`torch.sum(x,dim=-1,keepdim=True,dtype=torch.float32)`。

DCU指定R04/R06两形状的完整入口：

```bash
python -m runner.evaluate --task op02_f32_weekly_v2
```

加`--scope all`执行本算子8个开发形状，加`--check-only`只检查。省略candidate时按任务选择对应HCU源码；历史默认任务保持独立。CPU输入用seed2026/2027，保存并复用在`results/inputs/weekly-v2.0-op02-f32-v1/`。三项专项分别为R06最后一列为1、R03正负抵消、R01全一；另做R01同输入地址两次调用与旧输出保护。

启动容差atol=1e-3、rtol=1e-5，仍为provisional，尚未共同冻结。OP02初版43项软件测试通过，计时适配修正后共44项通过；ReduceSum全部8形状20项检查重新通过诊断，最大绝对误差`3.0517578125e-05`。最终报告为`reports/evaluations/20261126_132531_779000_89347d/report.json`，保存8行coverage和2640行独立Event/wall采样。多数wall观测比参考慢，R06本次约1.21倍；这不是独立确认后的性能收益，也尚无hipprof瓶颈结论。

受控漏最后一列的反例为`tests/fixtures/reduce_missing_tail.py`；在`--fixture --scope dcu --check-only`下实际检出numeric_fail，尾元素专项最大误差1，timing=not_run。报告为`reports/evaluations/20261126_131515_594649_fceae3/report.json`，不进入排名。

两项DCU首测均已有v2.0开发实测，仍需共同容差登记/冻结、独立复跑及进一步Profile。Agent的v2.0任务适配与预算搜索尚未执行；不把现有历史Agent配置当作已经覆盖本周任务。

计时复核修正：将动态参考模块解析、编译对象/输出形状等静态准备移到采样之外；采样只执行正常参考调用、正常输出分配和候选计算。新增测试确认模块只解析一次、每次输出正常分配且旧输出不被覆盖。原OP02初版报告`reports/evaluations/20261126_131435_938258_f752cc/report.json`保留为评测工具诊断记录，不与修正后样本混合统计。OP01也按修正后的共用入口进行独立回归，旧契约和原始记录继续保留。


## OP02 R05/R06 hipprof诊断（2026-11-26）

入口为`runner/profile.py`，测试为`tests/test_profile.py`，该阶段共50项软件测试通过。每条采集命令仅处理一个形状的一种实现：

```bash
python -m runner.profile --baseline-report reports/evaluations/20261126_132531_779000_89347d/report.json --shape-id R05 --implementation candidate
```

仅解析已有采集，不运行GPU：

```bash
python -m runner.profile --analyze reports/profiles/20261126_135126_877976_5c4692
```

采集重用基线候选快照、任务及seed2026输入并核对哈希；编译/正确性/预热在记录前完成。hipprof以trace-off启动，使用roctracer_start/stop记录20次正常调用，包含输出分配与末尾同步。当前导出器没有可见roctx命名范围事件；实际范围通过显式开关和20条目标kernel/20条启动API核对。解析采用原始整数BeginNs/EndNs，未改写trace。

| 形状/实现 | grid | block线程 | 动态共享内存B | 插桩kernel median/p90 μs | 采集目录（reports/profiles下） |
|---|---|---|---:|---|---|
| R05首版 | 1×1×1 | 128×1×1 | 512 | 4.96 / 49.44 | 20261126_135126_877976_5c4692 |
| R05参考 | 1×1×1 | 512×1×1 | 2048 | 9.04 / 9.28 | 20261126_135436_012490_2f4306 |
| R06首版 | 128×1×1 | 128×1×1 | 512 | 4.48 / 4.64 | 20261126_140017_597120_dd5ce9 |
| R06参考 | 16×1×1 | 64×8×1 | 0 | 12.48 / 12.96 | 20261126_140114_187944_c1f08a |

各目录保留metadata/request/worker_result/capture.log、trace JSON/DB/CSV、生成HIP及analysis.json。前两份采集代码为提交a882e82版本，后两份加入了解析器，但worker、TraceControl和trace_calls未改；采集与解析源码哈希分别登记。

正常benchmark继续使用`reports/evaluations/20261126_132531_779000_89347d/report.json`：R05参考/候选wall为8.00944/10.63616 μs，R06为12.89132/10.65138 μs。上述Profiler时长不进入正常性能表，不作加速比。R05候选有5条约49—50 μs长尾；R06候选kernel区间并集92.80 μs、首尾跨度315.84 μs，中间223.04 μs没有记录到目标kernel，但不能据此断言是访存或全由Python造成。API与GPU区间重叠，不能相加推算计算/访存比例。

R05两者均只有1个block，因此一个block不能单独解释相对退化。生成HIP确认候选串行遍历17个列片段、每线程两个局部累加值，再做128线程归约；线程和局部工作分配是待验证的优化方向。没有采集硬件带宽、occupancy、VGPR和静态LDS，均保持未知；动态共享内存不是总LDS，kernel.csv的100%也不是计算时间占比。

本轮未改核。唯一下一实验：保持block=256、一行一块及FP32契约，比较threads128/256；先检查生成代码和全部8形状正确性，再按原正常Event/wall协议配对复测，保留退化。正式容差冻结、独立确认、v2.0 Agent适配、Profile反馈接模型及本人复现仍未完成。


## OP02 128/256线程直接对照（2026-11-26）

保持block=256、一行一块及FP32契约，只改变threads；内核源码及128线程默认值保持原状。新增`runner/compare.py`，复用已有编译器、设备检查、正确性与`benchmark_weekly_pair`。两份输入报告必须在全部20项正确性通过，且源码/任务/环境/容差/物理卡/保存输入一致；同一配对进程再检查16项计时输入，全部通过后才采样。55项软件测试通过。

本轮两个配置分别检查：

```bash
python -m runner.evaluate --task op02_f32_weekly_v2 --scope all --block 256 --threads 128 --check-only
python -m runner.evaluate --task op02_f32_weekly_v2 --scope all --block 256 --threads 256 --check-only
```

按本轮保存的正确性报告直接配对：

```bash
python -m runner.compare --baseline-report reports/evaluations/20261126_141910_054182_476781/report.json --candidate-report reports/evaluations/20261126_142012_065328_34635b/report.json
```

报告在`reports/comparisons/20261126_142247_606209_2e238a/`，保存JSON、2640行CSV、候选快照及两种配置生成的HIP。这里reference标签表示128线程，candidate表示256线程，并非PyTorch；不与旧PyTorch时长相除。

| 形状 | 128线程wall μs | 256线程wall μs | wall比值128/256 | Event比值 |
|---|---:|---:|---:|---:|
| R01 | 11.345 | 11.323 | 1.002 | 0.991 |
| R02 | 11.276 | 11.152 | 1.011 | 3.383 |
| R03 | 11.260 | 11.255 | 1.000 | 1.011 |
| R04 | 11.295 | 10.831 | 1.043 | 0.993 |
| R05 | 11.548 | 11.257 | 1.026 | 1.108 |
| R06 | 12.016 | 14.562 | 0.825 | 0.944 |
| R07 | 11.304 | 33.147 | 0.341 | 0.301 |
| R08 | 10.923 | 11.242 | 0.972 | 0.981 |

使用原3轮、每阶段20次预热、50个Event单次样本和5组×50次wall协议，主指标仍为wall_group_mean_us。R05小幅改善且跨内部轮次波动，R06/R07退化；R05/R06描述性wall比值几何平均0.9201，全部8形状0.8590。不支持默认替换，保留128线程，不宣称冻结收益或独立确认完成。R02的Event大比值与wall不一致，不能用来宣称内核快3倍。

两配置各20项正确性通过，最大绝对误差均为3.0517578125e-05，容差仍provisional。生成HIP确认17段循环不变，partial[2]变为partial[1]，最终AllReduce由128变256线程。256线程另采R05/R06 profile，目录分别为`reports/profiles/20261126_142407_536438_94022a`、`reports/profiles/20261126_142441_926696_40ef05`；每份20条kernel，实际grid分别1/128块、每块256线程、启动动态共享内存1024 B。插桩kernel median/p90分别3.52/3.68、5.60/6.40 μs，仅作诊断。

动态共享内存由原512 B增为1024 B是观测事实，但没有occupancy、静态LDS、VGPR或带宽计数器证明其为退化原因。R07尚缺专属profile，下一项只诊断其128/256线程退化，不继续扩线程或分段参数。Agent的v2.0适配及Profile反馈接模型继续待办。


## OP02 R07长行诊断（2026-11-26）

补R07=[4,16384]的128/256线程各20次独立hipprof，并仅对R07做一次正常配对复测；不改内核或默认128线程。代码/测试提交9aa6993，57项软件测试通过。profile入口接受R07，compare入口可用--shape-id选择单形状，不传时仍对照8形状。

```bash
python -m runner.profile --baseline-report reports/evaluations/20261126_141910_054182_476781/report.json --shape-id R07 --implementation candidate
```

上例candidate为128线程报告中的自定义核；改用256线程报告可独立采另一份。仅R07正常配对：

```bash
python -m runner.compare --baseline-report reports/evaluations/20261126_141910_054182_476781/report.json --candidate-report reports/evaluations/20261126_142012_065328_34635b/report.json --shape-id R07
```

新正常报告在`reports/comparisons/20261126_143758_457656_ae61ca/`，330行原始采样、2项重新正确性检查通过。完整20项门槛仍依赖两份已核对的输入报告。

| 观测 | 128线程wall μs | 256线程wall μs | 128/256 |
|---|---:|---:|---:|
| 前一轮8形状运行中的R07 | 11.304 | 33.147 | 0.341 |
| 本轮R07新进程 | 10.860 | 14.219 | 0.764 |

退化方向复现，但本轮256线程约慢31%，不支持把旧2.93倍作为稳定比例；两个运行分别保留，不合并或挑最好。使用相同3轮、20次预热、50个单次Event、5组×50次wall及seed17交替顺序，仍为开发观测，非正式性能结论。

两份新profile分别为`reports/profiles/20261126_143505_823755_b5b1c3`（128线程）和`20261126_143546_375025_f14644`（256线程）。实际grid均4块，每块线程分别128/256，动态共享内存512/1024 B；各20条同一种kernel、20次启动API、184条HIP API。kernel记录median/p90为5.60/53.28、13.68/14.88 μs，128线程最长370.08 μs；长尾使插桩总耗时排序与正常wall不同，不能用来计算优化加速比。没有带宽、occupancy、VGPR或计算/访存占比计数器。

R07生成HIP的128线程版本使用`hcu_buffer_load<float,2,false>`接收两个相邻值，256线程使用普通标量数组表达式，两者都是64段循环、相同逻辑输入量。当前HCU归约模板的共享缓冲阶段从1变2、源码路径显式同步点从2变4。它们确认代码路径不同，未证明哪一项贡献了多少时间，也未核对最终ISA指令。额外kernel或更多启动API次数不受支持。

下一项只固定256线程、block256、64段循环及原归约，尝试同宽度buffer_load<float,1>替换普通读取，先查生成代码再做正确性和R07配对计时；本轮没有实现。容差共同冻结、正式独立确认、本人复现和v2.0 Agent/Profile反馈接模型继续待办。


## OP02固定256线程的buffer标量加载候选（2026-11-26）

新增`kernels/hcu/reduce_sum_fp32_buffer.py`，固定block=threads=256，只把普通标量读取换为同宽度hcu_buffer_load<float,1>，原基线与默认128线程保持原状。T.import_source的自定义代码需先包含hip/hip_runtime.h；首次包含顺序错误导致compile_fail，修正后全部20项正确性通过，最大绝对误差3.0517578125e-05，容差仍provisional。首次失败报告`reports/evaluations/20261126_152410_205803_b18cef/`及日志保留；成功报告`reports/evaluations/20261126_152452_486739_6fc96e/`。

候选独立检查：

```bash
python -m runner.evaluate --task op02_f32_weekly_v2 --scope all --candidate kernels/hcu/reduce_sum_fp32_buffer.py --block 256 --threads 256 --check-only
```

`runner/compare.py --experiment scalar-buffer`只允许登记的原版/候选、相同256线程计划和R07；原threads模式仍要求同源码，规则没有放宽。两份源码快照和生成HIP各自保存，避免相同线程数下覆盖。59项软件测试通过，原计时函数和内核不变。

```bash
python -m runner.compare --baseline-report reports/evaluations/20261126_142012_065328_34635b/report.json --candidate-report reports/evaluations/20261126_152452_486739_6fc96e/report.json --shape-id R07 --experiment scalar-buffer
```

reference标签是普通标量读取256线程，candidate是buffer标量读取256线程；不是128默认起点或PyTorch计时。

| 独立R07正常运行 | 普通标量wall μs | buffer标量wall μs | wall比值 | 耗时降低 |
|---|---:|---:|---:|---:|
| 20261126_152738_650406_20b1d1 | 14.280 | 10.838 | 1.318 | 24.1% |
| 20261126_152949_364381_f21a26 | 14.297 | 10.744 | 1.331 | 24.8% |

两份报告在reports/comparisons相应目录，各330行原始采样；均按原3轮、每阶段20次预热、50个Event单次样本、5组×50次wall及seed17交替顺序。独立开发复测方向一致，不合并样本择优，不宣称冻结后的正式验收。生成HIP主核除加载累加行外文本相同，均64段循环、原256线程AllReduce、相同FP32输入输出。

两份独立profile为`reports/profiles/20261126_152843_112879_a7903c`（普通标量）和`20261126_152914_757024_9bcf2c`（buffer标量）。实际均4块×256线程、动态共享内存1024 B、20条kernel/20次启动API。插桩kernel median/p90为14.56/14.88、3.36/3.84 μs；kernel并集291.36/70.56 μs，首尾跨度304.16/307.20 μs，间隙12.80/236.64 μs。它们用于诊断，不作正常加速比或计算/访存比例；最终ISA、缓存、带宽、VGPR及occupancy仍未核对。

本次支持加载表达式及其编译路径影响R07表现，无需先改归约就观察到改善；不证明旧128/256全部差异都由某条访存指令造成。保留实验候选，默认仍128线程；不能用旧128时间与新候选跨运行相除。后续Agent增量见下一节，原观测身份和限制不变。

## v6 Profile Agent 框架（2026-11-27）

本增量沿v6第十一章/G6在现有工程实现，首个任务是OP02 ReduceSum。执行链为：

```text
配置/任务合同 → 策略注册与源码hash → 正确基线/自对照
→ 正常计时/选择性hipprof → 原始或结构化事实
→ 模型假设/证据/一个动作/反证 → 合法性与预算校验
→ 同一CLI真实评测 → 反馈 → 切换/停止/回退
```

| 模块 | 实际职责 |
|---|---|
| `registry.py` | 区分策略和参数；候选的父版本、单因素变化、源码hash、合法路径、策略预算及fallback |
| `feedback.py` | 区分normal与插桩数据；绑定输入/源码；字段保留单位/范围/来源；缺少计数器记null；提供不确定性诊断信号 |
| `advisor.py`、`schemas/agent_decision.json` | Qwen输出evaluate/profile/stop；提出假设、证据、备选原因、预期及反证；请求响应原样保存 |
| `search.py` | mandatory baseline、去重、总/分策略/模型/Profile/墙钟预算；失败记账、停滞切换、best_valid/best_improved、停止和回退 |
| `backend.py` | 调用原runner.evaluate/profile/compare子进程；全量20例正确性，8形状normal计时；自对照校准及两次新进程候选确认 |
| `mcp_server.py` | stdio JSON-RPC MCP；describe_task和run_search复用同一受控入口，每服务会话最多执行一次搜索 |

`single_stage`登记默认128线程、普通256、普通64和block512/threads128；`buffer_scalar`登记已有buffer256。每条父子边只改线程、逻辑块长或加载路径；buffer必须在普通256正确后才可用。64线程和block512是新配置，必须新检查。buffer不是模型新发明；两阶段/向量化核尚未在此注册表实现，模型不能选择未实现动作。

以下各是一条独立工程入口，先激活`env/activate.sh`：

```bash
python -m agent.search --policy fixed --feedback F3
```

```bash
python -m agent.search --policy live --feedback F3
```

本地MCP服务入口：

```bash
python -m agent.mcp_server --config configs/agent_reduce_sum.json
```

外部MCP/DSH客户端需在此工程目录及已激活环境启动服务；stdio只传JSON-RPC，子进程日志写原报告目录。传输层实现和实机工具调用不代表已安装、配置或验收外部DSH客户端。模型仍只操作登记计划，不直接执行任意源码。

配置`purpose=integration`用于本次框架验证：即使计时波动，仍可验证编译、差分、Profile、模型反馈和回退；禁用排名及晋升，返回原默认。`purpose=optimization`才启用优化搜索，必须先通过全量正确性和新进程基线自对照。若初测不稳而新的自对照稳定，保留initial_timing后用新观测继续；自对照仍不稳则停止。阈值不为通过测试而放宽。

当前开发配置最多4个新候选、7次模型请求、4次Profile及1800秒总墙钟；基线额外单列，失败/重复建议均记账。每次Profile是一个形状的一种实现，内部20次调用仍单列。CPU亲和性配置为NUMA0的CPU16，仅作用本工程进程和子进程，实际集合随轨迹保存，不改变系统设置。

优化模式以8形状完整调用wall计时为依据；候选短测领先仅作筛选，最终至少两次独立进程的同轮配对，并检查最差形状、IQR和收益门槛。门槛采用本轮基线自对照噪声与登记下限的较大者，仍属开发策略，不当作正式冻结的BW1000标准。默认内核不会被框架自动改写。

F0/F1/F2/F3接口均已实现：F0不含时延、排名或保留理由；F1增加normal时延；F2提供实际原始trace及同源analysis；F3转换为带来源的事实和缺失项。专家规则默认不发送给模型；启用时条件标为`+expert_rules`，不能归因于格式本身。不同反馈组的公平性、上下文长度及正式重复次数仍须另行冻结；本次不宣称完成消融实验。

输出继续位于`results/agent/<run_id>/`：trajectory、配置及框架源码hash、逐轮模型请求/响应/parsed、operations日志和独立原始报告引用。kernel/正常计时CSV/Profile仍在原`reports/`归属。API/activity没有带宽、occupancy、计算/访存比例时保持未知，不从间隙或跨进程wall差值反推出这些指标。

### 本次集成验证结果

97项CPU软件测试通过，包含旧Add+ReLU回归、F0信息隔离、来源错配、非法/重复建议、有限修复、停滞切换、回退、嵌套worker超时清理、中断状态及MCP错误传播。实际执行如下；计时波动记录和被拒绝的模型建议均保留。

| 执行 | 真实结果 |
|---|---|
| MCP固定策略 `20261127_154232_3f1a7000` | 5配置各20例通过；每配置8形状正常计时；2次Profile；103.547秒；预算停止，保留baseline128 |
| Qwen初次闭环 `20261127_154445_1affae4b` | 基线/普通256/buffer256各20例通过；模型请求对未验证plain64做Profile，被拒绝；随后新增明确可用Profile列表和一次计费修复机制 |
| Qwen最终闭环 `20261127_154936_6ee4d076` | 5配置各20例通过；7次真实请求、114030 tokens；4次Profile；232.213秒；模型预算耗尽，保留baseline128 |
| 附加直接配对 `20261127_155521_202152_302309` | 默认128与buffer256在8形状同轮比较，2640行CSV；作为集成诊断独立保存，不回流搜索或触发晋升 |

最终Qwen动作顺序为：基线R06 Profile → 基线R05 Profile → plain256评测 → plain256/R07 Profile → plain64评测 → tile512评测 → buffer256评测。它根据实际反馈申请额外观测，并提出了备选原因和反证条件；这些建议不自动成为已证实的瓶颈结论。例如“减少线程数可能减少串行迭代次数”并不符合当前固定block的源码：外层tile次数是ceildiv(N,block)，不随threads直接减少。证据ID合法只保证引用可追溯，不能保证模型的因果解释正确。

本次完成G6所需的受控Agent工程闭环验证，未完成完整源码自由生成、外部DSH客户端接入、更多算法策略或正式F0—F3消融。优化模式早期四次稳定性停止记录也保留；未放宽10%离散度门槛、未更改任务数值合同或默认内核，MatMul未修改。本周原有两候选CUDA对照与本次四新候选DCU研究集成预算分别保存。

## 多算子优化平台第一步：任务适配入口（2026-11-27）

`runner/task_registry.py` 集中登记可执行任务、默认HCU源码、输入签名、形状轴及执行绑定。`runner.contract.evaluation_task`、CLI和worker共用此登记。目录中的planned任务需要实现并登记适配后才能执行。

```bash
python -m runner.evaluate --list-tasks
python -m runner.evaluate --task op01_f32_weekly_v2 --scope all
python -m runner.evaluate --task op02_f32_weekly_v2 --scope all
```

执行worker前先核对任务身份、开发scope和契约哈希，未知任务明确拒绝。原weekly_op01/weekly_op02接口和历史首题入口继续通过注册适配执行。后续新增算子将逐步扩展调用及输出适配，源码补丁管理为下一工程步骤。

本次103项CPU测试通过。指定HCU上OP01的19项、OP02的20项检查均通过，各8形状正常采样2640行；历史首题24项回归通过。两项漏尾fixture均为numeric_fail且timing=not_run。报告分别位于reports/evaluations/20261127_181648_698365_3927a4、20261127_181746_442600_acc7ab、20261127_181820_647564_a1b0b1、20261127_181848_922340_1672e2、20261127_181858_796635_0d5a5b。OP01/OP02容差状态仍为provisional，测量身份为开发验证。实现提交ac9456d。

## 多算子优化平台第 2 步 · 源码候选与补丁

以下命令沿用已激活的 HCU 工程环境。登记入口文件时，可用多个 --include 指定同一源码根下的辅助文件。候选里的 Python 文件使用相对导入加载包内模块。

```bash
python -m optimization.candidates register --task op02_f32_weekly_v2 --source-root kernels/hcu --entry reduce_sum_fp32.py
python -m optimization.candidates apply --task op02_f32_weekly_v2 --parent "$PARENT_ID" --patch "$PATCH_PATH"
python -m optimization.candidates show "$CANDIDATE_ID"
python -m runner.evaluate --task op02_f32_weekly_v2 --scope all --candidate-id "$CANDIDATE_ID"
```

PARENT_ID 和 CANDIDATE_ID 取自对应命令返回的 candidate_id，PATCH_PATH 指向已审阅的文本补丁。补丁路径以源码根目录为基准。候选 ID 绑定任务、契约、入口、文件哈希、父版本与补丁哈希。登记在 results/source_candidates 下，评测复制完整候选到当次报告的 source_bundle 目录。worker 核对清单、任务和所有文件后编译。原有 --candidate 路径仍适用于单文件评测。

实现提交 c604553。109 项软件测试通过。OP01 单文件补丁 `20261127_185021_024265_c90cd6` 和 OP02 双文件补丁 `20261127_185052_526889_2a549e` 各完成 8 形状正常计时，分别通过 19 项、20 项检查。父版本回归及历史首题也已通过。OP01/OP02 数值状态为 provisional。多文件源码包的统一配对和 Profile 采集在方案第 3 步接入。

## 多算子优化平台第 3 步 · 配对计时和 Profile

在已激活的 HCU 工程环境中，用两份通过完整开发正确性检查的源码包评测报告执行配对。命令中的变量均为已有报告或采集目录。

```bash
python -m runner.compare --experiment source-bundle --baseline-report "$BASELINE_REPORT" --candidate-report "$CANDIDATE_REPORT"
python -m runner.profile --baseline-report "$CANDIDATE_REPORT" --shape-id A06 --implementation candidate
python -m runner.profile --analyze "$PROFILE_DIRECTORY"
```

配对和采集从任务契约取得形状与调用方式，核验保存的输入及源码快照。Profile 解析记录 gated 窗口内重复的 kernel 启动顺序。候选采集输出 `feedback.json`，其中观测可追溯到分析文件、原始轨迹和候选评测报告。API/activity 轨迹中缺失的硬件计数器以空值表示。

`ea603d0` 通过 112 项软件测试。Add+ReLU 和 ReduceSum 各完成 8 形状配对和一次真实 hipprof 采集，两项配对共保存 5,280 行样本。旧 OP02 单文件配对和历史轨迹解析亦通过。

## 多算子优化平台第 4 步至第 8 步 · 开发工程

由已通过评测并采集 Profile 的源码包发起建议会话。`propose` 可返回建议或登记补丁，`show` 查看会话。审阅会话内的 `proposal.diff` 后，用其 SHA-256 验证该补丁。本项目的评测和配对进程持有 HCU 作业锁直至退出。每次尝试先登记运行 ID，再启动评测或配对。同一条验证命令重试时会找回该 ID 下的已完成报告并补写 SHA-256 回执。中途停止的作业仍受重试预算限制。MCP 的 `source_session` 工具可查询会话与回执。

```bash
python -m agent.source_workflow propose --profile "$PROFILE_DIR" --patch --feedback F3
python -m agent.source_workflow show "$SESSION_ID"
python -m agent.source_workflow validate "$SESSION_ID" --reviewed-sha256 "$REVIEWED_PATCH_SHA"
python -m agent.source_workflow feedback "$SESSION_ID"
```

开发清单包含六个独立 FP16 基线及两项融合，每项覆盖八个形状。融合支持保留、重算、写回及分离、部分融合、全融合。生命周期输出是源码层逻辑量。下列入口可以规划预算实验、运行融合搜索、验证新形状与计量连接两项融合的计算片段。

```bash
python -m runner.evaluate --list-tasks
python -m optimization.experiment_matrix --task residual_rmsnorm_v1 matmul_bias_silu_v1 --budget 16 32 64 --method random grid static structural calibrated --compare-liveness --plan
python -m optimization.fusion_search --task residual_rmsnorm_v1 --method calibrated --budget 16
python -m optimization.shape_selection --search "$SEARCH_REPORT" --shape 17 2003
python -m optimization.fragment --shape 127 255 129
```

开发通过依据各任务 provisional 契约。已实测 16 次预算的校准搜索、两组各三种融合结构、两个开发集外形状和四条计算片段路径。正式验收依赖冻结的测试集、设备及测量规则。模型候选由源码审阅入口提交实机验证。容器正确性检查复用同一审阅哈希和任务契约。容器使用本机缓存镜像、专用 UID 记录及 TileLang 的可执行临时目录，只映射分配的 BW1000_H。报告写入会话的 `isolated_checks/`。常规 `validate` 执行完整评测和配对计时。

```bash
python -m agent.source_workflow validate "$SESSION_ID" --reviewed-sha256 "$REVIEWED_PATCH_SHA" --isolated-check
```

## 多轮源码优化任务

`python -m agent.source_rounds "$SESSION_ID"` 从一次已审阅、已评测的源码会话准备第二轮输入并查询任务状态。初始父版本沿用已评测基线。增加 `--submit` 将请求发给同一模型；格式或补丁校验失败后可用 `--submit --retry-invalid` 做一次纠错。重复提交会查回已有结果。任务记录和初始请求位于 `results/source_optimization/tasks/<首轮会话 ID>/`，第二轮原始请求、响应和决策位于返回的 `session_id` 对应目录。生成补丁时沿用原有审阅和验证入口。


### 自动多轮任务

在 `source env/activate.sh` 后运行。起点可以是已通过全形状正确性验证的 source-bundle 评测，也可以是已完成审阅和配对的旧会话。任务 ID 绑定起点、反馈级别和预算，重复启动同一配置会复用原轨迹。

```bash
python -m agent.source_campaign start my-reduce --session a4b767746f3c499f88b62fcd5e5efc8e --mode F3 --model 5 --patch 2 --profile-budget 1 --pair 8
python -m agent.source_campaign show my-reduce
python -m agent.source_campaign resume my-reduce
```

以评测为起点时使用 `--baseline <report.json>`，可用 `--profile <directory>` 绑定同一源码的已有采集。MCP 的 `source_campaign` 工具接受同名启动、查询及恢复操作。需要逐补丁审阅的任务在启动时使用 `--review`，核对轨迹内的 diff 后执行 `approve <任务ID> <补丁SHA256>`。自动模式直接使用设备代码评分路径。

在源码任务加 `--operator-skill` 可载入本题的 BW1000 优化指引，加 `--repair-feedback` 可将本轮公开的编译原因、数值失败类别及证据归属交给模型修复。DAG 的 `campaign` 步骤接受对应布尔字段 `operator_skill` 和 `repair_feedback`。运行保存指引正文和哈希，重开同一任务沿用启动版本。需要自动登记证据归属及更具体的修复提示时，使用 `--repair-feedback-v2`，或在 DAG、MCP 的 `source_campaign` 启动参数中传 `repair_feedback: "v2"`。八题的准入条件与反证见 [优化技能](.agents/skills/bw1000-operator-optimization/SKILL.md)。

每轮保存原始模型请求与响应、源码和观测引用。F0 提供源码和正确性，F1 增加正常时延，F2 提供原始 Profile，F3 提供结构化事实。模型可修改、修复、指定形状补采或复测、停止。配对和确认消耗同一预算。全形状筛选及至少两次独立进程确认均通过才更新任务最佳版本。接受未确认候选进入下一轮修复由模型显式选择父版本。

候选 Python 在无网络的单卡编译容器中生成 gfx936 设备对象、参数映射、启动序列和临时张量描述。评分容器使用独立进程和工程参考实现，只运行设备对象，经完整调用计时后发布证据。当前后端支持指针参数、静态启动维度、连续张量及显式临时分配。完整调用包含 Python/ctypes HIP 启动开销，和历史 TileLang 调用采用不同执行路径。比较时在同一后端重跑两端。运行轨迹位于 `results/source_optimization/campaigns/<任务ID>/campaign.json`。


对已有正确候选执行独立开发复核可运行 `python -m optimization.qualification <campaign> <candidate-id>`。清单在计时前绑定双方评测、任务契约、运行代码、镜像、CPU 集和阈值。固定两次基线自对照、一次全形状筛选，满足门槛后进行至少两次独立确认。结果、各次报告哈希和按 PCI 地址采样的宿主负载保存在 `results/source_optimization/qualifications/<清单哈希>/`。重复运行相同清单复用回执。开发复核只输出选择结果，正式验收使用独立冻结的最终集。

归一化数值校准可用 `python -m analysis.norm_precision <全形状评测报告>` 在原始开发输入上对比 FP64 参照。Residual+RMSNorm 的完整评测及配对正确性检查在 D01 加测单个非零元素，核验残差相加后的 FP16 舍入。

源码任务按开发形状比较编译得到的完整设备对象、启动描述、工作区和输入输出信息。等价候选运行独立正确性检查并跳过计时，重复提交相同源码只消耗模型调用。编译容器内存为 2 GiB，设备评分容器为 4 GiB。新任务使用按轮生成的 JSON Schema 约束动作和父候选，并在允许性能反馈的级别返回筛选门槛与退化形状。

## 从任务契约生成 HCU 源码

在工程根目录激活环境后执行 `python -m agent.generation start --task op01_f32_weekly_v2`。本入口调用一次项目模型，登记完整源码包，按正式工程的开发契约编译、校验并计时。用 `python -m agent.generation show <run_id>` 查看候选、阶段及报告。原始请求与响应保存在 `results/source_generation/<run_id>/`。已审查的完整响应可用 `--replay <json>` 回放，来源单独登记。通过后的标准评测报告可作为 `agent.source_campaign start --baseline` 的输入。

新启动的生成和优化任务默认使用 Qwen 的思考配置（`enable_thinking=true`，最大输出 8192 tokens，模型请求超时 900 秒）。原配置用于复现之前关闭思考的实验。

生成入口支持任务目录中带 generation 绑定的任务，八项 v6 任务与独立 SiLU 扩展均已登记。共享千问忙时可用 `python -m agent.generation prepare --task op02_f32_weekly_v2` 保存任务和请求；`show <run_id>` 查看状态，`resume <run_id>` 显式调用模型并上机。默认使用千问思考配置。已有运行绑定模型配置和请求摘要。

Astra high 为可选配置 `configs/source_astra_high.json`。具备外网和进程级 `OPENAI_API_KEY` 的工作站可用同版本 `agent/responses_api.py dcu-hlk agent.generation start --task op01_f32_weekly_v2 --config configs/source_astra_high.json` 转发该次请求；源码优化命令使用相同方式并传入 `agent.source_campaign`。

## BW1000 多算子优化实验

八项 v6 任务均可用 `agent.generation prepare --task <task_key>` 准备请求，开发回放与真实生成按来源登记。已返回模型响应的失败运行可用 `repair <run_id>` 在三次总调用预算内修复。

本批预注册配置为 `configs/bw1000_optimization_study.json`，运行目录为 `results/research/optimization-v1`。使用 `python -m optimization.thesis_study search <运行目录>` 或 `feedback <运行目录>` 续跑等预算搜索或反馈实验。搜索保留实际独立 64 上限轨迹，并提取 16/32 前缀，耗尽空间时登记实际次数。库实现接口为 `python -m optimization.library_baselines <运行目录>`，增加 `--pair` 可直接与登记候选比较。


## P1 任务扩展入口

任务和组件通过 tasks/task_catalog.json 加载，adapter 与 optimization 使用接口版本 1。新增任务在 tasks/<key>/ 提供参考、输入、契约、容差和候选空间，在 kernels/ 提供实现，然后登记目录、模块入口及五类组件。后台评测进程从同一目录重新加载登记。

candidate_space 是可调用的 CandidateSpace，返回结构化计划，并提供 materialize 方法。analyzer 接收 task_key、shape、plan。profile_parser 接收采集目录。selector 接收搜索报告、形状、策略名。backend 接收工作目录、任务、源码快照、计划以及阶段名和设备锁。无可靠静态模型的任务将 analyzer 登记为 null。

CandidatePlan 校验策略、线程、block 和 tile。候选 IR 关联 task_hash、数值版本、空间版本、完整源码清单和设备评测。历史 SourceCandidate 的 ID 与文件结构继续有效。

SiLU 扩展验证使用以下入口。

    source env/activate.sh
    python -m runner.evaluate --list-tasks
    python -m optimization.fusion_search --task silu_fp16_dev_v1 --method grid --budget 4 --directory results/fusion_search/p1-silu-grid

同一搜索目录恢复会读取已有回执。独立复跑使用新的目录。结果位于 results/engineering/p1/，SiLU 的容差和性能均为开发状态。

## P2 生成与修复运行入口

新生成任务使用版本 2 回执：prepare → generate → register/preflight → evaluate → completed。每次修复保留父状态、原始响应、完整源码与父子补丁。三次总模型调用包含首次生成。请求已落盘而响应缺失时标记 model_result_unknown，恢复不自动重新派发；已有响应和已发布评测可直接恢复消费。

独立生成默认配置为 configs/source_generation.json：千问思考模式、2048 思考预算、8192 总输出上限和纯源码输出。源码优化默认使用 configs/source_optimization.json，同为 2048 思考预算；旧实验继续绑定原配置。ModelBackend 在 agent/model_backends.py 中登记 request、dispatch、decode；模型凭据从进程环境读取。生成绑定位于 tasks/task_catalog.json，源码静态检查不执行候选，数值正确性由隔离设备评分检查。MatMul+Bias+SiLU 另执行两次中间 FP16 舍入见证。

    python -m agent.generation prepare --task reduce_sum_v1
    python -m agent.generation resume <run_id>
    python -m agent.generation repair <run_id>
    python -m optimization.generation_study run results/engineering/p2 --protocol protocol-v2.json

P2 开发实验按协议选择思考预算，再对八项任务从零生成，结果位于 results/engineering/p2/。预算试验固定正确起点、同源 Profile、种子与请求文本。首次诊断的序列化顺序不一致，独立保留原始响应和成本，由 protocol-v2.json 明确接续；不用于预算选择。

P2 验收完成：198 项软件测试通过，11 项既有任务契约哈希保持不变。八题首轮通过 2/8，三次总调用预算内通过 6/8；ReduceSum、MatMul 连续截断失败。16 次生成与修复请求共 125,040 tokens。含四次严格预算对照和两次诊断，本轮共 22 次请求、190,441 tokens，用量全部已知。2048/4096 两组有效补丁均为 2/2，平均响应约 145/247 秒；按预登记规则选 2048，四个补丁均未晋升。

results/engineering/p2/audit-results.json 汇总逐题编译、正确性、正常计时、修复与成本。原始协议和代价记录在同目录保存。六项正确候选各完成 19 项检查及八形状计时；MatMul+Bias+SiLU 额外通过两项舍入见证。恢复整批实验后，请求、报告及结果摘要均未变化。修复反馈在开发中补强了一次，repair-policy-upgrade.json 记录当时状态；本轮为开发能力评估，不代表统一冻结算法后的正式性能证据。


## P3 分层生命周期与源码变换

生命周期事实由 analysis/lifecycle_evidence.py 绑定到候选源码、任务契约、执行计划、设备包、形状和 PCI。逻辑阶段、源码行区间与启动索引分开记录；工作区、每 block 声明和每 thread 声明不混加。登记模板按 AST 指纹匹配静态模型，新源码只提取显式分配及编译图可证实字段。未知寄存器存活、HBM 流量和 occupancy 保留 null。reserved_workspace_bytes 表示声明张量 payload 总量，不是 allocator reserved memory。

optimization/source_transforms.py 提供有前置条件的存储策略特化和独立列分块。策略特化保留契约舍入；列映射只接受单输出网格、singleton fragment 和可证明独立的计算结构，拒绝不适用源码。每次变换记录父子源码、补丁、前置条件和数值边界，并进入相同隔离正确性、舍入见证及完整调用计时流程。

    python -m optimization.lifecycle_study register results/engineering/p3
    python -m optimization.lifecycle_study run results/engineering/p3
    python -m optimization.lifecycle_followup results/engineering/p3
    python -m analysis.lifecycle_report results/engineering/p3

同一目录恢复复用已发布回执；独立复跑使用独立目录。当前开发实验在 HCU5（PCI 0000:b8:00.0）完成：固定池 36 次、独立轨迹 36 次、新源码 4 次全部正确，合计 1,444 项检查、608 组形状计时和 200,640 行正常采样；软件测试 225 项通过。本轮没有新模型调用。

三档输入 none/logical/layered 共享候选、初始化、种子及预算；回放为 24 个预算前缀，独立轨迹为每档每题 6 次。回放全部在预算 6 内访问池最优，独立轨迹未显示生命周期特征的稳定增量收益。288 组候选×形状的启动次数与显式工作区估计均匹配编译图；这不验证片上物理资源或真实 DRAM 流量。事后排序审计记录 138 对错误顺序、129 对无法区分的顺序，属于 12 个相关排序上下文中的描述性比较，不是独立样本或正式显著性结论。

P2 的单输出 block 矩阵融合源码生成 32/64/128/256 列四个候选。静态逻辑声明规则推荐 256，实测 128 更快；D08 的实际网格由 1,048,576 降为 8,192 blocks。一次八形状配对相对低效 P2 父源码几何平均加速 32.076 倍，最差形状为 0.996 倍；没有自对照与独立晋升确认，不更新默认实现，也不作为强基线或正式验收收益。

五份同源 activity Profile 与三次成功 standalone PMC 探针保留原始文件；另保留一次 worker 失败。VGPR/SGPR、shared memory size 和 scratch size 采用厂商字段原名，未证实单位的 size 不解释为字节，16×16×16 的资源事实不外推到 D08。后采集不输入消融。独立轨迹使用共享池预热后的设备包导出缓存，但正常计时由新进程执行。process-costs.json 单独核算物理进程成本，回放成本不重复计入；继承的 P2 生成成本另见 P2。

results/engineering/p3/audit-results.json 为结果入口，analysis-diagnostics.json、ranking-diagnostics.json、novel-followup.json 和 resume-verification.json 分别记录偏差、误排、后采集和恢复核验。恢复后摘要、请求、进程回执和设备报告均不变。阶段通过表示研究模块开发验收完成，后续按 tasks/plan.md 推进 P4，正式性能验收仍在 P7。


## 完整项目统一入口

统一项目入口为 agent.project，配置为 configs/project_pipeline.json。配置包含八题生成与评测、两项融合搜索、Profile、生命周期分析、源码 Agent、运行目录、显式形状特化、模型计算图和证据审计，共 18 个阶段。生成的 mode 支持 registered、replay 和 model；默认工程配置使用登记源码建立可运行基线，切换 model 后使用已有 ModelBackend 与三次以内的生成修复预算。源码 Agent 的模型、补丁、Profile、配对和墙钟预算单独配置。

    source env/activate.sh
    python -m agent.project capabilities
    python -m agent.project plan configs/project_pipeline.json
    python -m agent.project start configs/project_pipeline.json results/project_runs/my-project
    python -m agent.project run results/project_runs/my-project
    python -m agent.project show results/project_runs/my-project
    python -m agent.project pause results/project_runs/my-project
    python -m agent.project resume results/project_runs/my-project
    python -m agent.project export results/project_runs/my-project results/releases/my-project

协议冻结配置、代码、任务文件、模型配置与设备映射。每个阶段绑定输入摘要和输出 SHA-256；暂停在阶段边界生效，已完成阶段恢复时复用原回执。已派发而缺少结果的阶段标为 unknown，需要解决现有派发状态；不会自动重新请求模型或重新发起设备作业。修改已冻结代码或配置时使用新的运行目录；旧运行继续对应它冻结的代码版本。

开放搜索位于 optimization/search_protocol.py、search_providers.py 和 open_search.py，分别实现六类接口、多来源候选与调度状态机。登记计划、源码快照、受约束源码变换及模型生成回执进入同一隔离评测。源码与执行计划共同去重，设备代码等价另行标记，候选失败、未知成本、导出缓存与预算前缀分别保留。项目账本对每个实际进程和模型请求去重计账；导入的历史模型成果不算作本轮新调用。

runtime_dispatch 从正确评测绑定设备包，支持固定、近邻和加权近邻分发。未编译形状及 CPU 调用回退契约参考；新形状须通过 runtime_specialization 的随机、零输入、尾部与输出生命周期校验后才进入目录。运行时不导入候选 Python。model_graph 用通用张量依赖描述计算片段，FFN 示例在 configs/ffn_graph.json；分发、输出分配、工作区和中间张量均留在真实调用路径。源码 Agent 的最佳正确版本作为目录输入，新增实现可以进入后续执行。

2026-11-30 框架开发验收：最终 18 阶段流程通过，八题登记源码均通过生成与评测入口，四条 FFN 替换路径正确且两段均执行设备代码。小预算搜索验证登记、模型回执、快照和变换来源；重复快照不重复评测。243 项软件测试通过。主流程与补充检查本轮使用零次新模型调用，模型能力评估和正式优化实验继续使用原阶段计划。results/engineering/framework/audit-results.json 区分最终观测、先前集成观测和修复前的失败诊断；旧流水线保留其冻结协议。

evidence_bundle 导出源码快照、Git bundle、原始报告、采样和引用闭包，可用 python -m optimization.evidence_bundle verify <交付目录> 校验。重复导出相同输入复用已有归档，已有交付物被人工修改时拒绝覆盖。当前完成的是工程连接验收；16/32/64 搜索强化、F0–F3 正式消融、未见形状实验、BW1000 正式验收、L40 和外部复现仍保留为后续任务。


冻结的最终设备流程对应提交 9ce9eca；发布器随后修正了虚拟环境解释器符号链接的归档分类，系统解释器只进入外部运行依赖清单。发布器修正单独通过软件回归与实际导出校验，不改变原设备流程、计时或冻结协议。复查旧运行时使用其冻结代码版本，当前发布代码使用新运行目录。


### 工程负载设备选择

测试可先执行 `python -m runner.device_pool --record results/engineering/<run>/device-selection.json -- python -m <测试入口>`。选择器在独立未屏蔽进程核对全部八张卡的 HIP/PCI 映射，采五次负载和显存，锁定本工程卡级作业槽后复查。选择通过进程环境和容器传递，报告记录物理 PCI。同组参考、候选与恢复始终绑定该卡。扫描不提供其他用户作业的排他保证，正常计时仍需自对照和独立确认。原始 mem_busy_percent 暂保留为未验证字段，新实验协议单独登记准入指标。

硬件证据入口为 `python -m runner.hardware results/engineering/<run>/hardware`，输出原生 HIP 属性、工具链命令、字节/频率单位、探针源码及二进制哈希。


### 工程负载首轮研究结果（2026-11-30）

本轮完成有 Qwen2.5-7B 几何来源的八题 18 形状开发基线、归一化线程/生命周期机制、两轮独立确认和同卡硬件参照。新记录绑定 PCI 0000:9e:00.0，形状按 M/N/K 具名解释；配置来源不视为模型调用频率。

Residual+RMSNorm 的原 retain 实现通过逐形状 U 舍入见证并确认优于成熟组合；线程/recompute 新变换未形成全形状确认收益。FP16 融合 GEMM 的 T128 随机失败，以及 TorchScript FP32 融合的两处精确舍入失败均被拒绝计时。

固定同一 FP32 GEMM 后，单 epilogue 在 T128 两次独立确认约 1.077 倍；T1 约 2% 未过最小收益线。完整调用的输出提前分配使峰值增加一个输出；同设备 HIP/机器码的上层 return_tensor 对照收回 T128 的 4,849,664 B、T1 的 37,888 B，未确认分配顺序带来的时延收益。正式 caller-output ABI 和运行目录选择保持原接口，未自动晋升。

完整口径、逐题绝对微秒、负结果、代码/启动、同卡容量、成本与原始数据见 [工作负载研究入口](results/engineering/bw1000_workloads/README.md)。三个冻结记录分别为 batch01（dc43058）、epilogue01（19b9b8d）、lifetime01/parent-pci（47a43bf）。最后一批自动选到另一 PCI 时，冻结器先拒绝计时；原扫描与同卡重扫均保留。

252 项软件回归通过，0 次新模型调用；四份原有未跟踪文件原哈希保持。本批为开发研究，P4–P8、P7 最终集、模型 Agent 增量、真实模型频率与 L40 仍沿原计划。


### 真实轨迹与生命周期增量研究（2026-11-30）

从 bfcc2b2 接续，trace_lifecycle01 完成真实 Qwen2.5-7B 权重的受控 BF16 预填充/解码轨迹、两融合生命周期三组实际 Agent、独立确认及 T32/FFN 后续。ModelScope 每文件修订与发布方 SHA-256 校验通过，模型与隔离 Transformers 运行依赖位于 /srv/shaowenjie-storage/hlk/runtime/workload-cache；核心环境和源码位置保持原约定。

四个请求包含 4 次 prefill 和 12 次 decode forward、5408 条模块记录；另有 2720 条 ATen 白名单调用及一段 gated hipprof 的 5756 个 kernel 活动。形状、BF16 精度、权重转置布局、Softmax 长度桶和占比分母均保留，模型调用频率只对该受控样本成立。

Residual+RMSNorm 和 MatMul+Bias+SiLU 的 T1/128 固定动作池共16候选、32形状观测。项目 Advisor 实际执行24次模型请求，固定种子17/29和思考设置，三组只改变生命周期信息；未选候选时延及独立确认不进入请求。归一化全部保留 retain128；矩阵从 none 的 early128 转向 late128/256，但直接同窗两次确认速度比仅约1.0003–1.0017，未过3%线。源码可见的生命周期仍可被 none 自行推断，有限动作测试不代表任意源码 Agent 或F0–F3。

评价端封存的 T32 插值及完整 FFN 四路径各两次实测均正确；双替换约757.2/757.6微秒、1.0400/1.0384倍。FFN 是毕设FP16契约图，不是Qwen门控BF16整层。五法16/32/64因果前缀在有限池16前耗尽，不能虚构独立预算优势。255项软件回归通过，24次模型请求报告736192 tokens；成本分为一次物理池、独立确认、实际模型与虚拟回放。

完整协议、可见性审计、成本、时延、源码和原始数据见 [本批研究入口](results/engineering/bw1000_workloads/trace_lifecycle01/README.md)。当前无自动晋升，后续P4–P8、正式F0–F3、未见维度族和L40保持各自验收。四个既有未跟踪文件摘要保持。


### agent_evidence02 协议冻结与导入修复（2026-11-30）

导入问题在设备试验前处理：新test_evidence_feedback先于实现运行，analysis.evidence_feedback不存在；实现及4项边界测试在7fe4a9b一同提交，没有stub或删除测试，既有agent.feedback/runner.profile API保持。259项全量回归通过，四份原有未跟踪文件及trace_lifecycle01的941份原始证据摘要核验一致。

本阶段协议冻结于代码3c5ea39，位置为 results/engineering/bw1000_workloads/agent_evidence02/protocol.json，运行ID bw1000-agent-evidence02，PCI 0000:9e:00.0。两融合沿T1/128、同一起点和固定9/7可信源码动作；五法各两个种子，独立设备进程，16/32/64读取同一实际轨迹前缀，耗尽记实际9/7次而不虚构差异。F0—F3各两个种子和两次模型动作，先完成矩阵融合最小四组再到归一化；F0仅编译/正确性，F1加完整正常时延，F2原始Profile，F3由同一raw字节派生结构化反馈，绑定同一采集成本。

固定Qwen3.8-Flash-Next、服务版本0.28.1+das.77acaf6.dtk2604、temperature0、思考1024和输出4096，服务活跃权重字节仍未独立认证。未选候选、T32、FFN、别组搜索及独立确认不进入模型。每窗口两次A/A、最多两窗，漂移/IQR≤10%，最小收益max(3%,3×漂移)，两次独立确认及最差退化≤10%后才裁决。现阶段仅登记源码动作，不伪称任意模型补丁生成。新协议不改变此前三批、trace_lifecycle01或P7/L40结论。

首个最小四组配对已落盘：agent_evidence02/first-paired-sample.json，矩阵seed17。F0/F1/F2两动作均可复查，F3首次真实回复finish_reason=length、4096输出tokens，现有完整性门槛拒绝且不重试；该失败进入成功率及模型成本，不当作Profile表示本身的时延结论。其余种子与两题矩阵继续运行；确认入口3d0015a，262项回归通过。

### agent_evidence02阶段收束

20条独立设备轨迹/160尝试，31次真实模型请求（1次4096输出截断，30正确试跑），全部决策后4个新进程/32候选确认。224份观测、8064常规检查及精确舍入均通过，262项最终回归通过。F0不见时延，F2/F3同raw及采集账本已逐请求核验。矩阵单epilogue约1.048—1.053倍属于既有受控源码机制；归一化没有过线新动作，F2/F3直接配对没有稳定增量，不晋升。报告及后续机制：results/engineering/bw1000_workloads/agent_evidence02/README.md。

模型报告575683 tokens；模型请求时长和1778.02秒、设备子进程wall和1500.17秒分别记账，不能相加当GPU或完整批次总时间。活跃服务权重未认证、有限动作不等于任意模型源码生成、T32/FFN不等于未见维度。下一项转显式权重复用/库转换或未见宽度机制，L40后置。

临时汇总/归档脚本使用既有显式项目入口 PYTHONPATH=/srv/shaowenjie-storage/hlk python temp/2026-11-30-bw1000-workloads/<script>.py；遗漏该入口导致的一次runner导入失败和修正保留，未产生设备/模型重跑。正式试验CLI为python -m optimization.*。

本地主包已通过5855个唯一文件路径的SHA-256核验，回执保存于agent_evidence02/local-import-verification.json；本次仅封存同步状态与源码历史，最终metadata同步后由本地总入口verification.json复核。


## open_patch03：开放源码与显式权重复用

从d261b3d接续，运行bw1000-open-patch03。八卡扫描选PCI 0000:bf:00.0，父实现按上批两次确认几何均值最低冻结late256（近邻差异不作显著性声明），新卡重测。协议results/engineering/bw1000_workloads/open_patch03/protocol.json，源18c0f13；容器挂载与准入接口修正见amendment1/2，原失败保留。dynamic每调用FP16可变B，prepared双方共用显式FP32快照与同GEMM/舍入；准备费用、R=1/2/4/8/16/32、版本失效与旧输出生命周期单列。真实模型每条件最多3请求/2已评估补丁，第三槽仅修复；开放before/after源码补丁经CandidateStore和既有无网络容器执行，禁止主机import。全模型决策后两次同PCI独立确认，不晋升、不push，L40后置。当前基线/Profile采集中。


### open_patch03最终裁决与同步

3次真实千问请求、1个开放源码补丁、0个正确模型补丁。dynamic首补丁用T.gemm代替转换+GEMM，但当前compiler拒绝生成的hcu_mmac builtin，未计时；模型收到诊断后advise停止，prepared首请求也advise。四个独立同PCI确认均保留最强有效late256父，不晋升，不把人工准备层当模型成功。

双方相同显式FP32快照、同GEMM和舍入的强基线对照已完整计首次准备约514µs、驻留271581184B（加源407371776B）、单次和R1/2/4/8/16/32端到端。T1/128均R2起稳定回本；R2约1.54/1.41倍，R32约3.15/2.28倍，仅为调用合同收益。原位失效、换权重重准备、旧输出、216项检查和精确舍入通过，267项最终回归通过。

141035 tokens、模型231.61秒、设备子进程wall200.74秒分别记账，非纯GPU或全成本。原四份和现场另两份未跟踪文件保持，旧5857路径无差异。本地主包6136唯一路径已核验；最终metadata封存后见总入口verification.json。源码仅HCU维护，无push；L40后置。报告：results/engineering/bw1000_workloads/open_patch03/README.md。


## matrix_path04：矩阵能力与真实源码补丁

从84564aa接续，源f378d52，运行bw1000-matrix-path04，PCI0000:9e:00.0。源头定位codegen_hcu.cc:3011生成hcu名，而安装BuiltinsAMDGPU.def:271登记amdgcn_mmac名；原件保留，局部T.import_source映射，不改third_party。原名识别失败、AMD MFMA目标特性失败，正确MMAC通过编译/实际ISA/.text闭包/运行与2080对2048累加见证。小形状和T1通过，T128正式随机失败；mixed rocBLAS亦同。能力不等于全域契约正确，更不等于更快。

协议results/engineering/bw1000_workloads/matrix_path04/protocol.json，固定late256、动态FP16 ABI/两次舍入、T1/T128、3真实模型请求上限/2已评估补丁、两次同卡确认。提供同卡父Profile明确T128/dtype/3次及能力范围/失败反例。270项回归通过。仅本批可行性，无同起点隐去能力对照，不做能力信息因果优势声明。L40后置，勿push。


### matrix_path04阶段裁决

原生MMAC通过可观察FP16输入/FP32输出、2080对2048累加见证和运行对象.text/汇编重组闭包。局部名称映射修正T.gemm编译，vendor原件未改；T128随机契约仍失败，mixed库也一样，不以FP32 API或舍入见证放行数值。

3实际千问请求：第1导入别名不符准入，第2超时结果/用量未知，第3原样源码在评价端try导入规范化修复后通过。模型按M1选择已验证mixed库，T128保留late256，epilogue设备码不变。两次确认等权几何1.14949/1.14846，相对固定父过开发线；同mixed库成熟后处理T1约579→554µs、1.045—1.047倍。更强合法FP16输出T1参照本轮复核约136.39µs，远快模型555µs，因此不晋升，不称最佳实现。

271项最终回归通过。已知模型tokens下界60751，另1请求用量未知；不填零或称完整总成本。无隐去能力的同起点对照，仅本批可行性。六份既有未跟踪文件保持，第三方仓库不改，旧6138路径哈希无差异。证据results/engineering/bw1000_workloads/matrix_path04/README.md；L40后置，勿push。

本批matrix_path04原始数据已通过本地6570唯一路径SHA-256校验，回执保存local-import-verification.json；本次仅封存同步状态、源码历史和最终元数据，最终计数见本地总入口verification.json。六份现场文件与third_party原件保持，无push。


## precision_dispatch05：T128精度定位与动态权重强父

协议：results/engineering/bw1000_workloads/precision_dispatch05/protocol.json；父6d2fed1。K3584/N18944，T1/128，种子17/29/2026，不改正式参考或0.001/0.002容差。六份未跟踪文件保留。PCI0000:bf:00.0，八卡五次采样；0模型调用。原生MMAC仅暴露FP32产品的同布局诊断，精确dyadic点积作独立见证；splitK2/4和guard64有界检验，不通过则回退。已完成分段诊断、正确性筛选和两次独立确认、本地原始包6812路径核验；不push，L40后置。


### precision_dispatch05收束

precision_dispatch05已完成：T128三种子全尺寸复现P/C舍入边界差异及D/Y放大，原生分段与融合逐位一致；不改参考/容差。splitK2/4拒绝，guard64正确但更慢。动态强父T1合法快库、T128late256；两次新进程同PCI完整确认，T1约135—136µs、T128891—892µs，直接快库无新增收益，非模型贡献。276回归，0模型请求，原Halfnextafter接口失败经e877c82修复保留。六原文件/历史证据保持，不push/L40后置。

- [x] 冻结协议、分段数值见证与首个全尺寸复现
- [x] 纠偏失败/成本与合法强父，2独立进程确认
- [x] 276单测及六原文件/原始证据哈希
- [x] precision_dispatch05本地归档和实施记录同步（local-import-verification.json；最终计数见本地verification.json）

precision_dispatch05本地原始包6812唯一路径SHA-256零差异；原始导入回执及最终源码封存元数据保留，最终计数见本地总入口verification.json。六原文件、third_party原件保持；无push。


## unseen_dispatch06：P6独立未见投影族

从e09ab6c接续；协议bw1000-unseen-dispatch06-P6，预测先于标签冻结。官方Qwen2.5-0.5B K896/N4864与1.5B K1536/N8960，T1/7/128；配置仅支持尺寸，不冒称真实模型合同。公开19079份JSON未找到目标投影，大HIP轨迹绑定原7B上下文，P7/sealed/holdout不读。只用7B T1/128开发表，三候选、七规则（近邻/加权按全开发正确资格、另列局部近邻风险）。PCI0000:9e:00.0，八卡五次扫描；两次同卡独立确认，0模型请求。运行入口optimization.unseen_dispatch_study；全部转换、分配、分发与末端同步计完整调用。已完成全池检查/计时、单次返看、两次独立确认及本地原始包核验。


### unseen_dispatch06收束

unseen_dispatch06完成：两官方新宽度族×T1/7/128预测先于标签冻结；三候选七规则，同PCI两次独立确认。nearest/weighted预先等价，6/6正确但约慢52%/最差175%；局部nearest_domain6/6正确，oracle等权慢1.7—1.8%、最差7.5—7.9%，两次过10%保持线；fixed_half4/6，真实异常回退0，标签事后救回不算运行。首个性能误选采集4核/8核及分配反例；数值C/D边界返看。282回归，0模型请求，六原文件和6814旧路径保持，不push/晋升/L40。相对original中位数比非直接配对，不作次级收益晋升。

- [x] 官方配置/历史与开发来源、协议/预测先冻结
- [x] 全池完整正确性、真实回退边界、2独立确认
- [x] 单次首个性能误选采集、数值返看、成本与282回归
- [x] unseen_dispatch06本地证据与实施记录同步（local-import-verification.json；最终计数见本地verification.json）

unseen_dispatch06本地原始包7011唯一路径SHA-256零差异；原始导入回执及最终源码封存元数据保留，最终计数见本地总入口verification.json。六原文件、third_party原件保持；无push。


## dispatch_direct07：P6直接部署对照与第三族

从9d8678b接续，冻结nearest_domain/original两臂及原7B开发表。前六点标为已见直接确认，官方Qwen2.5-3B K2048/N11008×T1/7/128作为独立外推，预测先于标签；19164公开JSON无目标投影，P7不读。PCI0000:bf:00.0八卡五次择卡，两个新进程反转形状顺序、每点正反向直接配对。按每族3点独立覆盖/直接增益/最差/池oracle保持裁决，不合并九点掩盖失败。286单测，0模型调用，不默认晋升、不push，L40后置；既有暂存保留，不再尝试删除。


### dispatch_direct07收束

dispatch_direct07完成：六点已见直接确认+3B独立外推；原7B表/nearest_domain/original不改，两个新进程反转形状顺序、每点正反向直接配对。0.5B两次1.14637/1.13911、1.5B1.95970/1.95727、3B2.22268/2.22019，逐族全覆盖/同窗增益/最差/池oracle门槛均过；0.5BT1约7.5%退化保留。仅支持列出签名开发部署，默认未改、不正式晋升；无九点混合结论。286回归，0模型请求，六原文件/7013旧路径保持；暂存保留、不push，P7/L40后置。

- [x] 3B配置/未见性与预测先冻结，六旧点单列
- [x] 两新进程正反直接配对、逐族覆盖与门槛
- [x] 全池失败/成本/286回归/原文件与历史哈希
- [x] dispatch_direct07本地证据与实施记录同步（原始包7184路径核验，最终计数见本地verification.json）

dispatch_direct07本地原始包7184路径SHA-256零差异；本次封存源码历史与同步元数据，最终计数见本地总入口verification.json。原selector/default代码不改；六原文件保持，暂存保留，无push。

dispatch_direct07封存核验发现后续计划引用归档补全前的preservation-verification哈希；保留原计划/metadata-amendment1，修正归档生成顺序及封存前依赖断言。原协议/预测/实测全不改，无设备或模型重跑。最终封存和计数以本地verification.json为准。


## generation_reliability08：生成体系稳定性开发结果

已完成原P2回执根因审计、正常agent.generation/generation_flow改进和真实BW1000重复验证。最终固定thinking=true、python_module/complete_module_v3、4096思考/16384总输出、900秒；ReduceSum/MatMul各3起点，另六题各2，共18，首发完整通过12/18、三次内15/18，27真实调用。ReduceSum2/3、MatMul2/3、融合矩阵1/2；其余五题各2/2。仍有布局/API、数值和最终通道继续推敲/截断，不能称稳定全过。所有原精度合同/舍入/生命周期/额外811、991及隔离保持，无人工改模型源码或参考库回退成功。

v1/v2/v3失败与早停单列保留；最终回到既有思考开启纯源码，不再叠格式。所有版本61实际请求，tokens已知下界509100，4次用量未知；未发起点零调用。正常generation_check_only=false，实验显式true；project自动确保完整评测再交优化。complete-evaluation无新模型调用且幂等，8形状时延/下游分析/optimization.prepare实测通过。298回归；六原文件和third_party原件、12优化配置保持。

当前报告results/engineering/p2/generation_reliability08/README.md，协议fallback-protocol.json，逐次trial-results/attempt-results、源码实现diff、数值失败、真实发射和总成本在同包；导出manifest与本地verification.json记录闭合/导入核验，旧P2 manifest/source.bundle保持历史身份。开发worker源e4ae9c1，源码仍仅HCU维护；未push，P7/L40后置，既有及本轮暂存全部保留。服务权重字节未独立认证，无旧新因果或跨硬件稳定性结论。

- [x] 原始回执/配置与示例来源审计、通道及编译根因
- [x] 通用完整性/类型化修复/源码余量及真实18独立起点
- [x] 298回归、正常完整评测与优化准备交接、原文件哈希
- 归档及后续依据：同包manifest/verification/next-stage-plan；优先输出遵约与剩余三题，不追加本批模型调用。


## generation_planning09：规划因素配对开发结果

接续7d2492b，冻结源83bc203，三题ReduceSum/MatMul/MatMulBiasSiLU×seed521/547，两臂从零、3AB/3BA。A直接源码+至多2修复，B短计划+源码+至多1修复，每条≤3、总上限36；实发24请求。两臂同thinking=true/4096、16384总输出、temperature0.2、900秒、纯源码与targeted_v1共同API/数值反馈，最多2客户端请求/设备串行，PCI0000:9e:00.0。

A首份源码3/6、累计请求1/2/3通过3/5/5，8调用；B首份源码2/6、累计0/2/4，16调用（含6规划）。A最终5/6、B4/6，不晋升规划、不改日常direct/思考开启/完整评测默认。A已报tokens下界69861且1次用量未知，B162526（规划26420），不能据下界当完整费用。融合521局部B首份源码过而A先截断，但两者请求2均过，不改整体裁决。

通用API小探针验证Buffer与标量dst/33元素布局、sblock_attr/import_source作用域；旧D04/D08失败隔离回放首实际超差点，区分max_abs点，参考P/C/D/Y与位及独立FP64点积保存，候选中间量unknown。实际B融合547的3条数值违规点进入真实修复请求，修复仍截断；特定API分支本批0触发，不声称模型修复增益。所有原8形状/舍入/动态输入输出及额外877/997通过才算成功，无人工改源码/预置或参考回退。

309回归，38旧上下文可恢复，恢复保留绑定文档快照但继续校验任务/参考/ABI/配置；原拒绝与修复测试保留。B正确产物8形状完整时延、下游分析/优化准备和幂等实测通过，0新增模型调用。报告results/engineering/p2/generation_planning09/README.md，协议protocol.json，首配对first-pair.json、实际诊断first-live-numeric-feedback.json、逐试次/成本/decision/manifest均在同包。六现场文件/third_party/12优化配置、08的2173数据文件保持；本地核验见verification.json。源码仅HCU，所有暂存/原始证据保留，不push，P7/L40后置；权重字节未认证，小样本不作全域/跨硬件结论。


## generation_channel10：思考开启的源码正文约束

接续cb55fad，现役qwen3 parser/模板与2个单列模型探针已核：guided regex只约束最终正文import torch换行，思考646tokens保留、严格stop/AST/末端标记有效。13字节为协议强制但模型实际发出，客户端补写0字节。85旧回执结构审计不复述推理正文，成功/失败63回放检查和321回归通过。三题×新seed617/643×A直接/Bguided，12起点、每条≤3/总36，含探针≤38，3AB/3BA；同提示/思考/修复/纯源码/八形状与额外1117/1151，日常默认和旧恢复不变。协议results/engineering/p2/generation_channel10/protocol.json；保留默认门槛先登记，P7/L40后置，不push，原始和暂存全保留。


### generation_channel10收束

已完成三题各2新种子的A直接/B guided-prefix配对：A首完整5/6、首正确3/6、三请求4/6（11调用）；B对应5/6、3/6、5/6（10调用）。主批21/36，机制探针2，总23/38；两臂同thinking=true，主批21回执均有思考字段/正tokens。A两次length、B零次，但B ReduceSum643三次stop缺标记而失败，逐题覆盖与首完整/首正确增量门槛未过，保留日常direct/思考开启/纯源码/完整评测默认。

补充离线审计只读原字节：3次缺标记均过AST、唯一同步build及现有静态源码检查，仅发现交付标记问题；编译/数值/生命周期仍未知，未执行、未计通过，原评分/预算不变。另2个length正文存在原字节语法问题，不能用缺标记推断数值错误。4编译阶段/3数值失败保留，未人工改模型源码。321回归、50旧上下文恢复、两配置各8形状完整时延与下游优化交接/幂等通过，0额外模型调用。六现场/third_party及08的2173、09的1098证据文件哈希不变。

协议、首配对、逐次成本、离线审计、默认裁决与源码闭包见results/engineering/p2/generation_channel10/README.md；冻结源码490efff，归档提交见source-seal.json。每题两种子、服务权重字节未认证，仅作开发结果。源码只HCU维护、原始/暂存全保留，不push，P7/L40后置。


## generation_counterexample11：附录J独立源码交付

从c74a23e接续：新显式正常配置configs/source_generation_contract.json（thinking=true、纯完整源码），首发/修复不读取或发送完整算子示例；旧默认及92旧上下文可按冻结字节恢复。反例和父哈希唯一应用的定点修复进入agent.generation正常引擎；所有候选重建完整源码，原合同/舍入/额外输入/动态输入输出与生命周期、真实设备对象必须通过。独立交付另核对本次真实模型回执/源码谱系，registered/replay只可作诊断或基线，不能计独立生成。正确性交付不要求计时，完整时延可用complete-evaluation随后补给优化消费者。

同PCI0000:9e:00.0八卡五采样。原ReduceSum256/257 one-hot重读/漏读已实机复现；旧3份缺标记原文2份新规则数值/生命周期过、1份编译失败，原评分不改，零新增模型成功计数。先导三难题×4新seed、共用真实首回复，A整模块/B定点后完整重验，逐臂至多3逻辑请求，物理首回复只计1；12首发+48修复≤60物理请求。缺项再用本批新的正常入口、每契约至多3独立起点/每起点3次、交付阶段全局48次，整批上限108；未知/失败计费，预算或明确外部阻塞停止，无预置/手写目标内核、无性能门槛。若修复相当或有效配对不足，保留rewrite。

协议results/engineering/p2/generation_counterexample11/protocol.json，首个实机见证diagnostics/original-reduction/visible/report.json，接口说明docs/generation_contract.md；源码只HCU维护，本地同步证据，保留六现场和全部原始/暂存，不push，P7/L40后置。


### generation_counterexample11收束：附录J正确源码

已交付八契约各一份本批真实千问源码及独立绑定回执，实际GPU对象和原始Python/JIT callable均通过，速度不作门槛。冻结先导三难题各4新seed、共享首回复，A9/12、B11/12；4有效失败配对可见修复A1/B3、修复调用8/6，显式新配置保留localized_v1。41个冻结请求和原评分封存不变。封存前合法近常量D06揭露LayerNorm初稿的矩消去误差，正常recheck撤销交付资格；仅用该试次第二个真实请求的唯一模型补丁改为中心化方差，全部原合同、额外输入、边界及生命周期重验通过，未用第三次额度。最终42/108请求、443992已报tokens、0未知、4length；17独立首发原门槛9正确，边界复核后8正确，不能把八份覆盖说成每次生成稳定。

正常独立入口：python -m agent.generation start --task reduce_sum_v1 --config configs/source_generation_contract.json。新配置思考开启、无完整核示例、正确性先交付；require_delivery核验真实模型谱系、候选/包/PCI及唯一完整(shape,seed)和显式边界集合。registered/replay不计独立生成。普通时延可用complete-evaluation补，原project优化消费者仍须完整评测；旧配置文件、显式历史复现及旧prepared保持。recheck不确定时不自动发模型修复。349回归、旧上下文/原证据与六现场文件保持；源码只HCU维护，所有暂存保留、不push，P7/L40后置。协议、全部失败/成本、当前可编辑源码和后续见results/engineering/p2/generation_counterexample11/README.md及next-stage-plan.json。


公开入口补正：八题新增model的裸start/prepare及项目generate(mode=model)无config时，现路由既有source_generation_contract.json；旧文件不改字节，旧prepared/显式旧config/replay/registered保持。日常有界命令为python -m agent.generation run --task reduce_sum_v1 --budget 3，--budget 1显式单次，未知结果不重发；prepare不请求模型。该调整仅用离线准备/分派、124旧上下文与8已有回执验证，不新增模型/设备试验；当前统计note按source/point_patch实际轨迹记录。

对已通过契约检查的生成运行，绑定其评测物理卡后执行 `python -m agent.generation verify-source <run_id>`。该入口逐形状调用原始源码，按设备包评测使用的输入摘要核对数值与输出生命周期，报告写入 `reports/source-verifications/<run_id>/`。

新的契约源码生成任务会在签发正确性回执前逐形状直接执行原始 callable。回执中的 direct_source 字段可定位源码、设备包和实机日志；旧版独立模型运行通过 deliver 重新导出时自动补验证。

共享 vLLM 服务可先执行 `python -m agent.generation prepare --task <task>`，再在选定的 BW1000 上执行 `python -m agent.generation verified-run <run_id> --budget 3`。退出码 75 表示此次派发暂缓，可用同一 run_id 继续。成功回执 `verified-shapes.json` 绑定模型源码、开发检查与独立工程形状。通过这个入口运行后，deliver 和完整评测均复核工程形状回执。

在工程环境运行 `python -m optimization.operator_release show` 查看八题的数值契约、候选与分派依据，运行 `python -m optimization.operator_release verify` 逐文件校验源码、设备包、技能、测试协议和实测回执。BF16 的四条片段路径及真实权重整模型请求见 `results/engineering/operator_skills/release01/result.json`。

宽投影后续开发起点可用 `python -m agent.source_campaign show matmul04-confirmed-wide-lds` 查看。父版、库对照及独立回退复核在 `results/engineering/operator_skills/matmul04/result.json`。首稿重复退化的检索入口为 `python -m agent.source_recurrence --help`。传入冻结清单、已封存的 campaign 汇总、同一父版评估、目标形状编号与 PCI，使用 `--format focus` 可生成供 source_campaign 的 `--focus` 使用的观测；默认 JSON 保留逐次来源及未计时试次。实测接入见 `results/engineering/operator_skills/layernorm05/trial.py`。


## 算子优化模块部署入口

在 /srv/shaowenjie-storage/hlk 中激活 env/activate.sh 后运行以下入口。形状按清单轴序填写，矩阵乘任务采用 M×N×K。

```bash
PYTHONPATH=. python -m agent.release_targets
PYTHONPATH=. python -m agent.engineering_campaign start my-rmsnorm --task rmsnorm_v1 --shape 2053x256
PYTHONPATH=. python -m agent.engineering_campaign resume my-rmsnorm
PYTHONPATH=. python -m optimization.operator_release verify
```

八题 16 个工程形状均已绑定可编辑父版、数值契约、补充形状记录、同卡工程评测及发布后端。默认每条任务最多两次模型请求、两份补丁、一次 Profile、八次配对和 1800 秒墙钟。入口独立枚举物理设备，按绑定 PCI 保存八卡准入，使用共享模型服务锁。任务恢复沿用原始请求和预算，未知回复保留计费并停止。

当前部署版本 depth15 的逐题验收、成本及工程增量在 results/engineering/operator_skills/depth15/result.json，逐形状入口在同目录 targets.json。FP32 Add+ReLU 两形状相对上一发布调用为 1.560–1.566× 和 1.486–1.499×，FP32 ReduceSum 两形状为 1.513–1.529× 和 1.110–1.117×，均经三个独立进程和同卡自对照确认。它们来自已登记源码的工程选择。本轮 Softmax、LayerNorm 和 RMSNorm 模型提案的可确认新增收益为零。

MatMul+Bias+SiLU 的 128×2048×512 恢复已有正确源码。FP16 库组合在合法输入更新后出现 C/D 舍入传播反例，源码在新输入中通过完整张量检查。该反例已加入工程补充检查。RMSNorm 新几何跑通首稿评分及独立重放，第二次请求耗尽剩余墙钟预算而结果未知，保留父版。

本模块工程验收覆盖 178 项完整契约检查、16 个正常入口、16 个跨流及输出生命周期检查。P7 的正式数值版本、封存集合及五基础至少三项完整集合几何平均 1.2 倍验收仍待执行。P8 的 L40、第三方交叉复现和论文证据映射沿用长期计划。正式生成与优化交接由指导对话在两模块验收后协调。

## K.7 生成模块部署与验收（2026-12-04）

当前入口为 [generation_release/summary.json](results/engineering/p2/generation_release/summary.json)。其中逐题八项清单包含输入契约、轴序/精度/连续布局、开发与模型尺寸形状、配置、样本分母、原始候选/导出 SHA-256、编译数值、直接调用/生命周期和独立形状/源码重建证据。原始源码导出位于 results/engineering/p2/generation_release/sources/<task>/generated.py，模型原字节不改写；只有通过全部门槛的候选才可导出。

| 题目 | 首稿完整独立通过 | 三次请求内独立交付 | 证据范围 |
|---|---:|---:|---|
| Add+ReLU | 3/4 | 4/4 | 历史 K.7，当前版本复核 |
| ReduceSum | 2/4 | 3/4 | 历史 K.7，当前版本复核 |
| Softmax | 1/4 | 3/4 | 历史 K.7，当前版本复核 |
| RMSNorm | 2/4 | 3/4 | 历史 K.7，当前版本复核 |
| LayerNorm | 1/4 | 4/4 | 历史 K.7，当前版本复核 |
| MatMul | 4/4 | 4/4 | 历史 K.7，当前版本复核 |
| MatMul+Bias+SiLU | 4/4 | 4/4 | 本轮固定配置 |
| Residual+RMSNorm | 1/4 | 4/4 | 历史 K.7，当前版本复核 |

七题沿用其冻结结果，首稿合计 14/28，预算内 25/28；不与新 OP07 混成统一版本成功率。SwiGLU 扩展样例 1/1，单列。OP07 最终四种子 46403/46427/46451/46477 使用同一 source_generation_projection_flexible.json，每起点最多三次请求，共 4 次、40460 已报 tokens。19 项开发、额外输入/边界、原始 callable 与生命周期、四个公开长 K/尾列案例、21 项工程和 14 个宽度检查均按候选绑定核验。宽度集合在前几组开发前冻结，后续版本复用验证，不能宣称每版都有全新未见宽度。

本阶段各版本共 32 次模型调用、409081 已报 tokens。更早两组完整四种子及格式 v1/v2 中断版本分别保存在同一索引，另有 9 个未派发起点为零调用。v1/v2 的逐行约束过严，曾损坏合法表达式；此工程缺陷及修正前成本保留。最终 v3 只限制整份源码 ASCII 字节数，不限制行长和语句前缀，AST/接口/隔离编译/数值门槛继续执行。条件上界重绑定的前置检查只覆盖已证实的相邻结构。

日常先执行 python -m agent.generation prepare --task <task>，再用 python -m runner.device_pool --record results/source_generation/<run_id>/card.json -- python -m agent.generation verified-run <run_id> --budget 3 扫描八卡、记录多次负载并绑定物理 PCI。退出 75 时保留同一运行与预算，恢复仍须核对原 PCI，不重复未知请求。成功后在该运行的 PCI 绑定环境中执行 python -m agent.generation deliver <run_id>。已有冻结运行始终使用原配置；不要编辑 CandidateStore 内的冻结源码。导出的复制件可供后续优化。每题日常配置与当前验证证据均见索引。

这是受控形状与有限种子的生成工程验收，不能保证任意输入或每次生成都正确。生产调用频率、跨服务权重认证和更广的形状可靠性仍有边界；性能提升不属于本模块本轮门槛。正式跨模块交接由指导对话协调，本轮未调用优化消费者。
<!-- generation-release-end -->

## 2026-12-20 连续优化循环与原生后端实测

本轮继续在隔离 overlay `/home/ubuntu/tmp/diverse-g0-v1-server-test-20261219/runner-project-round3-allops/` 使用 runtime index 5、PCI `0000:b8:00.0`，未覆盖正式服务器工作树。新增并验证了可选原生后端。

- 融合 MatMul 使用 rocBLAS FP16 输入/输出、FP32 累加，随后在同一 stream 执行 HIP Bias+SiLU epilogue。两次十形状实测均正确，几何平均约 `3.69x`，10/10 形状达到 `1.5x`。
- SiLU 使用 HIP 原生逐元素 kernel，两次十形状实测均正确，几何平均约 `1.94–1.97x`，10/10 达标。
- Add+ReLU 与 SwiGLU 使用 HIP 原生逐元素 kernel。实测分别为约 `2.42x` 与 `2.58x` 几何平均，均为 10/10 达标。
- 普通 MatMul 使用可选 rocBLAS 大中形状路径和小矩阵原生路径。最新全量窗口为 9/10 达标，唯一剩余为 M03 `256×512×256`，约 `1.44–1.46x`，三次复测未跨过门槛。
- Softmax 已接入可选 HIP 后端 `scripts/softmax_fp16_library.cpp`。按同卡测量结果，M01、M02、M03、M04、L01、L02、L04 使用原生分派，S01、S02 和 L03 保留 TileLang 回退。独立完整窗口为 8/10 达标，S01/S02 受短行启动下限限制。
- ReduceSum 的原生 HIP 方案仍不作为默认路径。它在完整正确性检查中暴露过长行舍入问题，当前稳定复测为 2/10 达标。分组 TileLang 候选在单窗口达到 4/10，但两次复测的 L02/L04 在 `1.5x` 附近跨窗波动，未晋升。

启用库的 worker 环境变量还包括 `HLK_SOFTMAX_FP16_LIBRARY`。新增分派后的全量开发窗口为 91/100，独立确认重点窗口为 Softmax 8/10、ReduceSum 2/10、普通 MatMul 9/10。所有结果仍是 `development_only`，整体没有达到 100/100，因此没有申请正式 P7 冻结。原始报告保存在任务 scratch 目录和服务器 overlay 的 `reports/evaluations/` 下。

## 2026-12-20 连续优化第三轮结果

本轮在隔离 overlay `/home/ubuntu/tmp/diverse-g0-v1-server-test-20261219/runner-project-round3-allops/` 继续使用 runtime index 5、PCI `0000:b8:00.0`，未覆盖正式服务器工作树。Softmax、MatMul 和 Add+ReLU 的原生路径经过同卡独立确认，最新 10 算子、100 形状完整窗口为 `97/100` 达标，所有候选均编译和正确性通过。

- Softmax 合并库原生分派覆盖 S01、S02、M01、M02、M03、M04、L01、L02、L04，L03 保留 TileLang 回退。两次独立窗口均 10/10，几何平均约 2.24×。
- 普通 MatMul 将 M03 `256×512×256` 显式纳入 FP32 累加 rocBLAS 路径。两次独立窗口均 10/10，M03 约 2.22–2.26×。FP16 累加试验没有进入维护路径。
- Add+ReLU 显式绑定 `HLK_ELEMENTWISE_LIBRARY` 后 10/10，几何平均约 3.30×。完整窗口中 SiLU、SwiGLU、RMSNorm、LayerNorm、Residual+RMSNorm、MatMul+Bias+SiLU 也均为 10/10。
- ReduceSum 仍是唯一未达标算子，L02、L03、L04 在最新完整窗口约 0.993×、1.035×、0.758×。多种长行归约树的同卡复测已证明收益不稳定，部分路线还违反数值合同。当前不改变容差、不改变计时分母，也不把单窗口结果晋升为正式性能证据。

最新报告仍为开发证据，所有 `formal_performance_eligible=false`。项目暂不申请 P7/P8 冻结。下一步应围绕 ReduceSum 长行建立可达上限和停止规则审计，之后再决定是否冻结 97/100 的开发版本或继续寻找有独立证据的设备专用归约实现。
## 2026-12-20 库绑定开发冻结候选

在隔离 overlay `/home/ubuntu/tmp/diverse-g0-v1-server-test-20261219/runner-project-round3-allops/` 使用运行时 index 5、PCI `0000:b8:00.0`，显式绑定 `elementwise_reduce_fp16.so`、`mixed_gemm_fp16.so`、`mixed_gemm_fused_fp16.so` 和 `small_matmul_fp16.so` 后完成三次独立全量窗口。每次包含 10 个算子和 100 个登记形状，均为 100/100 编译通过、100/100 正确性通过、100/100 wall speedup 严格大于 1.5×。

- 窗口 1 汇总目录为 `experiments/full-window-bound-1/`，最低 wall speedup 为 ReduceSum L02 `1.527480×`。
- 窗口 2 汇总目录为 `experiments/full-window-bound-2/`，最低 wall speedup 为 ReduceSum L02 `1.523530×`。
- 窗口 3 通过仓库入口 `scripts/run_full_window_bound.sh` 执行，汇总目录为 `experiments/full-window-bound-3/`，最低 wall speedup 为 ReduceSum L02 `1.512792×`。
- 三轮所有任务报告的源码哈希一致，均绑定 `0000:b8:00.0`。源码和设备库 SHA-256 已写入 `final-preflight/development-freeze-preflight.json`。
- 该结果是开发冻结候选。报告仍处于 `formal_performance_eligible=false`，因为当前环境没有官方隔离发布镜像和正式发布入口。未绑定后端库的窗口不纳入本候选。
