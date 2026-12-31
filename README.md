# BW1000 毕业设计 · HIP-Forge

研究对象是从算子契约生成可验证的原生 HIP 源码，再由 Agent 根据正确性、完整调用计时和硬件反馈迭代优化。当前以 **v7(v2)** 为对照，开发阶段仅使用 Qwen3.8-Flash-Next。

## 从这里接手

- [实施方案](tasks/plan.md#hip-forge-qwen-v7v2) 和 [任务清单](tasks/todo.md#hip-forge-qwen-v7v2) 记录当前阶段、验收条件和未完成项。
- [交接记录](.agents/memory/codex-handoff.md)、[工程约定](AGENTS.md) 和 [协作说明](docs/仓库协作说明.md) 说明工作树、部署和证据边界。
- 新开发使用 [feature/hip-forge-qwen-v7v2](https://github.com/computerslearner/bw1000-operator-agent/tree/feature/hip-forge-qwen-v7v2)。在工作树中先核对 `git status --short --branch` 和 `git worktree list`。其他分支可能保留不同的控制器与未合并修改。
- [Q01 单题复测](tasks/plan.md#hip-forge-rmsnorm-card)已通过，[Q02 十题安全源码](tasks/plan.md#hip-forge-q02-safe)在 BW1000 上各通过两次全量验证。后续各阶段以[验收清单](tasks/todo.md#hip-forge-qwen-v7v2)和[实测索引](流程/实施证据/README.md#hip-forge-qwen-acceptance)为准。

## 主线代码与证据

| 工作 | 维护入口 |
|---|---|
| 模型调用、生成与迭代 | [当前入口](scripts/hip_forge.py) · [自主生成](agent/hip_forge_generation.py) · [决策与优化](agent/hip_forge_search.py) · [v7 主入口](agent/hip_skeleton_agent.py) |
| 安全基线 B | [十题通用 HIP](optimization/hip_safe_baseline.py) · [单题封装与验收](scripts/hip_safe_baseline.py) · [离线测试](tests/test_hip_safe_baseline.py) |
| 任务契约与主集 | [任务注册](runner/task_registry.py) · [十题形状](configs/thesis_dev_v2_shapes.json) · [分组先验](configs/hip_multishape_regimes_v1.json) |
| 开发配对 | [预登记口径](tasks/plan.md#hip-forge-q07-locked) · [批跑约束](agent/hip_forge_protocol.py) · [资源上限](configs/hip_forge_q07.json) · [三模式 PMC](optimization/hip_forge_profile.py) |
| 角色、权限与机制 | [角色交接](agent/hip_forge_roles.py) · [动作权限](agent/hip_forge_actions.py) · [选择与预算](agent/hip_forge_schedule.py) · [固定计划](agent/hip_forge_arms.py) · [实际改写与撤销](analysis/hip_forge_mechanism.py) |
| 机制与源码验证 | [原生 HIP 实现](optimization/hip_gfx936_library.py) · [静态预检](optimization/hip_v7_preflight.py) · [编译](optimization/hip_compiler.py) |
| 逐形状保护 | [五窗口计时](optimization/hip_forge_gates.py) · [几何分派](optimization/hip_geometry_routing.py) · [组合晋升](agent/hip_forge_promotion.py) |
| 分派与评测 | [多形状组合](optimization/hip_multishape.py) · [设备选择](optimization/hip_live_runner.py) · [正确性与计时](runner/evaluate.py) |
| 配对复核 | [初版与计时](analysis/hip_forge_evidence.py) · [轨迹重建](analysis/hip_forge_search_audit.py) · [反馈回放](analysis/hip_forge_feedback_replay.py) · [跨臂汇总](analysis/hip_forge_panel.py) |
| 历史结果复核 | [独立审计](analysis/hip_skeleton_audit.py) · [实验汇总](analysis/hip_thesis_summary.py) · [证据索引](流程/实施证据/README.md) |
| 长期设计 | [v6 工程说明](流程/md/pro/韩灵康_BW1000毕业设计完整工程_v6/韩灵康_BW1000毕业设计完整工程_v6/README_完整工程说明_v6.md) · [多形状 HIP 设计](docs/BW1000多形状HIP源码Agent优化系统设计方案.md) · [实施记录](流程/md/韩灵康_BW1000毕业设计_实施记录.md) |

v7(v2) 的 Qwen 历史复算覆盖 10 题、100 个形状和 86 轮。完整调用相对 PyTorch 的几何平均为 3.7070×，90 个形状达到 1.5×。[冻结源码的同卡复测](tasks/plan.md#hip-forge-q07-same-card)为 3.7298×、90/100。两次统计对应不同测量窗口。[早期 v7 的开发评测](流程/实施证据/hip_v7_core_slots_20261226/README.md) 使用另一批记录，结果分开统计。历史复算不能替代新代码在 BW1000 的验证。

## 离线检查

从开发分支根目录执行。使用已具备 PyTorch、pytest 和工程依赖的 Python 环境。部分兼容回归需要校验通过的历史 G0 归档，见 [协作说明](docs/仓库协作说明.md#软件验证与适用环境)。

```powershell
$hipTests = Get-ChildItem tests -Filter 'test_hip_*.py' -File | Select-Object -ExpandProperty FullName
python -B -m pytest -p no:cacheprovider -q tests/test_workspace_boundary.py tests/test_device_pool.py tests/test_prepared_launch.py tests/test_prepared_source.py tests/test_shape_registry_v2.py tests/test_task_registry.py @hipTests
```

默认测试发现限定在 `tests/`。实验材料、文档附带代码、历史快照和临时工作目录不参与自动收集。硬件、模型调用和完整 Linux 验证按任务清单单独执行。

## 工程边界

维护源码位于仓库根目录的工程模块。环境按 [env](env/activate.README.md) 重建，运行结果、模型、私密配置、原始输入和第三方安装依赖按原归属保管。研究文献和设计依据在 `方向/`、`流程/`。历史包装入口已移除，FP32 Add+ReLU 的原检查可在对应设备环境使用 `python -m runner.evaluate --task add_relu_fp32_v1 --check-only`。

[清理前的工程说明与历次部署记录](https://github.com/computerslearner/bw1000-operator-agent/blob/15eb44181cf70f21d1ade033d5aefcc12003f401/README.md) 也可在本地通过 `git show 15eb441:README.md` 查阅。各历史版本的命令和结论以对应提交、配置和实测回执为准。
