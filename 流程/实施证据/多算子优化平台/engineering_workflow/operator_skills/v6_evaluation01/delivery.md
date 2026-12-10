# BW1000 冻结版本的运行与恢复

本轮版本为 `bw1000-project-blind01`。精确八题候选、manifest、源码文件摘要见 `submission.json`，项目判定见 `result.json`，逐项范围见 `acceptance-matrix.json`。共享生产发布指针沿用原版；本包不替换其他对话维护的发布文件。

本轮助手工程新进程已完成的证据，与未参与开发人员的复现分列：

| 项目 | 本轮已完成、可直接核验的记录 | 独立人员的新观测入口 |
|---|---|---|
| 首题 FP16 Add+ReLU | `entry-proof/add_relu_fp16_v1/0..2/result.json`，三个普通新进程；正常重建、prepared与SDK均验对 | `python results/engineering/operator_skills/v6_evaluation01/reproduce.py first --name REVIEWER_ID` |
| 代表融合 Residual+RMSNorm | `entry-proof/residual_rmsnorm_v1/0..2/result.json`；E2三结构与独立确认另有原件 | `python results/engineering/operator_skills/v6_evaluation01/reproduce.py fusion --name REVIEWER_ID` |
| 32预算新观测 | `runs/reproduce32-fresh01-matmul_bias_silu_v1/published/result.json`，32次真实提交；非旧数据重算 | `python results/engineering/operator_skills/v6_evaluation01/reproduce.py search32 --name REVIEWER_ID` |
| 固定FFN四路径 | `runs/E6-48x80x112-0..2/published/result.json` 与 `runs/E6-91x157x193-0..2/published/result.json`，两个公开几何各三个新进程 | `python results/engineering/operator_skills/v6_evaluation01/reproduce.py fragment --name REVIEWER_ID` |
| 匿名数据重算M2 | `opaque-evaluation-cases.csv`、`anonymous-evaluation-receipt.json`、`anonymous-m2-recomputed.json` | 本地标准Python执行 `python recompute_m2.py --directory 当前成果目录` |

上述 `0..2` 表示三个分别保存的目录，不是命令中的路径缩写。`REVIEWER_ID` 使用新的观测名；同名恢复复用原件，不增加独立样本。新的 `reproduce.py` 只封装已实测的公开入口并通过CPU路径测试、命令解析；本轮没有再次执行其GPU动作来重复现有实验。实际独立人员尚未运行，须由执行者补充身份、命令、环境、回执和结论，不能用助手已完成的工程进程代签。

匿名CSV保留每个最终点的参考/候选完整调用中位耗时、速度比、校准状态、主/复查窗口、重复编号、唯一执行名、原PID/时间、输入摘要、请求/结果/提交摘要；不包含隐藏几何、种子或真值。`container_pid`可能在不同容器重复，独立进程身份须结合执行名和请求/结果摘要判断。`recompute_m2.py`只用标准库，重新相除双方中位耗时、检查每进程八点完整性、计算GM及窗口资格，不读取隐藏样本、不运行GPU或模型。

日常主路径是 `optimization.prepared_source.build` → `optimization.prepared_source.prepare` → 返回的完整调用。原始源码先在隔离编译器重建为设备包，普通新进程验证源候选与包的身份后绑定固定输入缓冲。热调用正常创建输出、工作区并执行全部发射。只更新原缓冲中的值可以复用；换缓冲、形状、dtype 或布局必须重新准备。

下面的公开 RMSNorm 示例使用开发几何，不访问评价数据。先进入 `/srv/shaowenjie-storage/hlk`，执行 `source env/activate.sh` 并设置 `export PYTHONPATH=.`，然后运行：

```python
import os
import sys
from pathlib import Path

root = Path('/srv/shaowenjie-storage/hlk')
scripts = root / 'results/engineering/operator_skills/v6_evaluation01'
sys.path.insert(0, str(scripts))
from experiment import read, admit
from runner.device_pool import binding_environment

placement = read(scripts / 'device-selection.json')['selected']
os.environ.update(binding_environment(placement))

import torch
from optimization.prepared_source import build, prepare
from runner.task_registry import get_task_adapter

task = get_task_adapter('rmsnorm_v1').task
candidate = read(scripts / 'submission.json')['selected'][task.key]
with admit('ordinary-consumer-demo') as slot, torch.inference_mode():
    package = build(task.key, candidate, [[13, 769]],
                    scripts / 'consumer-demo', slot=slot)
    cpu_inputs = task.reference.make_inputs(
        dict(M=13, N=769, pattern='uniform', seed=83201))
    values = tuple(v.to('cuda') for v in cpu_inputs)
    call = prepare(task.key, candidate, package, *values)
    first = call()
    values[0].mul_(0.5)
    second = call()
    torch.cuda.synchronize()
    assert first.data_ptr() != second.data_ptr()
    assert torch.allclose(second, task.reference.reference(*values),
                          atol=task.atol, rtol=task.rtol)
```

示例沿用八卡扫描、b8物理卡准入与卡锁。换卡应新建运行记录并同卡重测参考，原报告的速度比不能直接继承。

一次全新32预算观测：

```bash
python results/engineering/operator_skills/v6_evaluation01/phase.py reproduce32 --name NEW_ID --task matmul_bias_silu_v1
```

`NEW_ID` 必须有独立观测身份；同ID恢复只复用已保存回执。已经执行的 `fresh01` 完成32次真实提交，种子91517，零模型调用。它不是仅从旧表重算选择。

从原始记录重算及核验：

```bash
python results/engineering/operator_skills/v6_evaluation01/analyze.py
python results/engineering/operator_skills/v6_evaluation01/finalize.py --verify
```

`analyze.py` 不派发候选或模型。`--verify` 核验公开包及服务器评价方私有包的整包与逐成员摘要，只返回数量和错误。`finalize.py` 不带参数会重建派生报告和归档，不增加实测。

`evidence.zip` 保存本轮公开证据、脚本、可恢复候选及祖先源码、设备包和相关运行时代码。先解压到独立检查目录，按 `archive.json` 校验；不要直接覆盖现行工程。DTK、Python环境和editable依赖按工程已有环境重建说明恢复。本包不宣称是完整系统镜像。

独立最终样本、种子、输入和参考输出缓存、原始逐点回执及其私有归档，由服务器 `/srv/shaowenjie-storage/hlk-evaluation/v6_evaluation01` 保管，不进入公开传输包。公开的 `evaluator-archive.json` 只给摘要与保管信息。参考缓存为评价完成后从原冻结生成器与参考重建，并逐项核对原工作进程的计时输入哈希；不冒充原进程当时序列化的输出，也不增加候选评价次数。

不要再次运行 `vault.py`、`register` 或改写 `submission.json`。后续若将最终集反馈用于开发，须登记已见并另建独立最终集。导师签认、个人贡献、本人掌握、独立人员上机复现、生成侧 F0–F3 和后置 L40 各自登记，不能由本轮助手实测代替。
