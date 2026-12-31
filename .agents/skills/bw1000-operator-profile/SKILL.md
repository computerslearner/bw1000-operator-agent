---
name: bw1000-operator-profile
description: 在 BW1000 既有 HIP 工程上用同卡上限、正确性、hipprof、基线自对照和独立配对复核评价算子改动。适用于逐形状配对、融合与归约的开发对照，以及已注册 OP02 候选的实机回放。
metadata:
  version: "1.0.1"
---

# BW1000 算子测量与优化 · v1.0.1

从共享规范取得任务、数值版本、允许修改范围、参考和已保存输入。先找同卡可用的原始证据。记录形状来源、dtype、布局、真实调用阶段与频率依据。周规范形状可标为开发回归，生产频率未知。各算子共用以下评测流程，操作量、逻辑字节、参考实现和专项用例随算子变化。

## 从上限到决策

1. **确定同卡参照。** 用 `runner.device_pool` 多次观察八卡的负载、显存与 PCI。基线、候选、独立进程都绑定同一 PCI，记录驱动、DTK、编译器、框架、源码与协议哈希。检查 `limits.json` 的 PCI 与两项 `confirmed`。缺失时按工程 `runner.device_limits` 做 FP32 FMA（每次 2 FLOP）、跨缓存容量的大数组拷贝（读写都计字节），扫规模、预热、重复、新进程确认。
2. **读原始基线。** 用 `runner.evaluate --scope all` 取得已注册源码候选的完整正确性报告。对照同卡 PyTorch、保存输入和生命周期。OP02 是 FP32 最后一维求和，输出 [M,1]。查尾列、抵消、全一和输入保护。临时容差沿用登记状态。分别记完整调用组均值的 median/p90、Event 单次分布、hipprof 的核数、逐核时间和 grid。多核时按一次调用合计。记录实际 DRAM 字节和等待计数是否可用。
3. **建立假设。** ReduceSum 的算法工作量为 M(N−1) 次加法，最低逻辑流量为 4M(N+1) 字节。以核时间算 FLOP/s、有效 GB/s，用 min(同卡算力, 同卡带宽×算术强度) 作为参照。若只有逻辑流量，给估算结果加标记。读基线源码、生成的 HIP 和实际启动，预先写每形状的预期与反证。例如少行长列可能受并行度影响，同时预测部分和合并和额外启动的代价。
4. **提交与审阅。** 由现有 `agent.source_workflow.propose` 接收源码、绑定的 Profile、同卡实测上限、各形状及允许变化的字段。保存请求、决策、预算、补丁、父子 ID、生成物及失败记录。第三周最多两个新候选，固定一个候选覆盖约定形状。用完整任务门禁验对后再计时。若已有登记假设和经审阅候选，引用原件，换输入时重新写该形状的预测。
5. **先自对照，再配对。** 用 `runner.compare --experiment source-bundle` 和 `runner.timing.benchmark_weekly_pair`。A/A 两侧用同一父报告；A/B 两侧用相同输入和完整调用边界。每侧 3 轮、每轮每阶段预热 20 次、wall 每轮 5 组×50 次、Event 每轮 50 个单次样本。固定调度 seed 17。保存原始顺序、每组数值和每个进程的结果。
6. **登记取舍。** S=基线 wall 中位数/候选 wall 中位数。对本次校准集合取 d=max(max(S,1/S)−1)，任一侧相对四分位距或 d 超过 10% 则记录不稳定并换空闲窗口。计候选前冻结 g=max(3%,3d)。首测及两个同卡新进程中，S 均≥1+g 为获益，均≤1/(1+g) 为退化，均在中间为持平。超限或跨进程类别不一致记不稳定，缺测记未确认。共用版本需要所有目标形状稳定、至少一项获益且其余持平。否则保留基线，分形状解释。记录新候选数、模型调用、复核次数及用时。

## 复用已登记的候选

从 `dcu-hlk:/srv/shaowenjie-storage/hlk` 的工程环境运行 [scripts/replay.py](scripts/replay.py)。输入 JSON 的版本、task_key、shape_id、PCI、CPU 亲和性、波动策略、该形状预测和 evidence 均需登记。evidence 包含上限、父/候选全量评测、原假设、review、补丁的工程路径与 SHA-256。OP02 历史配置见 [R04 实验目录](../../../流程/实施证据/bw1000-01/reduce/R04/experiment.json)。历史配置只用于已登记的同卡回放。先恢复各项原始证据并核对设备，给 NEW_RUN_DIR 指定一个未占用的输出目录。

```bash
cd /srv/shaowenjie-storage/hlk
source env/activate.sh
config=流程/实施证据/bw1000-01/reduce/R04/experiment.json
PYTHONPATH="$PWD" python .agents/skills/bw1000-operator-profile/scripts/replay.py "$config" "${NEW_RUN_DIR:?请指定独立的回放目录}"
```

脚本复用绑定的参考与历史改动，核验全量门禁，并在配对进程里对指定输入再次验对。输出 `config.json`、`environment.json`、`inventory.json`、原始计时与 trace、`calibration.json` 及 `result.json`。每个计时或 Profile 子目录有独立命令、八卡窗口和源报告收据。结果中的 `decision` 表示本次指定形状的判定。换形状重新取得 A/A；换物理卡先补同卡上限和父/候选参照。变更计时边界、门槛或输入输出约定时更新版本并保留原配置、原始数据及既有结论。

当前回放仅允许已登记的 4–7 号计算卡。每次五次观测均要求空闲显存至少 40 GiB、负载不超过 10%，且 PCI 与原报告一致。旧版 8 GiB 准入记录保留原口径。环境或证据不符时停止，不能换卡沿用旧结果。

## 八算子实测适用范围

v1.0.1 补充实验入口与证据边界。上述 `scripts/replay.py` 继续读取 v1.0.0 的 OP02 实验配置。其他七题的已测入口见本批 `worker.py::make_call`、`run.py::run` 和 `operators.hip::launch`，源码与样本一并归档。选择题目时先对齐数值契约、正常输出分配和同后端比较对象。融合题同时检查 C/D 或 U 的舍入专项及逐次核序。归约题同时记录行数、列数、每块线程数和每轮处理列数。矩阵乘以 (M,K,N) 标形状，单列同卡库参照。

当首次窗口因波动超限时保留原记录，另起同卡 A/A、登记门槛、再成对测量。明确记录补测是否改变对该形状的判断。hipprof 的每次调用如果有多个核，先把同次调用的核活动相加，再对各次取中位数。硬件计数器缺失时保留源码预测和实测核时两个层次。[八题同卡记录](../../../流程/实施证据/bw1000-01/operators/shapes.csv)

用 `python .agents/skills/bw1000-operator-profile/scripts/compare_launches.py 候选设备包.json 参照设备包.json` 可逐形状核对设备代码、发射图及输入输出契约，并列出每次发射的 grid、block、线程数和动态共享内存。判断 Softmax 是否保住行内并行，还要检查每个线程负责的列和跨线程归约；完整调用收益用同卡配对验证。


### 复核跨试次的重复实现

从已封存的首稿比较中提取重复退化时，可在 HCU 工程使用 `python -m agent.source_recurrence --help`。传入 release、study、baseline、target 与 PCI，默认 JSON 包含逐次计时和目标图指纹；`--format focus` 生成可传给源码 campaign 的观测。复核首稿后，再对照后续轮次是否已经尝试过替代图。7×1003 LayerNorm 的两对新请求都避开最常见的 256 线程首稿，却分别重提已测的 128 与 1024 线程图。给出“搜索到新方向”的结论前，应明确历史集合覆盖了哪些轮次。[请求与回执](../../../流程/实施证据/多算子优化平台/engineering_workflow/operator_skills/layernorm05/result.json)
