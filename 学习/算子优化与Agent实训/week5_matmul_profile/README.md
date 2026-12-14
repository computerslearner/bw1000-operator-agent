# 第 5 周：MatMul 访存、计算与 Profile 对照

**本周汇报**　[从算子测速到多轮 Agent 优化](本周学习汇报.md)。正文依次讲八项统一评测、5090 上三种改核尝试、BW1000 上的 ReduceSum 诊断、多轮源码 Agent 的实际补丁和下一轮 Astra 复测计划。八项覆盖表、补充对照与原始数据见文末附录。

**第五周结论基线**　[第四周结论基线](../../第五周任务/第四周结论基线.md)现维护于`学习/第五周任务/`；本目录保留原MatMul/Profile课程资料。

Softmax第2.3节已按11月28日四形状补测重写：同步点在列循环之外，R01与R04均有核内收益，正常wall的负载波动单列；数据与证据见正文链接。

DCU第3节固定256线程、单累加器和每批地址复用，比较串行／提前4笔／buffer。保留一轮不稳定wall并补独立确认，两轮稳定窗口显示提前读取约1.52～1.54倍，buffer只余约3%核内优势；正文按提问—回答—结论组织，旧128/256组合留在附录C。

**当前学习动作（2026-11-26）：**FP32 Softmax的[Profile→归约改核→检查→复测闭环](算子测速猜想与Profile验证说明.md#15-fp32-softmaxprofile后修改归约再检查与复测)已由助手完成。先阅读两个独立共享数组与4次屏障，然后仅运行该节的一条候选检查命令；旧FP16教学入口继续保留。

> **实验推理阅读入口：**[算子测速、原因猜想与Profile验证说明](算子测速猜想与Profile验证说明.md)按“测速现象→原因猜想→证据检验→改核复测→结论边界”串起全部8项任务及补充ReLU，保留候选退化、猜想未获支持和未采Profile的情况。

该说明第12节已集中列出Qwen两项真实live的全部8形状结果、两轮反馈与成本。两份当前说明的流程图均改为同目录`figures/`的PNG，可直接在Typora显示；Mermaid源文件保留引号修正后的版本。下方旧报告及旧Agent结果属于各自历史批次。

**当前Profile补齐：**[说明第14节](算子测速猜想与Profile验证说明.md#14-当前数值版本补采六项任务的完整测速与profile闭环)列出新补6项/15形状、60份双方完整Profile及正常复测。MatMul/ReduceSum保留此前证据，8项当前数值任务均有代表Profile；尚不能把采集完成当作新优化核或正式fixed/live/DCU验收完成。

> **当前通俗阅读入口（2026-11-25）：**[本周工作与算子版本对照说明](本周工作与算子版本对照说明.md)解释八项算子、六个FP32矩阵乘入口、H1/H2优化过程、实际测试与Agent边界，附例子和对比表。下方2026-11-23报告及FP16实验保留其历史身份；新增算子的后续补齐和当前状态请以上述说明及[当前证据入口](../results/learning/11_v2_f32/README.md)为准。

> **助手全量报告已交付（2026-11-23）：**用户本轮授权先批量完成现有算子实验。请先读[算子基线与优化实测报告](算子基线与优化实测报告.md)：372次正常评测、逐shape基线/候选/PyTorch同表、64项回归及独立Nsight证据均已整理。缺失的LayerNorm/复杂融合、DCU认证阻塞明确单列。后续个人学习仍一次一个任务，助手完成不等于本人掌握。

本周承接前四周已经完成的正确性检查、CUDA Event/wall 计时和受限 Agent。重点从“某个 block 更快”推进到“能说明到底优化了哪一部分”。所有结果都在同一输入、同一精度、同一计时协议下比较，旧的 `week1_cuda_relu/` 到 `week4_basic_ops_agent/` 和 `results/learning/` 保持原位置。

如果你要像前几周一样逐步手动完成，请先阅读[手动实践手册](手动实践手册.md)；本页的批量脚本只用于最后复现。

> **当前执行入口（2026-11-23）：**本人已完成S01正确性、S02a单形状计时并确认看懂advanced_cuda.cu，当前只按手册C01检查Softmax warp同步修复。助手已复现旧版本racecheck竞争并修复，用户本轮只执行修复版正确性命令；之后再逐项完成S02b逐次采样、S03 Profile和S04优化对比。新增第二周覆盖与HCU实施任务后，原有Profile后优化特色继续保留。本页后面的批量命令及历史结果不代表本人已完成学习；其中reg的tile=16/block=256每线程只有1个输出，不能据其命名认定多输出优化已验证。

## v2.0 新增三项算子

本轮已在独立 F32/F16-RND 入口中补齐三个此前缺失的任务。旧的 `exercises/advanced_cuda.cu` FP16 学习实现和历史结果不变。

| 任务 | 源码/参考 | v2.0 数值版本 | 202 代表性冒烟结果 |
| --- | --- | --- | --- |
| LayerNorm | `exercises/advanced_f32_cuda.cu`、`operator_bench/advanced_f32_reference.py` | F32-v1 | R01 wall 4.143 μs，参考 4.983 μs，观测加速比 1.203 |
| MatMul+Bias+SiLU | 同上 | F16-RND-v1，保留 C/D 两次 FP16 舍入 | G01 wall 6.293 μs，参考约 38.29 μs，观测加速比 6.084 |
| Residual+RMSNorm | 同上 | F16-RND-v1，保留 U 残差舍入 | R01 wall 4.209 μs，参考约 39.35 μs，观测加速比 9.352 |

这些是 202 RTX 5090 的开发观察，不是 HCU 正式结论，也不是全形状性能排名。正确性入口为 `operator_bench.check`，v2.0 计时入口为 `operator_bench.benchmark_f32`；原始 JSON 保存在 `results/learning/11_v2_f32/`。

## 本周要回答的问题

| 问题 | 要观察的证据 |
| --- | --- |
| 朴素实现为什么慢 | 一个线程一个输出，K 次 global memory 访问；Event、wall、源码访问模式 |
| shared memory 优化了什么 | 一个 tile 搬入后被 block 内线程重复使用；tile 边界、同步和共享内存占用 |
| 每线程多个输出优化了什么 | A/B tile 复用和寄存器累加；`ptxas -v`、occupancy 和 Event |
| block/tile 是否普遍有效 | 四种矩阵形状、五组原始样本、p90 和最慢形状 |
| Agent 是否真的有帮助 | 同一候选集合、同一预算、同一矩阵输入的 grid/student/live/replay 对照 |

## 固定实验契约

- 输入：FP16；乘法累加使用 FP32；输出转换为 FP16。
- 随机种子：`17`。
- 形状：`[128,1024]×[1024,128]`、`[256,2048]×[2048,256]`、`[512,4096]×[4096,512]`、`[257,2051]×[2051,263]`。
- 计时：预热 10 次，每组 50 次，5 组；CUDA Event 与 wall 分开保存，性能表主要看 Event，wall 用于发现主机提交或同步异常。
- 正确性：先与 `(A.float() @ B.float()).to(torch.float16)` 比较，再允许候选进入计时；保留输入保护和非整除 K 的边界检查。
- 共享服务器上的数字是开发观测，Profiler 指标缺失时如实记录，不能用估计值替代硬件采样。

## 三种教学候选

| 名称 | 工程入口 | 研究假设 |
| --- | --- | --- |
| `naive` | `matmul` | 每线程负责一个输出，沿 K 串行读取，作为 global-memory 基线 |
| `smem` | `matmul_tiled(tile=0)` | block 先加载二维 tile 到 shared memory，再重复使用，研究访存复用 |
| `reg` | `matmul_tiled(tile=16, block=256)` | 显式tile/block联合路径，共享内存存FP32；每线程输出数为tile²/block，此配置为1，不能归因为多输出复用 |

这里的名称是实验假设。它们不是对 cuBLAS 的性能承诺；只有在相同形状和协议下的测量才能支持结论。源代码仍集中在 `exercises/advanced_cuda.cu`，不会复制出第二套 CUDA 源码树。

## 可重复运行

在服务器 VS Code 终端进入课程根目录：

```bash
cd /home/zhouhaojie/hanlingkang/operator-agent-study

# 先确认新机环境
bash scripts/run_gpu.sh scripts/env.py

# 运行全部四种形状、三种候选；输出目录必须是新的
bash scripts/run_gpu.sh -m exercises.matmul_experiment \
  --output-dir results/learning/09_matmul_profile/run1
```

脚本会为每个候选保存 JSON 和日志，并生成：

- `summary.csv`：每个形状的 Event/wall 中位数与参考时间；
- `group-timings.csv`：candidate/reference 的五组原始数据；
- `run-info.json`：seed、形状、协议、GPU 快照、源码摘要和执行时间；
- 每个候选一个 JSON，包含正确性、编译时间、Event/wall、PyTorch 参考和设备信息。

202 首轮结果已保存为 `results/learning/09_matmul_profile/run1/` 和 `run2/`。下面是 `run2` 的 Event 中位数（单位 μs）；每一行都先通过正确性检查，参考列是同一输入上的 PyTorch FP32 累加后转 FP16。

| 形状 `M×K×N` | naive | shared-memory tile | reg（显式联合配置） | PyTorch reference |
| --- | ---: | ---: | ---: | ---: |
| `128×1024×128` | 28.5856 | 26.6746 | **22.5555** | 15.7133 |
| `256×2048×256` | 53.3069 | 57.3248 | **43.0848** | 20.5670 |
| `512×4096×512` | 404.7693 | 292.7405 | **265.1245** | 76.0864 |
| `257×2051×263` | 57.4285 | 57.4099 | **45.0822** | 30.9446 |

这轮数值显示：shared memory版在大方阵上较快，在中等形状上收益未必出现；tile复用减少源码层面的重复加载，实际DRAM流量及同步代价仍需Profile判断。显式联合配置`reg`在四组形状都比本实验的另两个自写版本快，但16/256每线程仍只算1个输出，不能将收益归因为多输出复用；三种教学kernel仍慢于PyTorch参考，不能把“相对自写baseline的改善”写成“超过PyTorch”。`run2/summary.csv`另存Event/wall的p90，`group-timings.csv`保留五组原始数据。

若要单独验证原课程入口，继续使用：

```bash
bash scripts/run_gpu.sh -m unittest discover -s tests -v
bash scripts/run_gpu.sh -m operator_bench.check --target exercises --device cuda --task matmul
bash scripts/run_gpu.sh -m operator_bench.check --target exercises --device cuda --task matmul_tiled --tile 16 --block 256
```

## Profile 顺序

1. 先用 Event/wall 和源码访问模式提出假设，不能先看 profiler 再编故事。
2. 使用 `ptxas -v` 查看寄存器、local memory 和 shared memory；记录命令和源码摘要。
3. 有权限时用 Nsight Systems 看 CPU 提交、CUDA API 和 kernel 时间线，再尝试 Nsight Compute 的 `LaunchStats`、`Occupancy`、`MemoryWorkloadAnalysis`、`SpeedOfLight`。
4. 若出现 `ERR_NVGPUCTRPERM`，保留原始错误；用访问字节估算、Event/wall、编译资源和四形状结果作替代证据。
5. 只改一个主要因素：先 tile/共享内存，再每线程输出数量，最后再试 block；每次改动都重复正确性和完整计时。

本次 202 已实际生成 `results/learning/09_matmul_profile/nsys-reg-m128.nsys-rep` 和 `ncu-reg-m128.ncu-rep`。Nsight Compute 的采样会把单次评测放慢到毫秒级，这是采集开销；它们用于看 kernel 时间线和 LaunchStats，不进入 `summary.csv` 的性能排名。

本周还扩展了三个归约/归一化研究对象，详细命令放在[手动实践手册](手动实践手册.md)：`softmax_warp`、`rmsnorm_warp` 和 `reduce_sum_warp` 使用 warp shuffle 减少共享内存树归约。阶段代理脚本为 `exercises/phase_measure.py`，一次只测一个参考阶段；批量汇总和原始证据位于 `results/learning/09_reduction_profile/`。三类优化候选已经接入现有 Agent 的受限 task 列表，可以分别运行 grid/student 并查看 block 选择。

## Agent 放在最后

Agent 不负责凭空生成未经审查的 CUDA。它只在已经通过正确性门槛的候选中选择：`variant × tile × block`。四种模式使用同一形状、候选集合、seed 和预算：

```text
grid → 固定穷举顺序
student → 学生写的启发式顺序
live → 模型根据结构化反馈选择
replay → 不重新调用模型，复放已保存轨迹
```

每次选择保留 candidate、source hash、正确性、Event、wall、p90、最慢形状和失败成本。Agent 的收益应与固定搜索和学生策略比较，不能把一次偶然的最快样本当成结论。

本轮先复用了已有的 `matmul_tiled` 受限 Agent 入口，在 `128×1024×128`、Event、预算 4 下得到：grid 的最好候选为 `tile=8, block=64`（约 28.99 μs），student 的最好候选为 `tile=16, block=256`（约 22.59 μs），replay 原样复用了 grid 轨迹且没有重新调用模型。这个结果只验证“候选—工具—反馈—回放”链路；它还没有把 `naive/smem/reg` 三个教学名称纳入模型决策空间，后续再扩展 Agent 的 schema。

## 交付清单

- [ ] `exercises/matmul_experiment.py` 能重复生成四形状、三候选的 CSV/JSON。
- [ ] 每个候选先通过正确性，错误候选不进入性能表。
- [ ] 保存五组原始 Event/wall、p90、环境和源码摘要。
- [ ] 完成至少一轮 Nsight 尝试或记录权限错误。
- [ ] 写出“访存复用、计算组织、寄存器/occupancy”各自的证据和局限。
- [ ] 用相同输入和预算运行 grid/student/live/replay，并与固定分块、朴素版本交替复测。

## 阅读入口

- `exercises/advanced_cuda.cu`：三种路径的实际 kernel 和包装函数。
- `operator_bench/benchmark.py`：正确性门槛、Event/wall 计时与报告字段。
- `operator_bench/agent.py`：候选约束、预算和四种 Agent 模式。
- `docs/sources.md`：CUDA Samples、PyTorch extension-cpp、KernelBench、CUTLASS/Nsight 的来源与阅读范围。

