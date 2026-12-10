# 第三周交付：三组 ReLU Shape 基线

本目录按修正后的第三周要求交付：固定小/中/大三组Shape，分别运行reference和baseline、保持相同重复次数，保存环境和编译参数，并标记异常值。使用本周独立取得的真实观察。原学习计划、教材、exercises和第一/二周源码均保持原样。

## 对应验收内容

| 本周动作 | 实现与产出 |
| --- | --- |
| 固定小/中/大三组ReLU Shape | [1024]、[65536]、[1048576]，FP32连续张量，seed=17 |
| 每组运行reference和baseline | torch.relu与冻结的学生CUDA ReLU；计时前后正确性检查 |
| 每组重复相同次数 | 两种实现、三种Shape各预热10次，5组×50次，共各250条样本 |
| 保存GPU、CUDA、编译参数 | [环境报告](results/environment.json)、[实际构建参数](results/build.ninja) |
| 标记异常值 | [逐条标记CSV](results/annotated_event_samples.csv)、[阈值说明](results/outlier_summary.json) |
| 三组Shape基线表和原始计时 | [基线表CSV](results/shape_baselines.csv)、[原始CSV](results/raw_event_samples.csv) |

## 固定配置与运行

- 设备：磐智204分配的RTX5090，UUID `GPU-d2a5ea32-fbb5-3410-2b90-3784e818150a`；个人Python入口限制可见设备后使用`cuda:0`。
- 输入：固定seed=17，FP32连续张量，n=1024/65536/1048576。
- 候选：本目录冻结的[CUDA ReLU](src/relu_baseline.cu)，来源为第二周冻结的学生实现，内容与原文件逐字节相同。它是一线程一个元素、尾部越界检查、当前设备与流启动的基线，不包含优化搜索。
- 对照：同一输入的`torch.relu(x)`。
- 工具：个人Python3.11/PyTorch2.9.1+cu128，系统CUDA12.9；扩展编译和Event资源初始化均在采样之外。

服务器终端：

```bash
cd /disk2/hanlingkang/operator-agent-study/week3_cuda_timing
bash scripts/run_week3.sh
```

脚本仅使用个人环境入口，不修改原课程脚本、配置或源码。编译缓存放在本目录temp/。输出文件存在时会拒绝覆盖；需要复现新的观察时指定一个新输出目录：

```bash
bash scripts/run_week3.sh results/my-run
/disk2/hanlingkang/environment/bin/python-gpu src/summarize.py results/my-run
```

## 计时原理与统计口径

每个阶段先预热10次并同步完成，再提前创建、record一遍50对Event，让Event延迟初始化发生在计时之外。每组依次提交50个被测调用：

```python
start.record()
fn()
end.record()
```

一组提交完后等待最后一个结束Event，读取所有50对事件的`start.elapsed_time(end)`。同一流按顺序执行，最后结束Event完成意味着前面所有事件已经完成。Event在组间复用；各组开始前同步，没有用CPU开始/结束时钟计算耗时。

每规模、每阶段有250条单次样本；三个规模、candidate/reference两阶段，共1500条。CSV列为`phase,n,group,repeat,event_ms`，毫秒乘1000转换成微秒。报告中的median和p90均基于250条单次样本，而非5个组平均值。

p90算法固定为：排序后，在零基下标`(N-1)*0.9`处线性插值。例如1到10的p90为9.1；250条样本的插值下标为224.1。大约90%的样本不超过p90；它用于观察较慢调用，不是置信区间。

计时前、每阶段计时后都与PyTorch对照检查，验证shape、dtype、device、数值与输入保护；错误答案不会进入性能报告。非正或非有限Event读数也会直接终止。CSV/JSON必须使用不同的新路径。

Event记录的是GPU流上两个标记之间的区间，也可能包含提交不及时造成的GPU空档、输出分配引起的提交延迟和插入Event的影响。因此本周单次Event分布不能与课程第3课“50次共用一对Event，再除50”的组平均数直接比较，也不声称为隔离的纯kernel硬件执行时间。本周不采集CPU wall延迟。

## 源码与检查

计时逻辑复用第二周已验证的协议，在本目录建立独立副本；仅更新周次标记及独立扩展缓存名称，不改变原文件。原CUDA基线摘要为`c4df01443c26f5ac67abb4024f23726d6b05f425dd5dff31e11e61d6eab5e712`，统计方法不变。第三周结果使用新的真实运行和源码摘要关联，不使用先前报告代替。

7项测试覆盖p90已知值、非法统计参数、错误答案、原地修改输入，以及异常值阈值、常量样本和非法样本。项目根目录运行：

```bash
cd /disk2/hanlingkang/operator-agent-study
/disk2/hanlingkang/environment/bin/python-gpu -m unittest discover -s week3_cuda_timing/tests -v
```

本目录.gitattributes保留CSV原始换行字节，使Git不会改变报告中的数据SHA256。

## 三组Shape基线表

此表是同一批1500条原始样本的汇总；baseline和reference每格均有250条，不挑最小值作为结论。CSV原始单位为毫秒，此处换成微秒。

| Shape | baseline median / p90（μs） | reference median / p90（μs） | 异常条数 baseline / reference |
| --- | ---: | ---: | ---: |
| [1024] | 14.3360 / 14.9760 | 15.5840 / 16.1312 | 25 / 17 |
| [65536] | 14.4320 / 15.1104 | 15.6800 / 16.2592 | 24 / 24 |
| [1048576] | 14.5920 / 14.9440 | 15.8080 / 16.3552 | 37 / 20 |

环境：RTX5090（32607 MiB），驱动575.57.08，PyTorch2.9.1+cu128使用CUDA12.8运行时；编译器是系统nvcc12.9.41和GCC9.4.0。运行时版本与编译器版本分别记录，不能只写一个“CUDA版本”。实际编译命令见build.ninja，包括`-O2 -lineinfo`、`compute_120/sm_120`和`-std=c++17`；源码SHA、Python版本及设备UUID见environment.json。环境报告在同一环境中于测量后只读采集，实际构建文件来自该次扩展缓存。

## 异常值标记与复现

由[src/summarize.py](src/summarize.py)读取原始CSV，每种Shape、每种实现分别计算Q1/Q3（inclusive线性插值），IQR=Q3−Q1。严格小于Q1−1.5×IQR标为low，严格大于Q3+1.5×IQR标为high，其余标为normal。annotated_event_samples.csv保留原来的phase/n/group/repeat/event_ms，并附加标签和上下阈值；原始CSV不改写。

共标记147/1500条（9.8%），不删除任何样本；上述median/p90包含全部数据。此标记表示统计上偏离集中区间，不能据此认定计算错误或某种硬件故障。共享服务器干扰、GPU空档或事件记录开销都可能影响尾部；本次未据此归因，也未根据速度挑选样本。

复现时，先运行上面的run_week3.sh写入一个新的观察目录，再对该目录运行summarize.py；后者同时重算并核对median/p90、检查每条采样编号和CSV摘要，再生成基线表与标记表。新运行应另采集环境信息并保留其实际build.ninja；本目录的environment.json只描述本次记录，不能冒充未来运行环境。

## 本次真实验收结果

运行时间：2026-11-18T04:32:08.110934+00:00（UTC，12:32北京时间）；设备为上述分配的RTX 5090。三个规模的数值、形状、类型、设备与输入保护检查全部通过。

| 阶段 | n | 样本数 | median（μs） | p90（μs） |
| --- | ---: | ---: | ---: | ---: |
| candidate | 1024 | 250 | 14.3360 | 14.9760 |
| reference | 1024 | 250 | 15.5840 | 16.1312 |
| candidate | 65536 | 250 | 14.4320 | 15.1104 |
| reference | 65536 | 250 | 15.6800 | 16.2592 |
| candidate | 1048576 | 250 | 14.5920 | 14.9440 |
| reference | 1048576 | 250 | 15.8080 | 16.3552 |

逐次耗时见[原始CSV](results/raw_event_samples.csv)，完整统计与正确性见[summary.json](results/summary.json)，运行stdout见[run.log](results/run.log)，文件摘要见[manifest.json](results/manifest.json)。candidate是冻结的学生CUDA基线，reference是torch.relu；两者分别采样，不把参考耗时合入候选耗时。

交付前已逐文件核对Windows原有114份学习计划、教材和源码摘要；服务器原有117份文件摘要核对通过，均未更改。本次仅新增week3_cuda_timing及既有temp中的过程材料。单次Event样本存在标记和提交间隙影响；本结果用于共享服务器上的可重复开发观察，不据此宣布正式加速结论。
