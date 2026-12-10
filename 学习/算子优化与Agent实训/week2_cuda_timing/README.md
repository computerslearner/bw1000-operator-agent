# 第 2 周交付：CUDA Event benchmark

本周目标是建立只使用 CUDA Event 的可重复 benchmark：先正确性检查，再预热、同步、重复运行，保存每次 Event 耗时，并计算 median 与 p90。本 benchmark 不调用 `time.perf_counter`，不把 CPU wall 时间写入结果。

## 固定实验协议

| 项目 | 值 |
| --- | --- |
| 候选 | `src/relu_baseline.cu` 中冻结的学生 ReLU CUDA 扩展 |
| 对照 | 同一输入上的 `torch.relu(x)` |
| 输入规模 | 1024、65536、1048576 |
| dtype/device | FP32 / `cuda:0` |
| block | 256 |
| warmup | 10 次 |
| groups | 5 组 |
| repeats | 每组 50 次 |
| 计时源 | `torch.cuda.Event(enable_timing=True)` |
| CPU wall clock | 禁止使用 |
| 随机种子 | 17；固定PyTorch版本与GPU生成输入 |

`src/relu_baseline.cu` 按字节取自已通过32例的服务器学生实现，SHA256为 `c4df01443c26f5ac67abb4024f23726d6b05f425dd5dff31e11e61d6eab5e712`。它沿用第1周一线程一元素的ReLU算法，增加PyTorch调用包装；本周不改算法、不搜索block。冻结源码与benchmark放在一起，避免以后编辑`exercises/`悄悄改变本周基线。扩展首次编译发生在测量前，缓存复用也不进入样本。

## 运行

```bash
cd /disk2/hanlingkang/operator-agent-study/week2_cuda_timing
bash scripts/run_week2.sh
```

脚本调用：

```bash
bash ../scripts/run_gpu.sh src/benchmark.py \
  --block 256 \
  --sizes 1024 65536 1048576 \
  --warmup 10 --repeats 50 --groups 5 \
  --csv results/raw_event_samples.csv \
  --json results/summary.json
```

## 计时设计

每个规模、每个阶段（candidate/reference）先执行10次预热，再同步等待完成；不是每组重复预热。50对Event先在采样外创建并记录一次，使延迟初始化发生在测量外，然后在5组之间复用。每组开始前同步；正式测量时，每次调用分别记录一对Event：

```python
start.record()
fn()
end.record()
```

一组 50 次调用全部提交后，只等待最后一个结束事件：

```python
ends[-1].synchronize()
```

之后读取每一对事件的 `start.elapsed_time(end)`。因此 CSV 的每一行是一次 GPU Event 测量，单位为毫秒；没有读取 CPU 开始/结束时间，也没有把编译或加载时间放入样本。

每个 `n` 和阶段得到 250 个样本（5 组 × 50 次），报告保存：

- `raw_event_samples.csv`：每次调用的 `phase,n,group,repeat,event_ms`；
- `summary.json`：每个阶段和规模的样本数、median、p90、最小值、最大值、源码 SHA 和环境信息。

正确性检查在计时前执行：候选输出与 `torch.relu(x)` 比较，并检查输入未修改。任何正确性失败都会在写性能报告前抛出异常。

每阶段计时后再次验证输出、shape、dtype、device和原输入副本，防止计时中的调用破坏输入却被排名。非正或非有限Event读数直接失败。输出CSV/JSON必须是不同的新路径，脚本拒绝覆盖旧观察；第一次验收后再次运行需在命令行指定新的CSV和JSON文件名。所有路径相对当前终端目录，官方脚本使用绝对路径。

`p90`算法固定为：排序后在零基下标`(N-1)*0.90`处做线性插值。例如`[1,2,3,4,5,6,7,8,9,10]`的p90为9.1。对250个样本使用下标224.1；不是取5个组平均值的p90。4项测试覆盖p90已知例子、非法参数、错误答案、原地修改输入。

从项目根目录验证测试：

```bash
cd /disk2/hanlingkang/operator-agent-study
bash scripts/run_gpu.sh -m unittest discover -s week2_cuda_timing/tests -v
```

## 结果解释边界

`median_event_ms` 是250个单次Event样本的中位数；`p90_event_ms`是同一批样本的第90百分位。90%的样本大致不超过这个数，能观察较慢调用；相邻调用存在相关性，不声称为独立样本或置信区间。两者只读取GPU Event时间戳，没有用CPU时钟计算延迟。

Event区间可能包含CPU提交不及时造成的GPU空档、输出分配引发的提交延迟及插入事件的影响；它不是隔离的纯kernel硬件执行时间。提前初始化Event能去掉其首次初始化干扰，却不能消除全部计时开销。因此本周逐次插入Event所得的单次分布，不能直接与第3课“50次调用共用一对Event，再除50”的约5微秒组平均值对比。两种协议都使用Event，统计对象与插桩密度不同。本周未使用CUDA Graph，不报告CPU wall耗时，也不从Event结果反推CPU提交时间。

本周不根据最小值宣布优化成功，也不把 CPU wall 时间与 Event 时间混算。共享 GPU 上的结果是开发基线，后续性能研究要固定设备、输入、block、软件版本并保留原始 CSV。

## 本周实际验收

2026-11-18在分配的磐智204 RTX5090上实际运行。PyTorch 2.9.1+cu128、CUDA runtime12.8，扩展用系统CUDA12.9编译；进程可见GPU UUID为`d2a5ea32-fbb5-3410-2b90-3784e818150a`。UTC运行起止时间与源码、CSV摘要写入JSON。下表单位为微秒，原始CSV单位仍为毫秒：

| n | 学生baseline median | 学生baseline p90 | torch.relu median | torch.relu p90 |
| ---: | ---: | ---: | ---: | ---: |
| 1024 | 14.2720 | 15.0432 | 15.6480 | 16.2592 |
| 65536 | 14.6560 | 15.1040 | 16.1280 | 16.6752 |
| 1048576 | 14.7520 | 15.3632 | 16.0000 | 16.5472 |

已验证：三种规模在计时前后均正确、输入未修改；CSV共1500行数据（3规模×2阶段×5组×50次），每行都有唯一的phase/n/group/repeat。逐项重算6组median/p90与JSON一致，源码与CSV的SHA256均匹配。新增4项统计/错误答案保护测试通过，现有课程27项回归测试通过。

本目录的`.gitattributes`禁止Git转换原始CSV的换行符，确保提交/检出后仍与报告中的CSV SHA256一致。

- [可重复benchmark.py](src/benchmark.py)
- [冻结的学生CUDA基线](src/relu_baseline.cu)
- [每次耗时原始CSV](results/raw_event_samples.csv)
- [正确性、median与p90报告](results/summary.json)
- [完整运行stdout](results/run.log)
- [来源与文件摘要](results/manifest.json)

初次未提前初始化Event的观察已连同当时源码保存到任务temp的`week2-initial-event-observation.zip`，最终验收使用本页的协议与数据；未把初测当成同一协议下的性能改进对比。

验收后再次运行，必须使用新输出路径，避免覆盖本次原始记录。以下命令从week2目录运行：

```bash
bash ../scripts/run_gpu.sh src/benchmark.py \
  --csv results/my-event-samples.csv \
  --json results/my-event-summary.json
```

共享GPU上的一次观察只建立开发基线；本周不宣称最终稳定加速比，不与第3课组平均数据直接比较。
