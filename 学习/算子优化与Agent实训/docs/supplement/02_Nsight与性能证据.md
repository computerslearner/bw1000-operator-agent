# 补充02：用 Nsight 和可验证假设解释性能

前置：原手册第2—5课；能运行独立CUDA ReLU、可信计时。对应计划第5—9周。目标是把“感觉访存慢”改写成“提出假设、选指标、只改一个因素、验证”。

## 1. 理论：先区分四个概念

| 概念 | 直觉 | 不能直接推出什么 |
| --- | --- | --- |
| 合并访存 coalescing | 同一warp的相邻线程访问相邻、合适对齐的地址 | 访问连续不保证内核已经达到带宽上限 |
| 有效带宽 | 按算法必要字节数除以时间 | 不等于DRAM硬件实际读写量，缓存会改变流量 |
| occupancy | 活跃warp相对硬件可容纳上限的比例 | 不是越高一定越快，理论值也不是实测值 |
| 资源压力 | 每块/每线程使用寄存器、共享内存等资源 | 不能只根据block大小就宣称“寄存器更少” |

先读 [CUDA Best Practices §8.2、§9.2.1、§10](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-c-best-practices-guide/index.html)，再读 [Nsight Profiling Guide 的 Occupancy、MemoryWorkloadAnalysis 和 Replay](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)。重点是指标含义，不背所有指标名字。

### 手算有效带宽

FP32 ReLU 有N个元素，必要字节数为8N。若N=1,048,576、区间时间t秒：

~~~text
effective_GB_per_s = 8 * N / t / 1e9
~~~

这个GB/s采用十进制。GiB/s应除以2^30，不能混用单位。重复读取同一小输入时可能主要命中缓存；表观有效带宽很大并不自动意味着硬件超规格。

## 2. 跟写：画出数据经过哪里

在已有 `results/learning/05_optimization/README.md` 添加两行图：

~~~text
ReLU：global输入 → 每线程寄存器value → global输出
行归约：global输入 → 各线程寄存器local → block共享partial → 合并 → global输出
~~~

自己标出每一步由哪个线程执行、是否跨线程共享、哪里需要同步。给ReLU画出warp中线程0—31分别访问哪个下标；再把步长改为32，看相邻线程是否仍访问相邻元素。先在纸上推演，不需要先运行一个可能越界的内核。

## 3. 操作一：先检查工具，不改变公共环境

在当前服务器上，工具可能不在普通登录shell的PATH里，所以使用个人入口和绝对路径：

~~~bash
/disk2/hanlingkang/environment/bin/run-on-gpu.sh /usr/local/cuda-12.9/bin/ncu --version
/disk2/hanlingkang/environment/bin/run-on-gpu.sh /usr/local/cuda-12.9/bin/ncu --list-sets
/disk2/hanlingkang/environment/bin/run-on-gpu.sh /usr/local/cuda-12.9/bin/ncu --list-sections
~~~

2026-11-16实测版本为2025.2.0。段落名称、指标可随版本和GPU变化，先查询本机，不直接照抄其他GPU的原始指标名。[CLI文档](https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html)解释 `--section`、`--set`、`--export`、`--import`。

## 4. 操作二：最小采集与失败路径

下面先用现有参考程序检查采集工具，不代表你已完成手写作业：

~~~bash
mkdir -p temp
/usr/local/cuda-12.9/bin/nvcc -arch=sm_120 -O2 -lineinfo solutions/standalone_relu.cu -o temp/relu-profile
/disk2/hanlingkang/environment/bin/run-on-gpu.sh /usr/local/cuda-12.9/bin/ncu --set basic --launch-count 1 --export temp/relu-profile-basic temp/relu-profile
~~~

`--launch-count 1`只采集一个内核启动；这个参考程序首个长度是31，只适合检查工具。做性能分析时应自己写只运行指定shape的程序，避免用第一个小样本代表大规模性能。重复采集请使用不同观测名称，保留原报告。

**本机实际结果：** 已运行一次同类最小采集，返回 `ERR_NVGPUCTRPERM`。它表示当前账户无权访问GPU性能计数器，参考程序自己的正确性检查仍可通过。错误解释见 [NVIDIA官方说明](https://developer.nvidia.com/ERR_NVGPUCTRPERM)。是否开放权限由服务器管理员按共享环境策略决定；这里不要求使用sudo、更改驱动或重新加载模块。

因此当前应记录：

~~~text
工具：Nsight Compute 2025.2.0
目标设备：RTX 5090（使用现有UUID包装）
采集状态：ERR_NVGPUCTRPERM
occupancy/硬件吞吐/DRAM流量：本轮未取得
可继续：正确性、CUDA Event计时、必要字节估算、block参数实验
~~~

若之后权限开放，重新采集，不能把失败记录改写成成功。成功后才运行以下导出命令：

~~~bash
/usr/local/cuda-12.9/bin/ncu --import temp/relu-profile-basic.ncu-rep --page details
/usr/local/cuda-12.9/bin/ncu --import temp/relu-profile-basic.ncu-rep --page raw --csv > temp/relu-profile-metrics.csv
~~~

## 5. 有权限后怎样挑选指标

先确认 `--list-sections` 中有这些section，再选择少数内容：

| section | 先回答的问题 |
| --- | --- |
| LaunchStats | grid/block、寄存器和共享内存占用怎样？ |
| Occupancy | 理论与实际occupancy是否不同？受什么资源限制？ |
| SpeedOfLight | 计算与内存吞吐哪个更接近设备能力？ |
| MemoryWorkloadAnalysis | 流量、缓存和访问效率是否支持访存假设？ |

用 `--section LaunchStats --section Occupancy` 等参数替代 `--set basic`，逐步增加，不一开始采集full。Profiler为收集计数器可能replay内核、改变缓存状态，采集耗时不用于替代正常benchmark延迟。[Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)中的replay和cache control解释了原因。

## 6. 独立手写：一次只改block

自建 `exercises/block_experiment.py`：

1. 固定自己已通过正确性的ReLU源码，选择N=1024、65536、1048576。
2. 依次试block=64、128、256、512，每个候选先完整检查，再重复计时。
3. 复用现有 `operator_bench.benchmark.evaluate(task='relu', block=..., n=..., target='exercises')` 或用CLI子进程，保存每个形状、block和轮次的独立报告。
4. 计时规则按补充01固定，轮次间交错顺序，记录同卡其他负载是否存在。
5. 输出形状×block对照表。先写“该次测量哪个更快、波动多大”，再解释可能原因；只有Profiler证据取得后才使用对应硬件指标支持结论。

已有单次命令示例（先完成自己的CUDA文件）：

~~~bash
bash scripts/run_gpu.sh -m operator_bench.benchmark --target exercises --task relu --n 1048576 --block 128 --output results/learning/05_optimization/relu-n1048576-b128-round1.json
~~~

### 先写一个可以被否定的假设

~~~text
假设：小输入启动的block太少，增加并行工作可能改善利用率。
唯一改动：block大小；输入、代码、计时规则不变。
观测：正常Event/完整调用耗时；有权限时再看LaunchStats和Occupancy。
可否定条件：多轮差异落在噪声范围，或增加block后仍更慢。
~~~

“更高occupancy一定更快”“block小必然减少寄存器”都不是可直接接受的结论。无收益或退化也是可交付的实验，只要解释对应证据。

## 7. 验收

交环境/版本记录、数据路径图、原始计时、block对照表和一页假设检验。有权限时附 `.ncu-rep` 和真实指标；当前权限受限则附错误日志和未取得指标列表，保留后续补采事项。**权限受限的替代练习不等于已经完成计划要求的Profiler指标验收。**

回到[学习路线](../补充学习路线.md)。
