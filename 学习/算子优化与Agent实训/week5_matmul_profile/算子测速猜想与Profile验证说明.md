# 算子测速、原因猜想与Profile验证说明

> 更新：2026-11-26。本文按各节实验身份解释怎样从“快了/慢了”走到“为什么可能如此”；第14节补当前版本采样，第15节完成FP32 Softmax改核与复测。全部性能数据来自202 / RTX 5090学习与开发实验，不是DCU实测或正式验收。助手已验证与本人已掌握分开记录。
>
> 与[本周工作与算子版本对照说明](本周工作与算子版本对照说明.md)的分工：那份说明回答“有哪些版本、测过什么”；本文按具体案例回答“发现什么现象、提出什么解释、用什么证据检验、最后能说到什么程度”。原始数据与旧报告继续保留。

**阅读范围提示：**《算子基线与优化实测报告》是2026-11-23历史批次，Softmax/RMSNorm/MatMul主要为旧FP16路径，当时三项新增任务和Qwen live尚未完成。本周后续的新FP32、两项F16-RND分离基线、H1/H2及分段实验都已另有实测；本文第2—10节覆盖这些后续进展，第12节补齐真实Agent结果。历史报告中的“未实现/未运行”只描述当时状态。

图示现采用普通PNG，Typora无需解析Mermaid即可显示。图源保留在同目录的`figures/`；如果单独复制Markdown到其他目录，需同时保留图片及证据的相对目录结构。

**当前补采已完成：**本周8项任务均已有正常benchmark及各自数值版本的代表形状Profile。新补的6项共15份3轮正常报告、60份Profile及逐项分析，见[第14节](#14-当前数值版本补采六项任务的完整测速与profile闭环)。前面旧案例按原批次解释，最新状态以下表和第14节为准；完成采样不等于完成所有新优化核。

**2026-11-26新增闭环：**[第15节](#15-fp32-softmaxprofile后修改归约再检查与复测)已完成当前FP32 Softmax的单因素归约改核、19例检查、154项回归、3类Sanitizer、8形状配对及R04/R06独立确认。同步等待下降，但两个确认形状完整wall仍接近；保留实验候选，默认未切换。

## 1. 先把“通过Profile证实”说准确

测速回答“候选到底快不快”。Profile记录执行过程，帮助回答“启动了什么、资源怎样使用、出现哪些等待”。**Profile可以证实某个执行事实，也可以支持或反驳原因猜想；一个指标通常不能单独证明全部耗时的唯一原因。**

例如“分段求和确实多启动了一个合并核”可以从采集记录确认；“所有退化都由这次启动造成”还要进一步实验。不能看到候选变慢，就选一个看起来合理的原因写成定论。

完整学习流程如下。每次只推进其中一个当前动作，不把流程图变成一键批跑脚本。

![测速、猜想与Profile验证流程](figures/profile-workflow.png)

[直接打开流程图片](figures/profile-workflow.png)；[Mermaid图源（节点文字已加引号）](figures/profile-workflow.mmd)。PNG是流程的简化阅读版，源码保留支持/反驳分支；两者表达同一学习步骤，不代表每次都必须改核。

实际历史并不全部严格按同一顺序发生。2026-11-23的warp/融合教学候选先已存在，助手批量正常测速后才独立采Profile，下面对其原因的说明属于**事后证据分析**，不追称为预先登记的假设。后续FP32 MatMul H1/H2、ReduceSum分段有采样前计划，包含“先Profile、提出改核假设、再测候选”的过程。本文保留这种区别。

### 1.1 怎样写一个可以被推翻的猜想

| 发现 | 合格的原因猜想 | 预期看到什么 | 什么结果会让我们改变想法 |
| --- | --- | --- | --- |
| 改成共享分块后快了 | 复用输入减少了一部分取数依赖等待 | 对应等待指标变化，源码有实际复用，正常耗时也下降 | 吞吐/等待没有相应变化，或收益只来自另一个同时改变的因素 |
| 减少同步后仍没快 | 同步以外的工作仍有较大代价 | 同步相关指标减少，但其他等待仍明显，完整调用持平 | 经控制其他因素后，同步改动本身出现稳定收益 |
| 参数适配后变慢 | 新加载/索引组织改变了编译指令 | SASS组织发生变化，恢复组织后性能恢复 | 指令与性能均不支持此解释，需要查调用边界等其他因素 |
| 分段后变慢 | 增加并行度的收益被合并与临时区等代价抵消 | 确认多核、临时区和更高并行度，但完整调用仍较慢 | 后续隔离实验发现主要是其他因素；目前不能给每项成本定量分账 |

### 1.2 三种时间与两个常见误读

| 数据 | 能说明什么 | 本文如何使用 |
| --- | --- | --- |
| 正常Event计时 | 约定CUDA流事件区间里的调用耗时；旧实验是多次调用的组均值 | 旧报告表格明确标Event，不改称纯kernel时间 |
| 正常wall计时 | 从主机调用到约定同步完成的完整边界，包含正常包装与输出分配 | 当前F32实验的主要快慢判断依据 |
| Profiler内核时间 | 采集条件下实际GPU kernel的执行时间 | 看执行结构及核时间，不替换正常测速结果 |

`barrier/long-scoreboard/short-scoreboard`在本文表格中是按issue-active归一化的等待比值，**不是总时间百分比，不能相加成100%**。`occupancy/active-warps`是活跃warp指标，**不是全卡总体利用率，也不是越高必然越快**。Profiler可能重放kernel，采集本身会扰动时间。

## 2. 一共涉及几个算子，哪些已有Profile

本周八项任务全部已有实现、测速与代表形状性能Profile；额外保留ReLU教学对照，共9类任务。**9类都有某个版本的性能Profile记录**，但不代表每个版本/每个形状都采过，或9类都完成唯一瓶颈定位。下表已包含本轮补采状态，具体新数据见第14节。

| 算子 | 对照版本与测速范围 | 性能Profile范围 | 当前解释程度 |
| --- | --- | --- | --- |
| MatMul | 旧FP16：12形状、5配置；新FP32：8形状、6个入口分批比较 | FP16代表形状；FP32初始、H1、H2分别采G06/G07相关版本 | 最完整：有负结果、SASS、加载修复、BK局部收益确认 |
| ReduceSum | 历史共享树/warp各8形状；新1/2/4段各8形状 | 共享树/warp代表形状；分段写核前与改核后R05/R06 | 确认结构及并行度变化，退化各项成本未精确拆分 |
| Softmax | 旧FP16基线/warp各8形状；新FP32基线/独立warp候选各19例与8形状直接配对 | 当前F32 R04/R06基线与warp修改后Profile | 同步等待下降，R04/R06确认wall接近；发现轮较大收益未独立确认 |
| RMSNorm | 旧FP16基线/warp各8形状；新FP32基线8形状 | 旧FP16代表形状；新增当前F32 R04/R06双方 | 当前候选1核、规定参考6核；不能套用旧warp收益 |
| Add+ReLU | PyTorch分离参考/自写融合，历史与当前各8形状 | 历史代表形状；新增当前F32 A04/A08双方 | 当前启动2→1已确认，参考ncu缺口已补 |
| ReLU（补充） | PyTorch/自写标量核，8形状 | `N=1048576`代表形状 | 有采集；更大N退化原因尚未在相同形状验证 |
| LayerNorm | 当前FP32，R01/R02/R04三形状 | 新补3形状双方完整nsys/ncu | 完整wall与纯核快慢不同；新优化核仍待实施 |
| MatMul+Bias+SiLU | 三核分离候选/规范参考，3形状，另有独立阶段计时 | 新补3形状双方所有kernel | G06 MatMul约占候选GPU核累计时间94%；融合优化未做 |
| Residual+RMSNorm | 两核分离候选/规范参考，3形状，另有独立阶段计时 | 新补3形状双方所有kernel | R06归一化约占候选GPU核累计时间75%；融合优化未做 |

历史Softmax/RMSNorm/MatMul主要是FP16存储、FP32统计或累加；当前六基础任务为F32-v1，两项复杂任务为F16-RND-v1。各节单独标记精度与时间口径，跨批次数字只作各自解释，不混合排名。

## 3. MatMul主案例：从“参数化后更慢”追查加载组织

### 3.1 先观察：分块有用，但还留下数据等待与同步

计算任务G06为 `A[128,1024]×B[1024,128]→C[128,128]`。朴素版每线程计算一个输出，自己从全局内存读取A/B；分块版让线程先合作搬入共享内存，再重复使用。

| 初始FP32批次，G06 | 朴素版 | 原分块版 |
| --- | ---: | ---: |
| 正常完整wall，μs | 26.692 | 20.551 |
| 独立nsys采集的GPU核时间/调用，μs | 25.677 | 19.558 |
| ncu较长数据依赖等待比值 | 21.27 | 13.95 |
| ncu共享/较短依赖等待比值 | 0.05 | 3.15 |
| ncu block同步等待比值 | 0.00 | 2.32 |
| DRAM吞吐/峰值，% | 0.95 | 1.41 |

**解释性猜想：**合作搬数据减少一部分重复读取造成的依赖等待，但引入了共享访问与同步。Profile中的变化与该解释相符；低DRAM吞吐不支持“已经把显存带宽跑满”的说法，也不意味着访存没有代价。

**改核假设H1：**保持输出块16×16、256线程、每线程一个输出，只把K方向每批长度BK从16改32，看看减少循环和同步能否进一步加速。G06由64批/128次源码级同步变为32批/64次；共享内存由2048 B增到4096 B。这个改动有收益预期，也有资源与尾部代价。

### 3.2 真正遇到的反例：还没增大BK，适配本身就慢了

为了让BK可调，H1先把原版加载改成线性编号/索引换算模板，保留BK16。正常测速发现：

| H1批次，正常wall μs | 原分块版 | 线性BK16 | 线性BK32 |
| --- | ---: | ---: | ---: |
| G06 `(128,1024,128)` | 20.556 | 22.619 | 22.604 |
| G07 `(127,257,129)` | 6.291 | 8.265 | 8.262 |
| G08 `(256,512,256)` | 12.419 | 14.407 | 16.459 |

这就提出一个更具体的问题：**BK16大小没变，为什么仅仅改写组织就变慢？** 正确性与18例逐字节等价检查已通过，不能把性能退化当成算错，也不能用较慢的适配BK16人为抬高BK32收益。

| 原因猜想 | 怎么检验 | 现有证据 | 判断 |
| --- | --- | --- | --- |
| 寄存器使用增加或占用率下降 | 看寄存器、实际活跃warp指标 | H1相关核均40寄存器，活跃warp约16.66% | 当前观测不支持用此解释退化 |
| 共享内存读bank冲突增加 | 显式采共享读bank conflict计数 | G06/G07三版计数均0 | 不支持“实测bank冲突导致变慢” |
| block同步等待更严重 | 看barrier等待并结合正常wall | G06原版2.30、线性BK16为1.51，wall却变慢 | 不能解释成“同步等待指标升高” |
| 加载/索引源码改变了编译组织 | 对照SASS，再恢复行列加载结构复测 | 原版264条静态指令，线性BK16为296；索引/整数与控制组织有变化 | 值得继续用实际改核验证 |

这一段是“Profile排除简单解释，再用SASS和干预缩小原因”的过程。SASS是GPU机器指令，不属于硬件计数器Profile，但能补充编译层证据。源码中的除法可能被优化成移位，不能仅看一个`/`就宣布“整数除法是瓶颈”；296/264也不是耗时比。

### 3.3 H2干预：恢复行/列加载，速度是否回来

H2把行列坐标保留在循环外，按offset沿K加载，新增row-BK16/32。先看BK16是否恢复原版，再重新比较BK32，原H1版本仍保留。

| H2发现批次，正常wall μs | 原分块 | 线性BK16 | row-BK16 | row-BK32 |
| --- | ---: | ---: | ---: | ---: |
| G06 | 20.557 | 22.614 | 20.554 | 16.446 |
| G07 | 6.286 | 8.264 | 6.279 | 6.224 |
| G08 | 12.416 | 14.419 | 12.417 | 12.690 |

**证据形成了闭环：**row-BK16在18组注册输入上与原版逐字节相同；规范化SASS核指令序列也与原版相同，静态条数回到264；G06/G07直接配对及独立确认均支持恢复原版性能。由此较有力地支持“线性适配的加载/索引与编译组织带来额外代价，恢复组织消除了适配退化”。仍没有把每一条指令各占多少时间精确拆开。

再看H2修改后G06的独立ncu：

| 指标 | row-BK16 | row-BK32 | 支持什么解释 |
| --- | ---: | ---: | --- |
| 较长数据依赖等待比值 | 14.27 | 7.31 | 这类等待减少 |
| 较短依赖等待比值 | 3.15 | 2.59 | 对应指标也改善 |
| block同步等待比值 | 2.25 | 0.84 | 与较少K循环/同步方向相符 |
| 寄存器/线程 | 40 | 40 | 当前收益不能解释成寄存器数量下降 |
| 共享内存/块，B | 2048 | 4096 | 减少批次数付出了空间代价 |

**结论：**G06的BK32局部收益经正常配对与独立确认，约1.25倍，即时延下降约20%。同步/依赖等待改善支持假设，但不是唯一原因证明。G07正常wall差异不足1%；G08的BK32较慢，所以没有全局切换默认版本。H2的G08没有对应性能Profile，不能把G06的指标直接当作G08退化原因。

旧FP16也有5种配置对照。例如`(256,2048,256)`朴素53.313、shared16 57.377、T16/B256 44.257 μs（历史Event）；代表Profile显示shared16为60寄存器、T16/B256为38，其他资源也不同。它支持“源码与资源组织有差别”，不足以把速度差唯一归因于寄存器数。T16/B256每线程仍只有1输出；T16/B128为2输出，T32/B256为4输出，不能将所有联合配置统称为多输出优化。

源码：[FP32实现](../exercises/advanced_f32_cuda.cu)、[旧FP16实现](../exercises/advanced_cuda.cu)。证据：[初始Profile汇总](../results/learning/11_v2_f32/matmul-f32-profile/summary.csv)、[H1计划](../results/learning/11_v2_f32/matmul-h1-plan.json)、[H1指标](../results/learning/11_v2_f32/matmul-h1-profile-summary.csv)、[H2计划](../results/learning/11_v2_f32/matmul-h2-plan.json)、[H2汇总含SASS与配对结果](../results/learning/11_v2_f32/matmul-h2-summary.json)、[H2指标](../results/learning/11_v2_f32/matmul-h2-profile-summary.csv)。

## 4. ReduceSum案例一：同步减少，为什么长行没有明显提速

任务是每行求和，例如`[1,2,3,4]→10`。历史FP32候选把共享内存树形归约改成warp shuffle。block=256时，源码级块屏障9→1，共享存储1024→128 B。

| 历史批次，正常Event μs | 共享树基线 | warp候选 | 现象 |
| --- | ---: | ---: | --- |
| `[512,4096]` | 4.129 | 4.097 | 接近持平 |
| `[4096,256]` | 6.198 | 4.157 | 约1.49倍 |

**事后解释猜想：**长行还有持续加载和局部累加，减少最终归约同步未必能缩短主要执行路径；短行、多行时分工结构不同，收益也不同。

实际只对本节的`[512,4096]`采了代表ncu：barrier比值2.309→2.557，long-scoreboard比值38.150→50.677，实际occupancy 47.40%→47.48%。因此“源码屏障少→硬件同步等待必然下降→一定快”的推断被这个用例否定。等待比值也受归一化分母及调度影响，不能只因比值升高就说实际等待纳秒增加了同样比例。

**结论：**长行持平有实际测速与Profile记录；但`[4096,256]`的1.49倍收益尚没有本批同形状Profile因果确认。不能拿长行Profile解释短行收益。进一步验证应在短行形状单独采集，两种形状分别分析；本文没有新跑。

源码：[reduce_sum_kernel / reduce_sum_warp_kernel](../exercises/cuda_ops.cu)。证据：[历史逐形状与逐版本汇总](../results/learning/10_operator_comparison/rtx5090/summary.csv)、[历史Profile汇总](../results/learning/10_operator_comparison/rtx5090/profile-summary.csv)。

## 5. ReduceSum案例二：并行度提高了，为什么2段/4段反而更慢

这是后续独立实验，仍为FP32，但输入集合与计时协议不同，不能和上一节拼成同一批排名。

**写核前Profile：**R05 `[1,4097]`基线只有1个block，R06 `[128,4097]`有128个block。**事前假设：**每行分成2段或4段，可增加block数，缩短各block负责的区间；但需要保存部分和、第二次启动和合并，可能抵消收益。该权衡在[实验计划](../results/learning/11_v2_f32/reduce-split-plan.json)里保留。

教学例子：`[1,2,3,4,5,6,7,8]`直接求和为36。2段先求10、26再合并；4段先求3、7、11、15再合并。工人更多，交接也更多。

| 候选准备批次，完整wall μs | 原1段 | 2段 | 4段 |
| --- | ---: | ---: | ---: |
| R05 `[1,4097]` | 4.123 | 4.279 | 4.270 |
| R06 `[128,4097]` | 4.140 | 6.249 | 6.249 |

本表使用与分段Profile相应的候选准备批次，不混入随后Agent开发批次的4.139/6.248等数字。8形状全部保留，R06约慢51%。

**看到退化后，检验两种解释：**一是“分段根本没有提高并行程度”；二是“并行程度提高了，但新增工作抵消了收益”。改核后ncu观测如下：

| R06实现/阶段 | 实测block数 | 活跃warp指标 | 每次完整调用的实际核结构 |
| --- | ---: | ---: | --- |
| 原1段 | 128 | 16.40% | 1个求和kernel |
| 2段partial | 256 | 24.63% | partial后还要merge，共2个kernel |
| 2段merge | 128 | 15.47% | 合并2个部分和 |
| 4段partial | 512 | 46.50% | partial后还要merge，共2个kernel |
| 4段merge | 128 | 15.49% | 合并4个部分和 |

R06临时partial数组2段1024 B、4段2048 B，正常调用需分配partial和输出。Profile确认了第二次核执行与第一阶段指标提升；源码确认新增部分和读写及临时分配。**“没有增加block并行度”与实际观测不符；“新增交接工作可能抵消收益”得到结构性支持。**

尚未精确确认的是：第二次启动、合并计算、临时区读写、分配和包装各贡献多少退化。没有同一完整调用边界的成本隔离实验，不能写成“51%的退化全部是启动开销”。ncu捕获有16次replay，也不能把两个采集核时间相加替代正常wall。

**结论：**候选都通过19组检查及相应Sanitizer，但本轮更慢，保留1段。后续Agent两轮选2段、4段仍较慢，是开发反馈闭环的证据，不是新的瓶颈分解。

**11月28日新增204阶段补测：**原源码/输入三版通过57项检查，Nsys匹配180次完整调用、300个核区间。R06第一阶段1段2.016 μs、4段2.120 μs，另有1.167 μs合并；R07第一阶段3.861→1.960 μs，计入合并后核执行合计仍省约20%，但本批正常wall为5.148→9.061 μs。原202表与本批分别登记，不能混合分账；204的NCU因计数器权限不足失败，等待指标继续引用原202记录。各阶段数据、源码、原始计时及测量边界见[阶段补测](../results/learning/11_v2_f32/reduce-split-profile/retests/stage-timeline-20261128/README.md)。

源码：[分段两个核](../exercises/reduce_sum_split.cu)、[检查与计时入口](../operator_bench/reduce_split_f32.py)。证据：[改核前作业](../results/learning/11_v2_f32/reduce-split-profile/before-jobs.json)、[原始Profile](../results/learning/11_v2_f32/reduce-split-profile/)、[分段汇总](../results/learning/11_v2_f32/reduce-split-summary.json)。

## 6. Softmax：同步优化确实有收益，但没有消除重复读与指数重算

本节是历史FP16输入/输出、FP32统计的基线与修复后warp版本。对一行先找最大值，再算指数和，最后写概率；如`[0,0]→[0.5,0.5]`。

| 历史批次，正常Event μs | 共享树基线 | warp候选 | 现象 |
| --- | ---: | ---: | --- |
| `[512,4096]` | 8.220 | 6.206 | 约1.32倍 |
| `[128,1024]` | 4.100 | 4.096 | 接近持平 |

**事后解释猜想：**把warp内部的共享树合并改成寄存器shuffle，减少跨线程块屏障与共享存储，可能解释部分提速。

同形状`[512,4096]`的证据如下：

| 证据 | 基线 | warp | 能支持什么 |
| --- | ---: | ---: | --- |
| 源码级block屏障，block=256 | 18次 | 修复后5次 | 确实改变同步结构 |
| 用户共享存储 | 2048 B | 128 B | 共享数据规模缩小 |
| ncu寄存器/线程 | 32 | 28 | 编译资源也发生变化 |
| barrier等待比值 | 0.736 | 0.456 | 同步等待指标降低 |
| long-scoreboard比值 | 5.181 | 5.814 | 并非所有等待都改善 |

**判断：**正常提速与同步指标下降相互支持，但多个因素同时变化，不能算出“节省的2.014 μs全部来自同步”。源码仍有三个输入读取阶段，求和与输出阶段仍分别计算指数；不能把本次成果称为“缓存输入、消除指数重算”。这些只能作为未来假设。

这里还做过重要的正确性纠偏：早期warp普通检查通过，但racecheck报告4条竞争；所有warp读完行最大值之前，共享区可能已被复用。增加“读完才能覆盖”的块屏障后再验证、测速。**5次屏障是修复后的版本，不能为速度删掉必要屏障。** racecheck属于正确性工具，不是性能Profile。

源码：[softmax_kernel / softmax_warp_kernel](../exercises/advanced_cuda.cu)。证据：[历史Profile汇总](../results/learning/10_operator_comparison/rtx5090/profile-summary.csv)、[修复后racecheck摘要](../results/learning/10_operator_comparison/rtx5090/racecheck-native.log)。新版FP32 Softmax的19组检查、8形状测速与本轮R04/R06性能Profile单列在第14节，不承接本节旧FP16收益。

## 7. RMSNorm：为什么改成shuffle后几乎不变快

历史FP16输入/输出、FP32统计。RMSNorm先统计平方和，再缩放各元素并乘gamma。候选同样把共享树归约改成warp归约。

**测速现象：**`[512,4096]`基线/warp都是6.212 μs；`[32,8192]`为8.253/8.255 μs（历史Event），整体接近持平。

**事后解释猜想：**减少最终归约同步，只优化了总工作中的一部分。输入加载、gamma加载、平方累加和归一化写回仍在，因此可能改善同步指标却无法明显缩短完整调用。

| `[512,4096]`证据 | 基线 | warp |
| --- | ---: | ---: |
| 源码级block屏障 | 9次 | 2次 |
| 用户共享存储 | 1024 B | 128 B |
| barrier等待比值 | 0.529 | 0.332 |
| long-scoreboard比值 | 29.905 | 31.431 |
| 寄存器/线程 | 26 | 26 |
| 实际occupancy | 47.21% | 46.15% |

**判断：**同步相关指标确实改善，完整调用却未提速，说明不能再坚持“同步减少必然明显变快”。剩余数据依赖等待值得继续查，但long-scoreboard不只代表DRAM，不能直接认定“gamma读取占主要时间”或“显存带宽已满”。还需在同形状补充缓存/加载和指令层实验；本文没有执行这些新实验。

这与Softmax不矛盾：Softmax本次基线有两次归约，源码18次屏障；RMSNorm是一次归约，基线9次。工作组成不同，优化同类步骤也可以有不同收益。该源码差异能帮助理解，但不是精确耗时归因。

源码：[rmsnorm_kernel / rmsnorm_warp_kernel](../exercises/advanced_cuda.cu)。证据：[历史结果与解释](算子基线与优化实测报告.md)、[Profile汇总](../results/learning/10_operator_comparison/rtx5090/profile-summary.csv)。新版FP32 RMSNorm的20组检查、测速和新补R04/R06性能Profile见第14节，数值身份与旧版分开。

## 8. Add+ReLU：融合为什么有效，证据能确认到哪里

任务为`y=max(a+b,0)`。分离参考先产生中间结果`t=a+b`，再做`relu(t)`；融合候选在同一线程算完相加与截断，直接输出y。

| 历史批次，正常Event μs | PyTorch分离参考 | 自写融合 |
| --- | ---: | ---: |
| `N=1048576` | 8.189 | 4.090 |
| `N=1003` | 5.652 | 2.593 |

**事后解释猜想：**减少一次kernel启动和中间数组的写回/读取，有助于缩短完整调用。

**验证：**nsys在代表`N=1048576`实际看到参考每次2个kernel，融合每次1个；源码没有全局中间t。按FP32元素估算，分离逻辑访问为`读a+b 8N + 写t 4N + 读t 4N + 写y 4N = 20N B`；融合为`8N + 4N = 12N B`。这只是源码逻辑字节数，硬件缓存和事务会影响真实DRAM访问。

融合核ncu记录16寄存器、occupancy 80.09%、DRAM吞吐57.06%。本批参考只采了nsys，没有对应参考ncu计数，所以不能据此宣称“实测DRAM流量恰好减少40%”，也无法将总收益精确分成启动与读写两份。

**结论：**减少启动已由时间线确认，消除中间量由源码支持，8形状正常测速均观察到收益。它是融合有效的实例，参考仍是指定的PyTorch分离表达式，不代表超越所有成熟融合库。

源码：[add_relu_kernel](../exercises/cuda_ops.cu)。证据：[历史逐版本汇总](../results/learning/10_operator_comparison/rtx5090/summary.csv)、[Profile汇总含参考启动数](../results/learning/10_operator_comparison/rtx5090/profile-summary.csv)。当前v2.0批次另有8形状F32记录，本节Profile仍按历史采集身份引用。

## 9. ReLU：候选大输入变慢，但现有Profile没有证实原因

补充任务只做`y=max(x,0)`，没有新增独立算法优化。比较PyTorch与每线程一个元素的自写核：

| 历史批次，正常Event μs | PyTorch | 自写CUDA | 现象 |
| --- | ---: | ---: | --- |
| `N=1048576` | 4.077 | 4.094 | 接近持平 |
| `N=4194304` | 8.221 | 10.262 | 自写较慢 |

**可检验猜想：**大输入下，标量访问和厂商向量化路径、访存事务/指令组织的差异可能影响性能。

**实际已有证据：**nsys在`N=1048576`看到两侧各1个kernel；参考kernel名称含`vectorized_elementwise_kernel`，自写源码按单元素处理；自写核ncu记录occupancy 74.89%、DRAM吞吐44.47%、long-scoreboard比值59.389。

**证据缺口：**这个Profile对应的是接近持平的1048576，不是出现退化的4194304，且本批参考没有对应ncu。kernel名字也不是向量化导致提速的因果证明。不能将这些数据拼成“大N已确诊访存瓶颈”。

要验证该猜想，应在4194304分别采两侧相同范围，再以保持数值/边界正确的向量化候选作干预并正常复测。**这部分是尚未执行的验证建议。**

源码：[relu_kernel](../exercises/cuda_ops.cu)。证据：[历史汇总](../results/learning/10_operator_comparison/rtx5090/summary.csv)、[Profile汇总](../results/learning/10_operator_comparison/rtx5090/profile-summary.csv)。

## 10. 另外三项：补采之前的阶段线索与后续验证

本节保留补采前根据独立阶段wall提出的线索；当时已完成正确性和Sanitizer，但缺性能Profile。现已在第14节补上3形状双方完整采集，表中的“尚无”只描述补采前状态。保留这段推理，是为了展示“先提出优先分析阶段，再用同调用范围验证”的过程。

| 任务与代表形状 | 当前正常wall观测，μs | 可以提出的下一猜想 | 当前证据边界 |
| --- | --- | --- | --- |
| LayerNorm R04 `[128,1024]` | 候选4.213，参考5.066 | 均值/方差归约、同步及读写可能影响执行；先看实际核结构 | 尚无本版本性能nsys/ncu，不能确认哪个环节占主导 |
| MatMul+Bias+SiLU G06 `(128,1024,128)` | 完整候选32.792，参考40.741 | 候选MatMul阶段值得优先分析 | 独立阶段计时有线索，尚无本版本性能Profile |
| Residual+RMSNorm R06 `[128,4097]` | 完整候选8.351，参考43.100 | 第二段归一化值得优先分析 | 同上，未完成融合及资源瓶颈验证 |

### 10.1 MatMul+Bias+SiLU的阶段线索

当前是三核分离基线：MatMul→FP16 C→Bias→FP16 D→SiLU→FP16 Y。G06独立阶段候选/参考wall如下：

| 独立阶段 | 候选 μs | 参考 μs |
| --- | ---: | ---: |
| MatMul→C | 28.402 | 14.917 |
| Bias→D | 2.497 | 11.871 |
| SiLU→Y | 2.394 | 11.375 |

候选MatMul阶段明显较大且慢于自身阶段参考，是合理的优先Profile入口；完整路径仍比规定的分步参考快，两者并不矛盾。**28.402/32.792不能作为完整调用中MatMul的时间占比**，因为独立阶段各自重新经过包装、校验与分配，边界不同，不能简单加总。参考含规定转换与舍入，不是最快融合库。

### 10.2 Residual+RMSNorm的阶段线索

当前是两核分离基线：残差相加→FP16 U→FP32统计/缩放→FP16 Y。R06独立残差段候选2.560 μs，独立RMSNorm段6.252 μs。由此可以优先分析第二段，不能宣称“6.252/8.351约75%的完整时间都在RMSNorm”。

未来融合必须保留F16-RND-v1规定的舍入点。例如FP16在2048附近不能表示2049，`2048+1`在U处存回FP16会变成2048；一直保留FP32的2049继续归一化，会改变计算契约。先把答案定义对，再比较融合速度。

源码：[独立任务实现](../exercises/advanced_f32_cuda.cu)、[正式参考表达式](../operator_bench/advanced_f32_reference.py)。证据：[LayerNorm R04](../results/learning/11_v2_f32/layernorm-r04.json)、[MatMul+Bias+SiLU G06含stage_timings](../results/learning/11_v2_f32/matmul-bias-silu-g06.json)、[Residual+RMSNorm R06含stage_timings](../results/learning/11_v2_f32/residual-rmsnorm-r06.json)。

## 11. 最后把“猜想有没有被证实”放到一张表

| 案例 | 原因猜想 | 证据回应 | 当前可写的结论 |
| --- | --- | --- | --- |
| MatMul H1适配变慢 | 加载/索引改写影响编译组织 | Profile不支持简单bank冲突/占用率下降归因；SASS变化、H2恢复及复测形成闭环 | 适配额外代价得到较强支持，未精确分到每条指令 |
| MatMul H2 BK32 | 更长K批次减少循环与同步 | G06等待指标改善，正常配对与确认提速；其他形状不普遍有效 | 仅G06局部收益获确认，非通用最优 |
| ReduceSum共享树→warp | 减少屏障应该让所有形状快 | 长行barrier比值没降、正常时间持平，短行另有收益 | 否定“一定快”，短行原因仍需同形状采集 |
| ReduceSum 1→2/4段 | 更多block可能提速，交接代价可能抵消 | 并行指标提高、两核和临时区存在，完整调用退化 | 结构权衡获支持，退化各项成本尚未定量隔离 |
| 旧Softmax warp | 少同步有助提速 | 同形状同步指标下降、正常时间下降 | 支持此优化方向，不能唯一归因或套用新FP32 |
| 旧RMSNorm warp | 同步之外还有较大代价 | 同步指标改善，其他依赖等待仍在，正常调用持平 | 同步优化不足以带来明显总体收益，具体加载来源未锁定 |
| Add+ReLU融合 | 少启动、少中间量有帮助 | nsys确认2→1，源码无全局中间量，正常测速更快 | 执行结构得到确认，收益分账未完成 |
| ReLU大N退化 | 标量/向量化和访存组织可能有差异 | 现有Profile形状不对应退化形状，参考ncu缺失 | 原因未证实，不能写成已定位 |
| LayerNorm与两项复杂任务 | 归约或特定阶段值得优先分析 | 此表原记录时仅有正常/阶段测速；第14节已补完整Profile | 复杂任务优先阶段得到支持；各资源代价的唯一归因仍待进一步干预 |

因此阅读实验记录时，分别问：**现象测到了吗？解释能被检验吗？证据对应同一版本和形状吗？改动后正常速度真的改善了吗？** “没提速”与“猜想被反驳”都是有效学习成果。

## 12. Agent结果补齐：Qwen究竟选了什么，效果怎样

前面的内核实验回答“哪个版本更快、为什么可能更快”；Agent实验回答“模型能否在规定预算内提出参数、调用真实工具、接收反馈，并保留最好正确版本”。上一版本文侧重内核Profile，没有集中列出Agent结果，本节补齐；原始轨迹并非没有运行。

模型为 **Qwen3.8-Flash-Next**，temperature=0.7、max_tokens=1024、关闭思考。当前只选择已经审阅的BK或splits参数，不能提交任意CUDA代码。本轮未新增Profile采集；已有Profile/SASS来自候选开发，不能改标为Agent新采集，更不能把模型的解释自动当成Profiler结论。

![Qwen两项任务真实开发结果](figures/agent-dev-results.png)

图中大于1表示相对本轮自写起点较快；MatMul左图是逐形状比值，ReduceSum右图是两目标形状的几何平均评分，两种柱子不能当作同一形状比较。[直接打开Agent结果图](figures/agent-dev-results.png)。

### 12.1 MatMul：选择BK32，目标评分约1.123

起点为H2修复后的row-BK16，只允许选择BK16/32，固定BM=BN=16、block=256。本轮重新测量起点，Qwen读取本轮基线后选BK32；剩余新值只有这一个，实际只需1次决策。

| 形状ID | `(M,K,N)` | 本轮BK16 wall μs | 模型选择BK32 wall μs | 基线/候选 |
| --- | --- | ---: | ---: | ---: |
| G01 | `(16,32,24)` | 2.594 | 2.635 | 0.984700 |
| G02 | `(17,33,19)` | 2.639 | 2.625 | 1.005219 |
| G03 | `(64,64,64)` | 4.134 | 2.694 | 1.534556 |
| G04 | `(128,256,64)` | 6.267 | 6.210 | 1.009152 |
| G05 | `(64,256,128)` | 6.269 | 6.213 | 1.009110 |
| G06 | `(128,1024,128)` | 20.564 | 16.449 | 1.250187 |
| G07 | `(127,257,129)` | 6.283 | 6.224 | 1.009536 |
| G08 | `(256,512,256)` | 12.416 | 12.693 | 0.978183 |

两个BK均完整检查18组用例、测全部8形状，保存16份报告/5280行CSV。评分只取预先指定G06/G07的wall比值几何平均，为`1.123436`；对应综合时延变化约`1-1/1.123436=11.0%`，不代表每个形状都快11%。G01/G08退化保留，默认CUDA入口未全局改为BK32。

模型原理由提到“BK32提高算术强度、减少相对共享读写开销”。这仍需核对：固定BM/BN时，可整除完整K上的理想全局加载/FMA比例不会因BK翻倍自动提高；源码直接确认的是循环和同步减少、共享内存翻倍。已有H2的G06配对确认支持局部收益，但本次Agent各BK是先后两批测量，并非新增直接交错确认。

### 12.2 ReduceSum：两轮收到真实反馈，最终保留1段

只允许splits=1/2/4，起点1段。每个配置检查19例、测全部8形状；评分取R05/R06。两轮实际轨迹为：

| 顺序 | 模型当时可见的信息 | 选择 | R05 wall μs | R06 wall μs | 评分 | 最后保留 |
| --- | --- | --- | ---: | ---: | ---: | --- |
| 起点 | 本轮8形状基线 | 1段 | 4.093 | 4.139 | 1.000000 | 1段 |
| 第1轮 | 本轮基线与任务约束 | 2段 | 4.241 | 6.248 | 0.799535 | 1段 |
| 第2轮 | 基线＋第1轮完整真实反馈 | 4段 | 4.262 | 6.248 | 0.797676 | 1段 |

第2次请求确实带有第1轮的8形状结果、输入标识和评分；原始回复引用了4.24对4.09、6.25对4.14 μs等退化观测。第二轮不是预先写死的假反馈，也不是旧记录回放。24份正常报告和7920行CSV是本次开发联调的新执行。

本次全部8形状的正常完整wall如下，单位μs，保留所有退化：

| 形状 | 原1段基线 | 第1轮2段 | 第2轮4段 |
| --- | ---: | ---: | ---: |
| R01 `[4,64]` | 2.511 | 4.233 | 4.261 |
| R02 `[3,33]` | 2.465 | 4.246 | 4.237 |
| R03 `[2,1003]` | 2.528 | 4.233 | 4.248 |
| R04 `[128,1024]` | 2.576 | 4.254 | 6.242 |
| R05 `[1,4097]` | 4.093 | 4.241 | 4.262 |
| R06 `[128,4097]` | 4.139 | 6.248 | 6.248 |
| R07 `[4,16384]` | 6.199 | 6.242 | 6.248 |
| R08 `[256,256]` | 2.516 | 6.082 | 6.246 |

模型把约2.5 μs完整wall解释为“启动开销”，以及把退化解释为“启动成本超过并行收益”，都还没有相应成本分解证实。工具真实结果支持“2段/4段更慢、保留1段”，不支持把模型给出的全部原因照抄成事实。第二轮只剩4段一个合法新值，也不足以证明模型有更好的搜索策略。

### 12.3 运行成本也要报告，不能只看最快核

| 成本，秒 | MatMul live | ReduceSum两轮live |
| --- | ---: | ---: |
| 重新评估基线的工具成本 | 11.309 | 10.593 |
| 新候选工具成本合计 | 11.251 | 21.441 |
| 模型HTTP调用合计 | 5.002 | 18.484 |
| 编排总墙钟 | 27.564 | 50.523 |

工具成本包含进程启动、编译/加载、正确性与正常测速，不是kernel时延；模型耗时也不计入单次算子wall。Agent是否划算，需要把搜索成本和部署后节约的调用时间一起看。

**目前证明了什么：**真实模型调用、合法参数检查、实际工具测量、反馈进入下一轮、失败/退化保留和回退能够工作。**尚未证明什么：**优于固定策略、未见形状泛化、完整Profile驱动源码优化能力。共同条件已准备，四组新的fixed/live公平对照尚未执行；本节不能作为这四组对照的替代。

证据：[MatMul原始轨迹](../results/learning/11_v2_f32/matmul-agent-dev.json)、[MatMul核对汇总](../results/learning/11_v2_f32/matmul-agent-integration-summary.json)、[ReduceSum原始轨迹](../results/learning/11_v2_f32/reduce-agent-dev.json)、[ReduceSum核对汇总](../results/learning/11_v2_f32/reduce-agent-integration-summary.json)。各轨迹的artifact目录含逐形状JSON/CSV/输入及源码快照，完整明细见[当前证据README](../results/learning/11_v2_f32/README.md)。

## 13. 原始证据怎样找，以及当前只读哪一个案例

| 想核对什么 | 入口 |
| --- | --- |
| 历史六类算子的完整8形状数据、旧MatMul额外形状 | [历史报告](算子基线与优化实测报告.md)、[逐版本summary.csv](../results/learning/10_operator_comparison/rtx5090/summary.csv) |
| 历史代表形状的启动数、资源与等待原字段 | [profile-summary.csv](../results/learning/10_operator_comparison/rtx5090/profile-summary.csv)、[原始采集目录](../results/learning/10_operator_comparison/rtx5090/profile/) |
| 当前FP32、复杂任务、H1/H2、分段全部记录 | [v2.0证据README](../results/learning/11_v2_f32/README.md)，同前缀JSON/CSV与源码快照 |
| Qwen两项任务逐轮决策、全部形状结果、成本 | 本文第12节；[MatMul轨迹](../results/learning/11_v2_f32/matmul-agent-dev.json)、[ReduceSum轨迹](../results/learning/11_v2_f32/reduce-agent-dev.json) |
| 一次只采一种实现的工具代码 | [profile_one.py](../exercises/profile_one.py)、[分段入口](../operator_bench/reduce_split_f32.py) |
| 两个版本直接配对而非各自对PyTorch | [matmul_bk_compare.py](../exercises/matmul_bk_compare.py) |

**当前一个阅读任务：**先读第3节MatMul，尝试用自己的话回答：“BK16参数没变，为什么还必须测适配版本？为什么bank冲突计数为0，反而对定位原因有帮助？” 对照源码看懂这一条闭环，再进入下一算子；本轮不新增手动运行命令。

这些案例对应v6基础算子与机理预实验、融合分离基线以及Profile驱动Agent的准备。现有Qwen开发live主要是在白名单里选择BK或splits，尚不能称为完整的Profile驱动源码生成Agent。迁移DCU/BW1000后，需重新编译、验证同一输入/数值契约、正常计时，并核实hipprof实际提供的字段；CUDA上的warp、block、等待指标和性能数字不能直接当作目标设备事实。容差校准、共同冻结与新fixed/live对照仍按既有任务记录推进。

## 14. 当前数值版本补采：六项任务的完整测速与Profile闭环

本节为2026-11-25后续补采：6项任务、15个任务—形状组合，新增15份3轮正常报告、30份nsys、30份ncu。各Profile均成对覆盖当前候选与规定参考，复杂任务捕获完整调用中的全部kernel。原8任务全形状benchmark已存在，本轮只复测选定形状，不改标或覆盖旧记录。

正常完整CSV共4950行，复杂任务独立阶段CSV另4950行，合计9900行；60份Profile元数据逐项核对输入字节哈希及源码身份。148项202回归通过。本轮不修改CUDA核、不请求模型、不运行DCU，也不宣称完成新优化候选。

### 本轮正常测速与实际启动数

下表wall单位μs，来自正常测量；kernel数量来自独立nsys捕获的5次调用。“参考/候选”是本次观测比值，不代表独立晋升确认或优于最优融合库。

| 任务 | 形状ID与规模 | 候选wall | 参考wall | 参考/候选 | kernel数 候选/参考 | 原始记录 |
| --- | --- | ---: | ---: | ---: | --- | --- |
| Softmax | R04 `(128, 1024)` | 4.149 | 4.153 | 1.001 | 1/1 | [正常JSON](../results/learning/11_v2_f32/softmax-current-profile/normal-r04.json) / [Profile汇总](../results/learning/11_v2_f32/softmax-current-profile/summary.json) |
| Softmax | R06 `(128, 4097)` | 4.236 | 4.165 | 0.983 | 1/1 | [正常JSON](../results/learning/11_v2_f32/softmax-current-profile/normal-r06.json) / [Profile汇总](../results/learning/11_v2_f32/softmax-current-profile/summary.json) |
| RMSNorm | R04 `(128, 1024)` | 4.161 | 18.119 | 4.355 | 1/6 | [正常JSON](../results/learning/11_v2_f32/rmsnorm-current-profile/normal-r04.json) / [Profile汇总](../results/learning/11_v2_f32/rmsnorm-current-profile/summary.json) |
| RMSNorm | R06 `(128, 4097)` | 6.229 | 22.618 | 3.631 | 1/6 | [正常JSON](../results/learning/11_v2_f32/rmsnorm-current-profile/normal-r06.json) / [Profile汇总](../results/learning/11_v2_f32/rmsnorm-current-profile/summary.json) |
| LayerNorm | R01 `(4, 64)` | 4.152 | 4.995 | 1.203 | 1/1 | [正常JSON](../results/learning/11_v2_f32/layernorm-current-profile/normal-r01.json) / [Profile汇总](../results/learning/11_v2_f32/layernorm-current-profile/summary.json) |
| LayerNorm | R02 `(3, 33)` | 4.150 | 6.135 | 1.478 | 1/2 | [正常JSON](../results/learning/11_v2_f32/layernorm-current-profile/normal-r02.json) / [Profile汇总](../results/learning/11_v2_f32/layernorm-current-profile/summary.json) |
| LayerNorm | R04 `(128, 1024)` | 4.218 | 5.010 | 1.188 | 1/1 | [正常JSON](../results/learning/11_v2_f32/layernorm-current-profile/normal-r04.json) / [Profile汇总](../results/learning/11_v2_f32/layernorm-current-profile/summary.json) |
| MatMul+Bias+SiLU | G01 `(16, 32, 24)` | 6.399 | 38.397 | 6.001 | 3/12 | [正常JSON](../results/learning/11_v2_f32/matmul-bias-silu-current-profile/normal-g01.json) / [Profile汇总](../results/learning/11_v2_f32/matmul-bias-silu-current-profile/summary.json) |
| MatMul+Bias+SiLU | G02 `(17, 33, 19)` | 8.304 | 41.300 | 4.973 | 3/13 | [正常JSON](../results/learning/11_v2_f32/matmul-bias-silu-current-profile/normal-g02.json) / [Profile汇总](../results/learning/11_v2_f32/matmul-bias-silu-current-profile/summary.json) |
| MatMul+Bias+SiLU | G06 `(128, 1024, 128)` | 32.774 | 40.461 | 1.235 | 3/13 | [正常JSON](../results/learning/11_v2_f32/matmul-bias-silu-current-profile/normal-g06.json) / [Profile汇总](../results/learning/11_v2_f32/matmul-bias-silu-current-profile/summary.json) |
| Residual+RMSNorm | R01 `(4, 64)` | 4.352 | 40.076 | 9.208 | 2/13 | [正常JSON](../results/learning/11_v2_f32/residual-rmsnorm-current-profile/normal-r01.json) / [Profile汇总](../results/learning/11_v2_f32/residual-rmsnorm-current-profile/summary.json) |
| Residual+RMSNorm | R02 `(3, 33)` | 4.403 | 39.637 | 9.002 | 2/13 | [正常JSON](../results/learning/11_v2_f32/residual-rmsnorm-current-profile/normal-r02.json) / [Profile汇总](../results/learning/11_v2_f32/residual-rmsnorm-current-profile/summary.json) |
| Residual+RMSNorm | R06 `(128, 4097)` | 8.359 | 43.107 | 5.157 | 2/13 | [正常JSON](../results/learning/11_v2_f32/residual-rmsnorm-current-profile/normal-r06.json) / [Profile汇总](../results/learning/11_v2_f32/residual-rmsnorm-current-profile/summary.json) |
| Add+ReLU | A04 `(1003,)` | 2.418 | 5.319 | 2.200 | 1/2 | [正常JSON](../results/learning/11_v2_f32/add-relu-current-profile/normal-a04.json) / [Profile汇总](../results/learning/11_v2_f32/add-relu-current-profile/summary.json) |
| Add+ReLU | A08 `(1048576,)` | 4.148 | 8.281 | 1.997 | 1/2 | [正常JSON](../results/learning/11_v2_f32/add-relu-current-profile/normal-a08.json) / [Profile汇总](../results/learning/11_v2_f32/add-relu-current-profile/summary.json) |

### 逐项解释：现象、猜想、证据与下一步

**Softmax/F32-v1。** 两侧均1个kernel，因此“候选因融合减少启动而快”不适用于本次比较。R04正常wall约4.149/4.153 μs；R06约4.236/4.165 μs，约1.7%的差异未校准噪声且无独立确认，不判稳定收益或退化。R06候选256线程，参考1024线程，寄存器30/36，活跃warp约16.49%/64.39%；候选long-scoreboard/barrier比值约3.957/1.137，参考约8.644/3.500。参考的等待比值反而更高，但nsys核时间较短（4.435对2.726 μs），说明这些比值不能直接当成耗时排序。当前源码仍是树形归约和多个读取阶段；减少屏障或保存中间值可以作为下一假设，尚未改核验证。

**RMSNorm/F32-v1。** 规定分步参考实际6核，候选1核；两形状正常参考/候选约4.355和3.631。时间线确认工作合并，支持减少启动与中间结果的结构解释，但没有把总收益精确分账。候选R04→R06从1024列到4097列，long-scoreboard比值约13.444→28.571、正常wall约4.161→6.229 μs，说明长行的数据依赖与串行累加值得继续研究；这是跨形状观察，不是单因素因果实验。本轮直接参考包含6次运算调用，不能把观测加速解读为战胜成熟单核RMSNorm。

**LayerNorm/F32-v1。** 候选3形状均1核；参考R01/R04为1核，R02为2核（统计→输出）。R01/R04正常候选wall较低，但nsys核累计时间反而分别为2.298对1.837、3.232对2.938 μs。因此本批不能说“自写GPU核本身更快”；主机包装、提交及测量环境差异还需进一步隔离，不得把两批wall减去Profiler核时间作为精确开销。R02减少启动的结构猜想获支持；R01/R02只3—4个block，数据规模很小，不能从极低DRAM吞吐推成显存带宽瓶颈。

**MatMul+Bias+SiLU/F16-RND-v1。** 候选实际3核，参考按形状12/13/13核，包含转换和规定舍入。G06中候选MatMul为朴素逐输出累加，64个block、40寄存器，long-scoreboard约14.920，DRAM吞吐约0.444%。数据依赖等待与较小网格是后续线索，低吞吐不支持“DRAM带宽已满”。下面同一次nsys统计已把MatMul标成主要GPU核阶段；后续应先改善该计算组织，再考虑融合，不能只凭完整wall较小称为MatMul核优于库实现。

**Residual+RMSNorm/F16-RND-v1。** 候选2核、参考13核；R06候选归一化128个block，活跃warp约15.54%、long-scoreboard约25.642、barrier约0.883，参考路径仍有多次转换和中间运算。同一次nsys的归一化阶段约占候选GPU核累计时间75%，因此它是优先研究阶段；不能据此声称剩余25%都是启动开销。融合必须保留U的FP16舍入。

**Add+ReLU/F32-v1。** 已补当前seed2026输入的双方nsys和ncu：候选1核、参考2核。A04候选4个block，A08为4096个；A08候选DRAM吞吐约57.29%，long-scoreboard约101.05。这个等待比值超过100，本身就说明它不是时间百分比。融合少一次启动、源码少全局中间量，正常wall约有2倍观测收益；本轮没有完成真实DRAM字节净减少量或启动/访存收益分解。

### 现在能回答“哪段花时间”：同一次nsys内核分解

以下按每次调用列平均GPU核时长，单位μs。占比分母是同一捕获范围内该候选所有kernel累计时间，**不是完整wall，不是计算/访存时间比例**；nsys与正常测速独立，不能互相相减计算开销。

| 任务/形状 | 阶段 | GPU核时间/调用 | 占该候选GPU核累计时间 |
| --- | --- | ---: | ---: |
| MatMul+Bias+SiLU G01 | `matmul_to_half_kernel` | 1.459 | 45.51% |
| MatMul+Bias+SiLU G01 | `add_bias_to_half_kernel` | 0.896 | 27.94% |
| MatMul+Bias+SiLU G01 | `silu_half_kernel` | 0.851 | 26.55% |
| MatMul+Bias+SiLU G02 | `matmul_to_half_kernel` | 1.670 | 48.51% |
| MatMul+Bias+SiLU G02 | `add_bias_to_half_kernel` | 0.890 | 25.84% |
| MatMul+Bias+SiLU G02 | `silu_half_kernel` | 0.883 | 25.65% |
| MatMul+Bias+SiLU G06 | `matmul_to_half_kernel` | 27.263 | 93.96% |
| MatMul+Bias+SiLU G06 | `add_bias_to_half_kernel` | 0.902 | 3.11% |
| MatMul+Bias+SiLU G06 | `silu_half_kernel` | 0.851 | 2.93% |
| Residual+RMSNorm R01 | `rms_norm_half_kernel` | 1.568 | 66.03% |
| Residual+RMSNorm R01 | `residual_add_half_kernel` | 0.806 | 33.97% |
| Residual+RMSNorm R02 | `rms_norm_half_kernel` | 1.606 | 66.05% |
| Residual+RMSNorm R02 | `residual_add_half_kernel` | 0.826 | 33.95% |
| Residual+RMSNorm R06 | `rms_norm_half_kernel` | 5.280 | 74.93% |
| Residual+RMSNorm R06 | `residual_add_half_kernel` | 1.766 | 25.07% |

G06 MatMul约93.96%，R06归一化约74.93%，使此前仅凭独立阶段wall提出的“优先分析哪段”获得同调用范围的支持。小形状G01的MatMul仅约45.51%，说明“总是先优化矩阵乘”也不能无条件推广。

### 采样范围、核对与未完成事项

每个正常观测沿用对应原评价器：3轮、每轮20次预热、50个独立Event、5组×50次wall。Softmax等5项使用原逐对交错计时；Add+ReLU保留原按轮切换先后顺序的协议，未悄悄改计时器。编译、输入生成与搬运、全用例检查、Profiler均不进入正常区间。Profile从已保存CPU输入加载并按生成规则校验字节，FP32禁止TF32/autocast，F16-RND保留规定舍入点。

nsys每配置捕获5次完整调用；ncu每配置捕获1次完整调用，未限制只采第一核。本轮导出以原始字段/单位保存：例如2.048 Kbyte不能误写成2.048 B。ncu逐核启动数与nsys每次调用启动数核对一致；重放后的ncu时间不进入正常排名。等待比值不是耗时百分比，占用率不是整卡利用率。

六个结果目录保留哈希清单、源码快照、命令、输入关联、原始CSV与采集报告；569份证据已核对，抽取1599条指标。一次只采一种实现的入口为[profile_weekly.py](../exercises/profile_weekly.py)。

目前8项任务都有各自数值版本的正常benchmark与代表形状Profile。**尚未完成：**所有形状逐一Profile、新FP32 Softmax/RMSNorm/LayerNorm的Profile后改核对照、两项复杂任务高性能融合、ReLU更大N退化的同形状验证、容差校准与共同冻结、四组新fixed/live、DCU两项和个人/同学独立复跑。当前Profile对应v6基础机理与融合分离基线阶段；迁移DCU需重新验证线程/wave映射和hipprof，不能移用CUDA结论。

本轮[148项回归](../results/learning/11_v2_f32/current-profile-regression.log)与[固定/live原条件审计](../results/learning/11_v2_f32/current-profile-conditions-audit.json)通过。**当前一个学习动作：**先看本节Softmax R06，尝试解释为什么参考的等待比值更高、采集核时间更短，而正常wall仍接近。需要手动采集时只执行[证据README末尾的一条Softmax命令](../results/learning/11_v2_f32/README.md#当前只推进一个手动任务)，后续再推进单一改核假设。

## 15. FP32 Softmax：Profile后修改归约，再检查与复测

![FP32 Softmax发现轮与修改后同步指标](figures/softmax-f32-warp.png)

[直接打开本轮对照PNG](figures/softmax-f32-warp.png)。左图是8形状发现轮正常wall比值，右图是R04/R06等待比值，二者不是同一种时间或百分比。

源码入口：[独立FP32 warp内核](../exercises/softmax_f32_warp.cu)、[检查/直接配对/Profile入口](../operator_bench/softmax_warp_f32.py)、[新增测试](../tests/test_softmax_warp_f32.py)。原共享树仍在advanced_f32_cuda.cu，默认入口未改。

2026-11-26完成一个算子的完整闭环：**原基线→已有Profile→归约假设→独立CUDA候选→正确性/并发诊断→直接配对复测→修改后Profile。** 本轮仅Softmax/F32-v1，不修改原FP16版本，也不把旧warp性能移作新证据。原默认实现和fixed/live冻结的19份源码保持原样。

### 先用通俗话解释改了什么

原版256个线程把各自最大值写到共享区，通过8轮二分合并得到行最大值；求和再做一次。候选先让每32个线程在warp内用shuffle交换并合并数值，256线程得到8份局部结果，只把这些结果交给第一个warp合并。输入仍读3遍，指数仍算2遍，没有输入缓存、向量化或减少指数重算。

| 固定block=256的源码工作 | 原共享树基线 | 新warp候选 |
| --- | ---: | ---: |
| 每行block / 线程数 | 1 / 256 | 1 / 256 |
| 输入/统计/输出精度 | FP32 | FP32 |
| 源码级block同步 | 18次 | 4次 |
| 用户共享存储 | 2048 B动态 | 256 B静态 |
| 输入读取阶段 / 指数计算阶段 | 3 / 2 | 3 / 2 |

候选用两个独立共享数组`maxima[32]`和`sums[32]`，分别存最大值和指数和，避免后续阶段覆盖其他warp还没读完的行最大值。这是当前F32候选的选择；旧FP16 warp用复用数组和额外保护屏障，不是同一实现或同一性能记录。

**猜想与预期：**减少块同步与共享归约流量，可能降低barrier等待和核执行时间；但shuffle、寄存器需求、原本仍存在的读取/指数以及完整调用成本可能抵消收益，所以没有预先保证提速。改核前已登记[实验计划](../results/learning/11_v2_f32/softmax-warp-plan.json)，规定8形状发现及R04/R06各一次独立确认，不挑最好轮次。

### 正常完整调用：保留全部8形状结果

下表是基线与候选直接交错配对后的wall，单位μs；每形状3轮，50个独立Event和5组×50次wall分别记录。这里分母是原CUDA基线，不是规范PyTorch。PyTorch用于数值检查，未在本表冒充性能比较对象。

| 形状 | 原基线wall | warp候选wall | 基线/候选 | 观察 | 原始数据 |
| --- | ---: | ---: | ---: | --- | --- |
| R01 `(4, 64)` | 4.136 | 2.558 | 1.616987 | 待独立确认的发现 | [JSON](../results/learning/11_v2_f32/softmax-warp-profile/discovery-r01.json) / [CSV](../results/learning/11_v2_f32/softmax-warp-profile/discovery-r01.csv) |
| R02 `(3, 33)` | 4.134 | 2.580 | 1.602650 | 待独立确认的发现 | [JSON](../results/learning/11_v2_f32/softmax-warp-profile/discovery-r02.json) / [CSV](../results/learning/11_v2_f32/softmax-warp-profile/discovery-r02.csv) |
| R03 `(2, 1003)` | 4.199 | 4.143 | 1.013365 | 接近，不判稳定收益 | [JSON](../results/learning/11_v2_f32/softmax-warp-profile/discovery-r03.json) / [CSV](../results/learning/11_v2_f32/softmax-warp-profile/discovery-r03.csv) |
| R04 `(128, 1024)` | 4.141 | 4.129 | 1.002970 | 接近，不判稳定收益 | [JSON](../results/learning/11_v2_f32/softmax-warp-profile/discovery-r04.json) / [CSV](../results/learning/11_v2_f32/softmax-warp-profile/discovery-r04.csv) |
| R05 `(1, 4097)` | 4.222 | 4.202 | 1.004729 | 接近，不判稳定收益 | [JSON](../results/learning/11_v2_f32/softmax-warp-profile/discovery-r05.json) / [CSV](../results/learning/11_v2_f32/softmax-warp-profile/discovery-r05.csv) |
| R06 `(128, 4097)` | 4.236 | 4.214 | 1.005220 | 接近，不判稳定收益 | [JSON](../results/learning/11_v2_f32/softmax-warp-profile/discovery-r06.json) / [CSV](../results/learning/11_v2_f32/softmax-warp-profile/discovery-r06.csv) |
| R07 `(4, 16384)` | 16.458 | 8.327 | 1.976559 | 待独立确认的发现 | [JSON](../results/learning/11_v2_f32/softmax-warp-profile/discovery-r07.json) / [CSV](../results/learning/11_v2_f32/softmax-warp-profile/discovery-r07.csv) |
| R08 `(256, 256)` | 4.148 | 2.651 | 1.564865 | 待独立确认的发现 | [JSON](../results/learning/11_v2_f32/softmax-warp-profile/discovery-r08.json) / [CSV](../results/learning/11_v2_f32/softmax-warp-profile/discovery-r08.csv) |

R01/R02/R08约1.6倍、R07约1.98倍是发现轮观察，尚无这些形状的独立确认/同形状Profile，不能把后面R04/R06的指标当作它们的直接原因证据，也没有追加测到最好为止。

### 两个预先指定形状的独立确认

| 形状 | 原基线wall μs | warp候选wall μs | 基线/候选 | 结论 |
| --- | ---: | ---: | ---: | --- |
| R04 | 4.142 | 4.075 | 1.016377 | 小差异，不判稳定收益 |
| R06 | 4.231 | 4.219 | 1.002812 | 小差异，不判稳定收益 |

确认是全新进程、同输入、同3轮协议；R04/R06分别只改善约1.6%/0.3%。容差和平台噪声/可靠收益门槛仍未共同冻结，不能把这两个小差异宣布为稳定优化成功。

### 修改后Profile：同步指标改善了吗

| 形状/版本 | 寄存器/线程 | long-scoreboard | short-scoreboard | barrier | nsys核时间/调用 μs |
| --- | ---: | ---: | ---: | ---: | ---: |
| R04 原基线 | 30 | 2.455 | 1.442 | 1.670 | 2.381 |
| R04 warp | 34 | 3.098 | 2.361 | 0.306 | 1.971 |
| R06 原基线 | 30 | 3.857 | 0.871 | 1.121 | 4.250 |
| R06 warp | 34 | 4.688 | 1.026 | 0.463 | 3.386 |

两侧均为每次1个kernel，R04/R06均128个block、256线程。barrier比值约1.670→0.306、1.121→0.463，支持“归约组织减少同步等待”的方向。与此同时寄存器30→34，long/short等待比值有上升；活跃warp约16.5%，并没有因为共享区缩小就显著提高。本次采集未显式给出共享读bank conflict计数，不能写成“消除了bank冲突”。

nsys内的kernel时间缩短，但正常wall仍接近：说明改进GPU内部某一部分，不保证完整调用出现同等收益。包装、分配、提交等成本可能掩盖差异，但本次没有精确拆出各自贡献。**不能把独立采集的nsys核时间从wall里相减得到启动开销，也不能把等待比值解释成时间百分比。**

### 检查、原始记录与结论边界

基线和候选各19组注册检查通过，包含8形状×2seed、大偏移、尖峰、常数行；候选最大绝对误差约3.73e-9，阈值沿用atol=rtol=1e-5，不为通过而放宽。输入保护、同地址更新、旧输出保留、当前流、block=32/256/1024、列数1/3/33/4097/16384及非法参数检查通过。

memcheck、racecheck、synccheck均零错误/竞争；202完整154项回归通过。Windows只验证3项CPU测试，3项GPU测试跳过，不声称本地GPU通过。固定/live原条件19源码/37输入审计通过，新候选未加入冻结搜索空间，也未请求模型。

[核对汇总](../results/learning/11_v2_f32/softmax-warp-profile/summary.json)记录19份复用输入、10份正常报告/3300行原始样本、8份Profile、3类Sanitizer及源码快照；[文件清单](../results/learning/11_v2_f32/softmax-warp-profile/files-sha256.json)约束128份证据。Profiler在正常计时和确认全部结束后采集，ncu重放时间不混入正常排名。

**本轮结论：**“warp归约可减少同步等待”得到支持；“它必然让所有形状完整调用明显更快”没有得到支持。原默认保持不变，候选作为已正确验证的实验入口保留；发现轮较大收益与两个确认形状的接近结果同时展示。下一假设若针对缓存输入、减少指数重算或调整线程组织，应独立登记再验证，本轮没有混入这些改动。

### 当前只执行一个学习动作

先在源码找到两个共享数组和4个块屏障，解释为何最大值不会被指数和覆盖；然后在202工程根目录只运行下面一次检查。预期`provisional_pass`、`variant=warp`、`cases=19`；助手已跑通与本人学会分别登记。

```bash
bash scripts/run_gpu.sh -B -m operator_bench.softmax_warp_f32 --mode check --variant warp
```

本任务对应v6阶段06—07的Profile驱动基础算子优化。迁移DCU/BW1000时，要重新实现/编译并验证wave宽度、shuffle语义、同步与hipprof字段；不能直接把NVIDIA的32线程warp及本轮收益当作DCU结论。
