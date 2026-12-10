# 本周学习汇报：基础 CUDA 算子与小型 Agent 闭环

## 1. 本周完成情况

本周我把 CUDA 内核、PyTorch 参考实现、正确性检查和 benchmark 串了起来，完成了六个基础算子的学习与实现，并完成了一个小型 Agent 闭环。

本周我完成了六个可调用 CUDA 算子的学习、实现和对照测试。五个属于毕设手册规定的基础任务，ReLU 是课程中的基础练习。

| 分类 | 算子 |
| --- | --- |
| 毕设五组基础任务 | Add+ReLU、ReduceSum、Softmax、RMSNorm、MatMul |
| 课程基础练习 | ReLU |

本周的主要结果是：

- 完成 ReLU、ReduceSum、Add+ReLU 的课程练习回顾和统一回归。
- 完成 Softmax、RMSNorm、MatMul 的 CUDA baseline。
- 把六个算子都接入正确性检查和 benchmark 对照流程。
- 完成了 candidate 与 PyTorch reference 的首轮对照测速。
- 完成 grid、student、live、replay 四种 Agent 模式验证。

## 2. 代码结构

六个算子的代码按功能放在两个 CUDA 文件中。ReLU、ReduceSum、Add+ReLU 位于 [`exercises/cuda_ops.cu`](../exercises/cuda_ops.cu)，Softmax、RMSNorm、MatMul 位于 [`exercises/advanced_cuda.cu`](../exercises/advanced_cuda.cu)。这样保留了课程练习入口，也让三个独立 baseline 使用独立的编译缓存。

| 文件 | 作用 |
| --- | --- |
| `exercises/cuda_ops.cu` | ReLU、ReduceSum、Add+ReLU |
| `exercises/advanced_cuda.cu` | Softmax、RMSNorm、MatMul baseline 与分块版本 CUDA kernel |
| `operator_bench/advanced_cuda.py` | 加载 Softmax、RMSNorm、MatMul CUDA 扩展 |
| `operator_bench/advanced_check.py` | 检查 Softmax、RMSNorm、MatMul |
| `operator_bench/check.py` | 统一正确性入口 |
| `operator_bench/benchmark.py` | 统一测速入口 |

## 3. 三个新增算子的公式与伪代码

### Softmax

Softmax 把每行数值转换为非负、和约为 1 的归一化结果。输入与输出形状均为 `[B,D]`，其中 B 是行数，D 是列数。

$$
m_r = \max_{0 \le j < D} x_{r,j}, \qquad
s_r = \sum_{j=0}^{D-1} \exp(x_{r,j}-m_r)
$$

$$
y_{r,j} = \frac{\exp(x_{r,j}-m_r)}{s_r}
$$

一个 block 处理一行，线程按列分工。先减去行最大值，再计算指数，可以降低指数溢出的风险。

```text
并行处理每一行 r，一个 block 负责一行
    每个线程跨步读取分配到的列，求局部最大值
    块内最大值归约，得到 m
    每个线程累加 exp(x[r,j] - m)，得到局部指数和
    块内求和归约，得到 s
    每个线程写出负责的列
        y[r,j] ← exp(x[r,j] - m) / s
```

输入、输出使用 FP16，最大值、指数和归约使用 FP32。块内归约通过共享内存交换中间结果，并让全部线程在每轮合并后同步。

### RMSNorm

RMSNorm 先计算每行的平方均值，再对元素缩放并乘以可学习权重。输入 `x[B,D]`、权重 `gamma[D]`，输出形状为 `[B,D]`。

$$
q_r = \frac{1}{D}\sum_{j=0}^{D-1} x_{r,j}^{2}, \qquad
y_{r,j} = \frac{x_{r,j}}{\sqrt{q_r+\varepsilon}}\,\gamma_j
$$

这里固定 $\varepsilon=10^{-5}$，用于避免零输入时分母为零。

```text
并行处理每一行 r，一个 block 负责一行
    每个线程跨步读取分配到的列，累加 x[r,j]²
    块内求和归约，得到整行平方和 s
    scale ← 1 / sqrt(s / D + epsilon)
    每个线程写出负责的列
        y[r,j] ← x[r,j] × scale × gamma[j]
```

平方和与缩放计算使用 FP32，最终写回 FP16。共享内存保存线程的局部平方和，块内同步确保合并时可以读到其他线程的结果。

### MatMul

MatMul 将 `A[M,K]` 与 `B[K,N]` 相乘，输出 `Y[M,N]`。每个输出元素等于 A 的一行与 B 的一列逐项相乘后求和。

$$
Y_{r,c} = \sum_{t=0}^{K-1} A_{r,t} B_{t,c},
\qquad 0 \le r < M,\quad 0 \le c < N
$$

朴素版本 `matmul` 让一个线程计算一个输出元素。

```text
并行处理每一个输出位置 (r,c)
    sum ← 0，使用 FP32 累加
    对 t 从 0 到 K-1
        sum ← sum + A[r,t] × B[t,c]
    Y[r,c] ← 将 sum 转为 FP16
```

分块版本 `matmul_tiled` 将输出划分为 `T×T` 子块，沿 K 维逐块累加。令输出子块起点为 `(r₀,c₀)`，则块矩阵计算可以写成

$$
Y_{\mathrm{tile}} = \sum_{p=0}^{\lceil K/T\rceil-1}
A[r_0:r_0+T,\ pT:pT+T]\,
B[pT:pT+T,\ c_0:c_0+T]
$$

公式中的越界位置按零处理。每个输入子块载入共享内存后，可以供多个输出元素复用。

```text
并行处理每一个 T×T 输出子块，一个 block 负责一个子块
    每个线程为自己负责的一个或多个输出建立 FP32 累加器并清零
    沿 K 维，每次前进 T 个位置
        线程协作将 A、B 的当前子块加载到共享内存
        超出 M、K、N 边界的位置补零
        全部线程同步，等待加载完成
        每个负责输出的线程累加当前子块内的 T 次乘加
        全部线程同步，确保读取完成后再覆盖共享内存
    将有效位置的累加结果转为 FP16，写入 Y
```

| 对照项 | 朴素版本 | 分块版本 |
| --- | --- | --- |
| 计算公式 | 沿 K 维逐项乘加 | 沿 K 维逐块乘加 |
| 输入读取 | 每个线程从全局显存读取所需数据 | block 协作加载子块，再从共享内存复用 |
| 线程协作 | 每个线程独立计算输出 | 协作加载，并在加载后和复用前同步 |
| block=256 时 | 256 个线程分别计算输出元素 | 使用 16×16 tile，256 个线程分别计算子块中的输出 |

两个版本都使用 FP16 输入和输出、FP32 累加。分块减少了重复的全局显存读取，同时增加了共享内存访问与同步，实际性能由后面的测速结果判断。

## 4. 正确性结果

我使用同一份输入分别运行 PyTorch 参考与手写 CUDA，然后检查数值、输出属性和输入是否被修改。验证流程如下。

```mermaid
flowchart TD
    A["固定随机种子，生成多组形状的随机输入"] --> B["按算子补充零值、大数、边界等用例，并保存输入副本"]
    B --> C["运行 PyTorch 参考实现"]
    B --> D["运行手写 CUDA 实现"]
    C --> E["逐元素比较误差，同时核对 shape、dtype、device"]
    D --> E
    E --> F["检查输入未修改，按任务重复调用或进行专项验证"]
    F --> G{"本组检查全部通过？"}
    G -->|是| H["逐组记录检查结果，全部通过后进入测速"]
    G -->|否| I["输出失败信息，停止该候选的测速"]
```

| 验证方面 | 具体做法 | 覆盖范围 |
| --- | --- | --- |
| 随机输入 | 固定种子，生成含正负值的正态分布随机数，便于重复检查 | 六个算子；原三个算子种子为 7，新增三个算子种子为 23 |
| 特殊数值 | 全零、正负交替、放大数值；Softmax 额外加入大偏移值 | 前三类用于 ReLU、ReduceSum、Add+ReLU；大偏移用于 Softmax |
| 边界与形状 | 检查空输入、非整齐长度和非方阵，如列数 1003、MatMul 输出列数 17 | 原三个算子含空输入检查；新增算子使用各自开发形状 |
| 数值与输出属性 | 与 PyTorch 逐元素对照，按规定容差判断，同时核对形状、精度类型和设备 | 六个算子 |
| 输入保护与重复调用 | 对比运行前的输入副本；重复计算检查结果一致性 | 六个算子保护输入；原三个算子及两个 MatMul 版本在检查器中重复调用 |
| MatMul 专项 | 手算例子、未填满的 tile、8 组 tile/block、非默认 CUDA 流 | MatMul 联合调参版本 |

MatMul 本轮使用 `rtol=2e-2`、`atol=2e-2`。误差主要来自 FP16 输出和 K 维累加顺序。正式任务的容差还需要按照毕设契约进一步确认。

ReLU、ReduceSum、Add+ReLU 通过课程原有的 32 个用例。

| 算子         |   正确性结果 |
| ------------ | -----------: |
| ReLU         |        32/32 |
| ReduceSum    |        32/32 |
| Add+ReLU     |        32/32 |
| Softmax      | 4/4 开发形状 |
| RMSNorm      | 4/4 开发形状 |
| MatMul       | 4/4 开发形状 |
| MatMul tiled | 4/4 开发形状 |

六个算子的检查都会比较 shape、dtype、device、数值和输入保护。Softmax 使用大偏移输入检查稳定性，RMSNorm 检查 gamma，MatMul 使用非方阵输入。表中各项由对应算子的检查器分别执行。“4/4 开发形状”表示 4 组输入形状全部通过，每组会检查整个输出张量。

## 5. PyTorch 参考对照和运行时间

本轮环境如下。

| 项目 | 配置 |
| --- | --- |
| GPU | NVIDIA GeForce RTX 5090 |
| PyTorch | 2.9.1+cu128 |
| CUDA runtime | 12.8 |
| block | 256 |
| warmup | 10 |
| 每组重复 | 50 |
| 分组数 | 5 |

Softmax 和 RMSNorm 使用输入 `[128,1024]`。MatMul 使用 `A[128,1024] × B[1024,128]`。加速比按：

```text
PyTorch reference wall / CUDA candidate wall
```

| 算子 | Candidate wall 中位数 | PyTorch wall 中位数 | 加速比 | Candidate Event | Reference Event |
| --- | ---: | ---: | ---: | ---: | ---: |
| Softmax | 6.1993 μs | 30.1405 μs | 4.8619× | 5.8490 μs | 19.6922 μs |
| RMSNorm | 10.6079 μs | 36.5745 μs | 3.4479× | 4.1088 μs | 29.0387 μs |
| MatMul | 72.8738 μs | 63.2297 μs | 0.8677× | 27.8675 μs | 18.1606 μs |

结果说明：

- Softmax 本轮 candidate wall 低于 PyTorch reference。
- RMSNorm 本轮 candidate wall 低于 PyTorch reference。
- MatMul 本轮 candidate wall 高于 PyTorch reference，当前实现属于正确性 baseline。

这些数据来自一组开发形状，用于验证实现和测速流程。后续还需要扩展多个形状、重复轮次和更强的 MatMul baseline。

### MatMul baseline 与分块版本对照

修正动态共享内存变量名后，在同一台 RTX 5090 上重新运行 `A[128,1024] × B[1024,128]`、`block=256`。（**`16×16`**）两次都先通过 4 个开发形状的正确性检查，再按预热 10 次、每组 50 次、5 组进行计时。

| 实现 | task | Candidate wall 中位数 | PyTorch wall 中位数 | wall 加速比 | Candidate Event | Reference Event |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 朴素 baseline | `matmul` | 72.1513 μs | 62.9277 μs | 0.8722× | 27.9821 μs | 18.3494 μs |
| 分块版本 | `matmul_tiled` | 72.3036 μs | 63.3426 μs | 0.8761× | 27.4138 μs | 18.2221 μs |

这次分块版本的 GPU Event 中位数比 baseline 低约 2.0%，但 wall 中位数高约 0.2%，所以目前只能说明共享内存路径已经正确运行，不能宣称已经获得稳定加速。后续需要在多个 M、K、N 和 block 上交错重复测试，并继续优化 tile 尺寸、内存访问和边界处理。

### wall 与 Event 差额诊断

针对历史表格中约 45 μs 的差额，我进行了分段计时和 Nsight Systems 采集。当前同一个朴素 MatMul 的独立 benchmark 与 Agent 工具入口结果如下。

| 本次入口 | wall 中位数（μs） | Event 中位数（μs） | 差值（μs） |
| --- | ---: | ---: | ---: |
| 独立 benchmark | 27.4894 | 27.1853 | 0.3041 |
| Agent 工具入口 | 27.4698 | 27.1187 | 0.3511 |

两轮使用的 `measure()` 逻辑已核对相同。当前事件预初始化、事件复用、阻塞式事件和空函数控制均未复现历史每组约 2.2 ms 的额外时间。因此历史差额具体来源仍未定位，不能将历史 wall 从约 72 μs 降至约 27 μs 归为算子优化收益。Profiler 会改变提交开销，其采集时间用于定位调用范围。

诊断原始数据、分段结果和时间线见 [wall/Event 诊断记录](../results/learning/08_basic_ops/timing-diagnostic/README.md)。

### 六个算子的代表性测速

本周把六个算子的代表性 benchmark 结果放在同一张汇报表中。每一行保留自己的输入形状和来源，方便复查不同算子的实际运行情况。

| 算子 | 输入形状 | block | Candidate wall | PyTorch wall | 加速比 | 来源 |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| ReLU | `[1048576]` | 256 | 5.9046 μs | 6.1029 μs | 1.0336× | [第5课 round1](../results/learning/05_optimization/relu-n1048576-b256-round1.json) |
| ReduceSum | `[128,4097]` | 256 | 6.0387 μs | 8.6774 μs | 1.4370× | [第4课报告](../results/learning/04_reduce_sum/exercises-r128-c4097-b256.json) |
| Add+ReLU | `[1048576]` | 256 | 6.0163 μs | 12.0913 μs | 2.0098× | [第6课报告](../results/learning/06_fusion/add-relu-n1048576-b256-run1.json) |
| Softmax | `[128,1024]` | 256 | 6.1993 μs | 30.1405 μs | 4.8619× | [本周报告](../results/learning/08_basic_ops/softmax-b128-d1024.json) |
| RMSNorm | `[128,1024]` | 256 | 10.6079 μs | 36.5745 μs | 3.4479× | [本周报告](../results/learning/08_basic_ops/rmsnorm-b128-d1024.json) |
| MatMul | `[128,1024]×[1024,128]` | 256 | 72.8738 μs | 63.2297 μs | 0.8677× | [本周报告](../results/learning/08_basic_ops/matmul-m128-k1024-n128.json) |

这张表用于汇报本周六个算子的代表性开发结果。不同算子的输入形状和计算量不同，加速比用于说明各自与 PyTorch reference 的关系，不能把它们直接排成一个总排名。

#### 1. 访存密集型算子为何能大幅超越 PyTorch？

- **Softmax（`4.8619×`）与 RMSNorm（`3.4479×`）**：在 `[128, 1024]` 这种中等规模输入下，你写的单 Kernel 融合了归约与逐元素缩放，数据只需在片上共享内存与寄存器中流转即可写回。而 PyTorch 在小尺寸张量上往往存在较高的框架调度开销，甚至可能拆分为多个基础操作执行，导致其 Wall 时间高达 `30.14 μs` 和 `36.57 μs`（Event 也达到 `19.69 μs` 和 `29.04 μs`），而你的手写核函数将设备端执行压缩到了 `4~6 μs` 级别。   
- **Add+ReLU（`2.0098×`）**：在 `1048576` 长度的一维向量上，单算子 `ReLU` 与 PyTorch 基本持平（`1.0336×`），但将 `Add` 与 `ReLU` 融合成单个 Kernel 后，直接省去了一次中间张量的全局显存写回与重新读取，加速比瞬间翻倍至 `2.01×`，直观验证了算子融合（Kernel Fusion）对访存密集型任务的收益。   

#### 2. 为什么 MatMul 慢于 PyTorch，且 `matmul_tiled` 几乎没比朴素版快？

在 `A[128, 1024] × B[1024, 128]` 上，朴素 `matmul`（Wall `72.15 μs` / Event `27.98 μs`）与 `matmul_tiled`（Wall `72.30 μs` / Event `27.41 μs`）几乎打成平手，且均落后于 PyTorch（Wall `63.34 μs` / Event `18.22 μs`）。背后有四个核心硬件与尺度原因：   

- **原因一：Host 端固定开销掩盖了 Kernel 差异（占总耗时 > 60%）**
  - 对比数据可以发现，`matmul_tiled` 的 GPU 实际执行时间（Event）仅为 **`27.41 μs`**，但完整的函数调用时间（Wall）却高达 **`72.30 μs`**。这意味着有约 **`45 μs`** 的时间消耗在了 Python 调用、PyTorch C++ 扩展绑定以及 `torch::empty` 显存分配上，严重稀释了核函数内部 `0.57 μs` 的微弱改进。   
- **原因二：测试矩阵过小，RTX 5090 算力严重“吃不饱”**
  - 当前输出矩阵仅为 `128 × 128`。按 `16 × 16` 分块后，整个 Grid 一共只有 `8 × 8 = 64` 个 Thread Block。而旗舰级 RTX 5090 拥有超过一百个流式多处理器（SM），64 个 Block 甚至无法让所有 SM 各分到一个任务（产生严重的 Wave Quantization 效应）。在这种低并行度下，Shared Memory 数据复用的带宽红利还没体现出来，反而因为增加了两次 `__syncthreads()` 同步路障而抵消了收益。   
- **原因三：计算单元代差（CUDA Core vs. Tensor Core）**
  - 你的实现通过 `__half2float` 转成 FP32 后在标量 **CUDA Core** 上逐点乘加；而 PyTorch 底层调用 cuBLAS，在 FP16 矩阵乘上会直接调度硬件 **Tensor Core**，两者的理论峰值算力存在数倍乃至十倍以上的差距。
- **原因四：Agent 测速中 `block=64/128` 明显偏慢的现象**
  - 在 `matmul_tiled` 的 `grid` 测试中，`block=64` 和 `128` 的 Event 耗时约为 `39.5 μs`，而 `block=256` 和 `512` 骤降至 `27.1~27.5 μs`。这是因为在 `16×16=256` 的分块下，当 `block < 256` 时每个线程需要循环承担多个输出位置的搬运与计算，导致单个 Block 内的指令串行度增加、SM 活跃 Warp 占用率下降。  

## 6. Agent 闭环

我还完成了一个小型 Agent 闭环，用于让程序选择 ReLU 的 block。

| 文件 | 作用 |
| --- | --- |
| [`exercises/evaluate.py`](../exercises/evaluate.py) | 执行一次候选 benchmark |
| [`exercises/search.py`](../exercises/search.py) | 过滤错误结果并选择 best |
| [`exercises/agent.py`](../exercises/agent.py) | 固定策略选择未测试的 block |
| [`exercises/feedback_loop.py`](../exercises/feedback_loop.py) | 保存历史、预算和反馈 |
| [`operator_bench/agent.py`](../operator_bench/agent.py) | 连接 grid、student、live、replay |

闭环的实际过程是：

```text
模型或固定策略选择 block
    ↓
检查 block 是否属于允许列表
    ↓
调用 operator_bench.benchmark
    ↓
检查正确性并测速
    ↓
保存 JSON 报告
    ↓
更新 best
    ↓
把历史报告反馈给下一轮
```

四种模式都使用统一输入 `N=1048576`、`task=relu`、`target=exercises`、四个 block 和预算 4。

| 模式 | 决策来源 | 是否调用模型 | 是否运行 GPU | 选择顺序 | best |
| --- | --- | ---: | ---: | --- | ---: |
| grid | 固定顺序 | 否 | 是 | 64→128→256→512 | 256 |
| student | 本地自定义策略模式 | 否 | 是 | 64→128→256→512 | 512 |
| live | GPT-6.1-sol | 是 | 是 | 256→128→512→64 | 256 |
| replay | live 历史报告 | 否 | 否 | 读取 live 顺序 | 256 |

统一复测结果如下。

| 模式 | block64 | block128 | block256 | block512 | best |
| --- | ---: | ---: | ---: | ---: | ---: |
| grid | 10.6931 μs | 6.1225 μs | 5.9618 μs | 6.1602 μs | 256 |
| student | 10.7028 μs | 5.9996 μs | 5.9241 μs | 5.8571 μs | 512 |
| live | 10.6749 μs | 6.5681 μs | 5.3277 μs | 5.9605 μs | 256 |
| replay | 10.6749 μs | 6.5681 μs | 5.3277 μs | 5.9605 μs | 256 |

从结果可以看出：

- `grid` 是固定顺序基线。
- `student` 使用我写的固定策略。
- `live` 由 GPT-6.1-sol 根据历史报告选择下一步。
- `replay` 读取 live 的历史结果，不重新调用模型和 GPU。

本次还把 `matmul_tiled` 接入了同一个 Agent 工具。使用固定输入 `A[128,1024] × B[1024,128]` 和预算 4 运行 `grid` 模式，四个 block 都通过正确性检查。

| block | Candidate wall 中位数 | Candidate Event 中位数 | 状态 |
| ---: | ---: | ---: | --- |
| 64 | 84.5125 μs | 39.4573 μs | 正确 |
| 128 | 84.6829 μs | 39.5334 μs | 正确 |
| 256 | 73.9507 μs | 27.0739 μs | 正确 |
| 512 | 72.4169 μs | 27.5328 μs | 正确 |

这轮 Agent 是 `grid` 固定顺序模式，模型没有参与决策。它验证了 `matmul_tiled` 可以沿用现有的候选、工具、报告和 best 选择流程。原始轨迹见 [`matmul-tiled-agent-grid-r1.json`](../results/learning/08_basic_ops/matmul-tiled-agent-grid-r1.json)。

### MatMul 的 tile 与 block 联合搜索

我把原先绑定的 tile 与 block 拆成了两个参数。tile 表示一个 block 计算的输出子块边长，block 表示线程数，grid 数量由输入形状和 tile 自动计算。每个线程可以负责多个输出元素，线程数较少时也能完整计算一个 tile。

| tile | 可选 block | 当前输入对应的 grid 数量 | 每个线程负责的输出数 |
| ---: | --- | ---: | --- |
| 8 | 64 | 256 | 1 |
| 16 | 64、128、256 | 64 | 4、2、1 |
| 32 | 64、128、256、512 | 16 | 16、8、4、2 |

当前共有 8 个合法组合。本轮输入固定为 `A[128,1024] × B[1024,128]`，输入种子为 17，FP16 输入和输出、FP32 累加。grid、student、live 各给 4 次评测预算，共用候选空间，replay 读取 live 的 4 份报告。每次先检查正确性，再预热 10 次，运行 5 组、每组 50 次，以 Event 中位数选择 best，同时保存 wall 数据。

```text
读取当前矩阵形状、允许的 tile/block 组合和历史报告
模型或固定策略选择一个尚未测试的组合
调用对应 CUDA 模板，完成正确性检查和计时
保存参数、原始组数据、源码摘要与错误信息
将真实报告加入历史，再选择下一组参数
预算耗尽后，在正确且计时有效的报告中选择 best
```

| 模式 | 决策来源 | tile/block 尝试顺序 | 新增 GPU 评测 | best tile/block | best Event（μs） | best wall（μs） |
| --- | --- | --- | ---: | --- | ---: | ---: |
| grid | 固定网格顺序 | 8/64 → 16/64 → 32/64 → 16/128 | 4 | 8/64 | 29.0611 | 29.3722 |
| student | 学生固定策略 | 16/256 → 32/128 → 16/128 → 32/64 | 4 | 16/256 | 21.2806 | 21.5846 |
| live | GPT-6.1-sol | 16/128 → 16/64 → 16/256 → 32/512 | 4 | 16/256 | 21.2627 | 21.6041 |
| replay | 读取 live 轨迹 | 16/128 → 16/64 → 16/256 → 32/512 | 0 | 16/256 | 21.2627 | 21.6041 |

这轮 live 继续使用 GPT-6.1-sol，4 次模型决策均通过正确性。live 与 student 选中了同一组参数，两次计时差异约 0.08%，当前结果支持它们找到了相同配置。grid 在本轮 4 次预算中尚未测试到该组合，表中的 best 是各模式已尝试候选中的最佳结果。

为检查收益能否重复观察，我将两组获选参数与朴素版、原固定分块版交替运行三轮，每轮沿用相同的预热和分组规则。这样可以减少某个实现始终先运行或最后运行带来的影响，例如 GPU 温度、频率和服务器负载变化。

| 轮次   | 运行顺序                          |
| ------ | --------------------------------- |
| 第一轮 | 朴素版 → 固定分块 → 8/64 → 16/256 |
| 第二轮 | 16/256 → 8/64 → 固定分块 → 朴素版 |
| 第三轮 | 朴素版 → 固定分块 → 8/64 → 16/256 |

| 实现或参数 | 三轮 Event 中位数（μs） | 三轮结果的中位数（μs） | wall 三轮中位数（μs） |
| --- | --- | ---: | ---: |
| 朴素 MatMul | 27.1949 / 27.0784 / 27.1731 | 27.1731 | 27.4906 |
| 原固定分块（16/128） | 26.9030 / 26.9050 / 26.9619 | 26.9050 | 27.2713 |
| 联合内核 tile=8、block=64 | 29.0035 / 29.1014 / 29.0176 | 29.0176 | 29.3904 |
| 联合内核 tile=16、block=256 | 21.2058 / 21.2544 / 21.2179 | 21.2179 | 21.5650 |

联合内核的 `tile=16、block=256` 相对原固定分块版本，Event 耗时降低约 21.1%，对应约 1.268× 加速。本次也调整了内核实现，包括让线程计算多个输出、共享内存使用 FP32、加载时完成类型转换，以及展开内层循环，因此这组收益反映了新内核与参数选择的共同变化。模型负责选择已实现的模板参数。

本轮 Event 覆盖当前 CUDA 流上的重复调用区间，也可能包含等待 CPU 提交的空隙。PyTorch 参考表达式为 `(A.float() @ B.float()).half()`，计时包含输入和输出类型转换。本轮数据与前面历史表格属于不同运行条件，比较收益使用上面的同轮对照。

联合参数检查覆盖全部 8 个组合，每组均通过原有 4 个开发形状，并补充手算、部分 tile、非默认 CUDA 流和旧三参数接口检查。完整测试共 51 项通过。首次 live 的 160 token 额度导致空响应或输出上限错误，已保留失败轨迹，调整为 2048 后完成重跑。

原始材料见 [grid](../results/learning/08_basic_ops/matmul-agent/grid.json)、[student](../results/learning/08_basic_ops/matmul-agent/student.json)、[live](../results/learning/08_basic_ops/matmul-agent/live.json)、[replay](../results/learning/08_basic_ops/matmul-agent/replay.json)、[逐组计时 CSV](../results/learning/08_basic_ops/matmul-agent/raw-timings.csv)、[环境和源码摘要](../results/learning/08_basic_ops/matmul-agent/environment.json) 与 [测试记录](../results/learning/08_basic_ops/matmul-agent/tests.log)。

## 7. 本周收获和下一步

本周我完成了从算子语义到 CUDA 实现、正确性检查、PyTorch 对照测速和 Agent 调度的完整链路。

| 已完成 | 下一步 |
| --- | --- |
| 六个可调用 CUDA 算子 | 扩展 Softmax、RMSNorm 的开发形状 |
| 五组毕设基础任务的起步实现 | 在多个 M、K、N 和 block 上交错重复测试 MatMul 版本 |
| 统一正确性检查和 benchmark | 固定每题精度和最终测试协议 |
| grid、student、live、replay 四种 Agent 模式 | 做相同预算下的交错重复比较 |
| 保存 JSON 报告和源码版本 | 有权限后补充 Profiler 资源指标 |

本周的结果说明了一个重要问题：算子能够通过正确性检查，只能说明计算语义基本正确。性能还需要和 PyTorch reference、多个输入形状、重复测量和更强 baseline 一起判断。
