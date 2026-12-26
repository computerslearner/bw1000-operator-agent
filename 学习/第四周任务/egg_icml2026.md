# 文献汇报：EGG——专家引导的 GPU 内核生成多智能体框架

**论文信息**：*EGG: An Expert-Guided Agent Framework for Kernel Generation*  
**发表会议**：ICML 2026（PMLR 306，arXiv:2606.26758v1）  
**作者单位**：北京航空航天大学、上海交通大学、清华大学、Approaching.AI  

---

## 一、研究方向与问题背景

### 1.1 研究方向
本文聚焦于 **LLM 驱动的自动化高性能 GPU 内核生成与优化（Automated GPU Kernel Generation）**，具体任务是：输入标准 PyTorch 算子或网络参考实现，由大模型多智能体框架自动生成并迭代优化功能等价的高性能 **Triton** 内核，以替代昂贵的人工底层调优。

### 1.2 现有路线的核心痛点与本文解决的两大难点
GPU 内核优化是一个强语法/数值约束、高度硬件相关的超大规模搜索问题（一个小计算子图即可暴露多达 $10^9$ 种配置）。现有两类 LLM 方法均存在明显瓶颈：

- **微调与强化学习路线**（AutoTriton、TritonRL、Kevin-32B 等）：高质量算子训练数据稀缺、算力开销巨大，且生成内核的编译与正确率偏低（例如 AutoTriton 平均正确率不足 50%）。
- **无引导的多智能体试错路线**（CudaForge、AI CUDA Engineer 等）：虽免去了模型训练成本，但仅依赖执行时间等粗粒度反馈盲目试错，既找不到高收益优化方向，又会在长程多轮交互中逐渐失控。

归纳而言，EGG 重点攻克了该领域的**两大核心难点**：
1. **难点一：超大规模、强硬件约束的搜索空间（无引导盲目试错）** —— 算子性能同时受算法结构、并行度映射、片上分块（Tiling）、访存流水等耦合因素支配，缺乏领域先验的 LLM 很难在 $10^9$ 级空间内高效收敛。
2. **难点二：长程多轮交互中的目标漂移（Objective Drift）** —— 在单智能体“写代码 → 看性能 → 改报错 → 再优化”的滚雪球式长对话中，不断堆积的历史报错堆栈与试错日志会淹没当前的优化目标，导致模型反复进行无效修改，甚至破坏先前已经获得的优化成果（*regression of prior optimizations*）。

---

## 二、核心理论与系统架构

EGG 的核心思想是：**将人类 GPU 专家的优化工作流显式编码为“分阶段强约束搜索空间”（解决难点一），并通过“阶段感知的多智能体协作 + 结构化上下文隔离”保证优化轨迹单调、稳定、低成本推进（解决难点二：目标漂移）。**

### 2.1 整体两阶段优化流水线（对应论文 Figure 1 & Algorithm 1）

```mermaid
flowchart LR
    A["输入: PyTorch参考实现 (Model)"] --> B["Stage 1.1: Multi-Seed 搜索 (生成2个不同范式种子, 各最多修3次)"]
    B --> C["Stage 1.2: Algorithmic Refinement (NCU体检 -> Profile Agent 门控 -> 算法重构)"]
    C --> D{"性能过滤 Filter (仅留最快1个 best)"}
    D -- "跨阶段清空历史上下文 (仅传递 best 代码)" --> E["Stage 2.1: Parallel Mapping (Grid维度映射 -> 锁死Grid)"]
    E --> F["Stage 2.2: Tensor Tiling (BLOCK分块 + autotune -> 锁死BLOCK)"]
    F --> G["Stage 2.3: Memory Optimization (num_stages / num_warps + 合并访存)"]
    G --> H["输出: 最优 Triton 内核 (ModelNew)"]
```

系统将复杂的端到端算子优化分解为两个层次、共五个串行步骤：

1. **Stage 1：算法结构设计（Algorithmic Structure Design）——决定性能上限**
   - **多种子搜索（Multi-Seed Search）**：针对同一算子生成 2 个不同算法范式的初始种子（如直接嵌套循环 vs `im2col` 矩阵化），避免过早收敛到次优局部结构；每个种子最多由 Debug Agent 修复 3 次，有效种子进入种子池 $\mathcal{S}$。
   - **算法精炼（Algorithmic Refinement）**：对每个有效种子采集 NCU 指标，由 Profile Agent 结合四类高层次重构手段（**算子融合、算法替换如 Online Softmax / `im2col`、减少 Kernel Launch、内存布局优化**）判断是否值得重构（事前门控：预期加速 $<10\%$ 跳过，$\ge 20\%$ 才改）。重构版本失败最多修 1 次，最终通过性能过滤器从所有种子与重构版中**仅保留最快的 1 个 `best`** 进入下一阶段。
2. **Stage 2：硬件特定调优（Hardware-Specific Tuning）——稳定兑现性能上限**
   在算法结构锁定后，按“逐层锁死前序参数”的顺序依次完成三个子阶段（每个阶段失败最多修 1 次，且严格遵循单调接收 `new_ms < best_ms`，变慢则回滚）：
   - **并行映射（Parallel Mapping）**：确定算子维度到 GPU 执行网格的映射 $(d_1,\dots,d_n)\to(G_1,\dots,G_n)$，优先展开 `batch / head / expert / group` 等独立维度以填满 SM。
   - **张量分块（Tensor Tiling）**：在既定 Grid 下确定块尺寸 $(B_1,\dots,B_n)$（满足 $G_i=\lceil d_i/B_i\rceil$ 且为 2 的幂次、适配 Tensor Core），通过 `@triton.autotune` 挂 2–3 组配置实测平衡片上复用与寄存器/共享内存压力。
   - **访存优化（Memory Optimization）**：严禁修改已锁定的 Grid 和 `BLOCK`，围绕合并访存（Coalescing）与软件流水线微调 `num_stages`（`{2,3,4}`）和 `num_warps`（`{4,8}`），若增益 $<2\%$ 或不稳定则回滚。

### 2.2 阶段感知的多智能体协作与上下文管理

```mermaid
flowchart TD
    S["当前阶段规则卡 (Stage System Prompt) + best 代码"] --> P_NCU["独立子进程: NCU 硬件指标采集 (6项核心指标)"]
    P_NCU --> PA["Profile Agent (只看指标与代码 -> 输出极简JSON瓶颈与方案)"]
    PA -- "JSON (30-35词限制)" --> CA["Code Agent (按图纸 + Triton语法红线重写代码)"]
    CA --> EV{"独立子进程: VALIDATE 校验 & BENCHMARK 测速"}
    EV -- "编译 / 运行 / 精度失败" --> DA["Debug Agent (读报错日志 -> 输出根因与行号JSON)"]
    DA -- "JSON (What not How)" --> CA
    EV -- "通过且严格更快" --> UP["更新 best 并清空本阶段上下文 -> 进入下一阶段"]
    EV -- "通过但变慢" --> RB["回滚保留原 best -> 进入下一阶段"]
```

- **三角色解耦（底层共用同一 LLM，外层由确定性 Python Harness 编排）**：
  - **Profile Agent**：负责性能诊断与单点修改规划，绝不写代码。
  - **Code Agent**：仅消费上游极简 JSON 指令，内置覆盖 60%+ 高频报错的 Triton 语法红线（含缺失 API 如 `tl.tanh`/`tl.sigmoid` 的手动公式），严格按 `ModelNew` 接口输出代码。
  - **Debug Agent**：仅在子进程校验失败时触发，通过 `Bad/Good` 对比示范强迫输出根因与精确行号，并坚持 `What (not how)` 职责边界。
- **两层上下文治理**：
  - **跨阶段选择性传递（Inter-Stage）**：切换阶段时彻底丢弃中间探索与报错日志，仅传递当前 `best` 代码，消除目标漂移。
  - **阶段内信息漏斗（Intra-Stage）**：Agent 间仅通过限长 JSON（30–35 词）通信，防止长堆栈和原始 NCU 报表污染编码注意力。

#### 2.2.1 结合具体流程剖析：EGG 如何系统性解决“目标漂移（Objective Drift）”

在传统单智能体闭环中，“目标漂移”往往发生在连续多轮的“改算法 → 调分块 → 修编译错误 → 再改并行度”之间。EGG 将解决机制深度嵌入到了上述流水线的**四个关键节点**：

1. **阶段边界：跨阶段上下文硬重置（对应 `Filter → Stage 2.1 → 2.2 → 2.3` 交接处）**
   - **流程动作**：在 `Algorithmic Refinement` 结束并通过 `Filter` 选出唯一最快种子 `best` 后，或每当完成一个 Stage 2 子阶段准备向下推进时，外层 Python Harness 会**彻底销毁**当前阶段产生的 NCU 原始报表、尝试过的失败变体以及 `Debug Agent` 的排错对话历史。
   - **传递内容**：下一阶段（如 `Tensor Tiling`）收到的只有两样干净的输入——**当前最新且已验证正确的 `best` 代码**，以及**该阶段专属的 `Stage System Prompt`**。模型在做分块调优时，上下文中完全不存在上一阶段“为什么选 `im2col`”或“刚才某个语法错误怎么修”的噪声，从根源上避免注意力被历史包袱稀释。

2. **阶段内部：三角色解耦 + 极简 JSON 漏斗（对应单阶段 `Profile → Code → Debug` 闭环）**
   - **流程动作**：在一个具体阶段（例如 `Parallel Mapping`）内部，原始硬件数据与报错堆栈首先由外部独立子进程隔离采集，再经由不同角色进行“摘要降噪”后才交给 `Code Agent`：
     - `Profile Agent` 负责消化 NCU 的 6 项硬件指标，但只允许向 `Code Agent` 输出**不超过 30–35 词的结构化 JSON**（例如 `{"bottleneck": "Low SM compute throughput (25%)", "modification_plan": "Map batch and head to 2D grid"}`），**不传递冗长的 NCU 全表**；
     - 若 `Code Agent` 改完后在 `VALIDATE` 子进程编译或精度失败，`Debug Agent` 负责消化长篇 Python/Triton 报错堆栈，同样只向 `Code Agent` 输出包含行号与根因的极简 JSON（例如 `{"critical_issue": "Invalid function call tl.tanh()", "modification_plan": "Replace with manual formula"}`，严禁越界给出重写方案），**不让原始报错堆栈进入 `Code Agent` 的上下文**。
   - **解决效果**：`Code Agent` 永远只面对“干净的当前代码 + 本阶段唯一目标 + 一条几十词的精准指令”，不会在长对话中被多轮试错文本带偏。

3. **阶段推进：前序参数逐层锁定 + 严格单调回滚（对应 `Stage 2.1 → 2.2 → 2.3` 的约束继承与 `EV` 门控）**
   - **流程动作**：在 Stage 2 的串行流水线中，阶段目标逐层收敛且对前序决策实施“单向锁死”：
     - 进入 `Tensor Tiling` 时，Prompt 明确约束**不得改动 `Parallel Mapping` 已确定的 Grid 映射逻辑**；进入 `Memory Optimization` 时，同时锁死 **Grid 映射与 `BLOCK` 尺寸**，只允许调整 `num_stages`、`num_warps` 和访存合并方式。
     - 每次生成新代码并在独立子进程完成 `BENCHMARK` 后，Harness 强制执行**严格单调接收门控（`new_ms < best_ms`）**——只要新内核变慢（或在 `Memory Optimization` 中加速不足 $2\%$），就立即丢弃该次修改、回滚保留原 `best` 再进入下一步。
   - **解决效果**：即便模型在某一步出现轻微偏离或“负优化”，确定性回滚机制也能确保历史最优收益绝不回退，整条优化轨迹严格单调向前。

4. **预算兜底：事前收益门控与有界重试（对应 `Algorithmic Refinement` 门控与有限 `max_debug_retries`）**
   - **流程动作**：在 `Algorithmic Refinement` 阶段，`Profile Agent` 先做事前收益评估（预期加速 $<10\%$ 直接跳过重构）；而在每个阶段内部，Debug 修复次数被严格封顶（`Multi-Seed` 最多 3 次，其余精炼与调优阶段均最多 1 次）。
   - **解决效果**：防止智能体在收益已近上限或局部编译死胡同中陷入无休止的自我修正循环，这也是 EGG 单任务输出 Token（~50k）不到对比基线 CudaForge（~110k）一半的直接原因。

| 漂移诱因 | 发生流程节点 | EGG 针对性解决机制 | 机制带来的直接收益 |
| :--- | :--- | :--- | :--- |
| 跨阶段历史对话干扰注意力 | 阶段切换边界（`Filter` 后 / Stage 2 各子阶段间） | **跨阶段硬重置**：丢弃过程日志，仅传 `best` 代码 + 新阶段目标 | 切换目标后零历史污染，Token 消耗减半 |
| 原始 NCU/报错堆栈淹没指令 | 单阶段内 `NCU/Error → Code Agent` | **三角色解耦 + 30–35 词极简 JSON 漏斗** | `Code Agent` 仅接收精准单点修改计划 |
| 后续修改破坏前序已获优化 | `Parallel Mapping → Tiling → Memory` 递进 | **参数逐层锁定 + 严格单调接收/回滚**（$p > p_{\text{best}}$） | 杜绝“拆东墙补西墙”，保证性能单调不退化 |
| 无效局部死磕消耗上下文 | `Algorithmic Refinement` 与各阶段 `Debug` 循环 | **事前门控（$<10\%$ 跳过）+ 有界修复次数（3/1 次）** | 避免在低收益或不可修分支上空转 |

### 2.3 底层硬件诊断依据：6 项核心 NCU 指标（附录 E & F）

| NCU 指标名称 | 物理含义 | 论文参考线 | 重点关注阶段与典型动作 |
| :--- | :--- | :--- | :--- |
| `sm__throughput.avg.pct_of_peak_sustained_elapsed` | SM 计算吞吐利用率 | `> 60%` | 算法重构 / 并行映射；偏低时优先展开 Grid 并行度或排查访存受限 |
| `launch__grid_size` | 全局启动的 Block 总数 | 远大于 SM 数 | 算法重构 / 并行映射；过小时 SM 空转或尾波严重，需展开独立维度 |
| `sm__warps_active.avg.pct_of_peak_sustained_active` | 活跃 Warp 占用率 | `> 50%` | 并行映射 / 张量分块 / 访存；偏低多因 `BLOCK` 过大吃爆寄存器/SMEM，需缩 Tile 或调 `num_warps` |
| `dram__throughput.avg.pct_of_peak_sustained_elapsed` | 全局显存带宽利用率 | 视算子类型 | 算法重构 / 张量分块 / 访存；过高说明片上复用差，需算子融合或增大 `BLOCK` |
| `lts__t_sector_hit_rate.pct` | L2 缓存命中率 | 越高越好 | 张量分块 / 访存；偏低时调整 `BLOCK` 或引入 Swizzle 改善局部性 |
| `smsp__warp_issue_stalled_memory_dependency_per_warp_active.pct` | 访存依赖停顿占比 | `< 20%` | 张量分块 / 访存；`> 20%` 时调大 `num_stages`（2/3/4）开启多缓冲流水线 |

---

## 三、实验设计与核心结果

### 3.1 实验环境、基准与评价指标
- **硬件与软件**：主实验在 **NVIDIA RTX 4090**（24 GB GDDR6X，Ada Lovelace，128 SMs）上完成，扩展硬件包括 RTX 5090、NVIDIA H20 与 RTX PRO 6000；软件栈为 CUDA 13.0、PyTorch 2.9.1、Triton 3.5.1；主驱动模型为 **GPT-5.1**，扩展模型为 **Claude Opus 4.5**。
- **评测基准**：
  - **KernelBench（250 题）**：Level 1（100 个基础算子）、Level 2（100 个融合算子）、Level 3（50 个完整网络如 AlexNet、ResNet、ViT）。
  - **TritonBench（真实生产验证）**：选取 GitHub 生产仓库中的 Flash Attention、RoPE Embedding、INT8 Dequant MatMul，对比人类专家手写 Triton 内核。
- **核心指标**：
  - **Success Rate**：成功编译并通过数值正确性验证的任务占比；
  - **$\text{Fast}_1$ Rate**：正确且执行速度快于 PyTorch Eager（加速比 $>1.0\times$）的任务占比；
  - **Speedup**：在正确内核上相对 PyTorch Eager 的平均加速比。

### 3.2 主实验：KernelBench 全面性能对比（Table 1）

| 方法 | L1 Success | L1 $\text{Fast}_1$ | L1 Speedup | L2 Success | L2 $\text{Fast}_1$ | L2 Speedup | L3 Success | L3 $\text{Fast}_1$ | L3 Speedup |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Torch Compile (default) | 100% | 72% | 1.09× | 100% | 84% | 1.38× | 100% | 92% | 1.36× |
| DeepSeek V3.2 | 34% | 11% | 0.99× | 40% | 17% | 0.88× | 36% | 14% | 0.84× |
| ChatGPT 5.1 | 60% | 18% | 0.90× | 60% | 32% | 1.13× | 66% | 24% | 0.91× |
| AutoTriton (RL) | 36% | 9% | 1.20× | 55% | 22% | 0.96× | 56% | 26% | 0.83× |
| CudaForge (Agent) | 100% | 56% | 1.43× | 100% | 90% | 2.00× | 100% | 72% | 1.30× |
| **EGG (Ours)** | **100%** | **72%** | **1.83×** | **100%** | **100%** | **2.73×** | **100%** | **94%** | **1.52×** |

- **整体结论**：EGG 全基准达成 **100% 正确率**，平均相对 PyTorch Eager 加速 **2.13×**（相对 Torch Compile 加速 **1.60×**），在融合算子（Level 2）上实现 **100% $\text{Fast}_1$** 与 **2.73×** 加速。
- **搜索效率对比**：同等 RTX 4090 + GPT-5.1 条件下，EGG 单任务平均耗时约 **20 分钟**、消耗约 **50,000 输出 Token**；对比基线 CudaForge 需约 **30 分钟**、消耗约 **110,000 输出 Token**，EGG 成本砍半且效果更优。

### 3.3 消融实验与分阶段累积贡献（Table 2 & Figure 4）

| Multi-Seed | Algo Refine | HW Tune | Multi-Agent | 综合 $\text{Fast}_1$ | 平均 Speedup | 核心结论 |
| :---: | :---: | :---: | :---: | ---: | ---: | :--- |
| ✓ | ✓ | ✓ | ✓ | **87.6%** | **2.13×** | 完整框架，上限与稳定性兼得 |
| ✓ | ✓ | ✓ | — | 74.0% | 1.67× | 去掉多智能体角色隔离后性能与正确率明显退化 |
| — | ✓ | ✓ | ✓ | 78.4% | 1.84× | 去掉多种子后复杂任务易早熟收敛（L2/L3 收益最明显） |
| — | ✓ | — | ✓ | 60.8% | 1.52× | 仅算法重构：上限较高但缺乏硬件兑现，稳定性差 |
| — | — | ✓ | ✓ | 72.0% | 1.46× | 仅硬件调优：加速更稳但受限于糟糕的初始算法上限 |

**分阶段平均累积加速轨迹（Figure 4，相对初始种子内核）**：

| 优化阶段 | Multi-Seed 初始内核 | Algorithmic Refinement | Parallel Mapping | Tensor Tiling | Memory Optimization |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **相对初始内核累积加速比** | 1.00× | 2.00× | 2.37× | 2.63× | **2.81×** |

### 3.4 典型案例轨迹：分组 3D 转置卷积（Table 3）

任务规格：`batch=16, channels=32, kernel=(3,5,7), stride=(2,2,2), groups=4`。

| 优化阶段 | 具体实现与关键诊断动作 | 延迟 (ms) | 相对 PyTorch 加速比 |
| :--- | :--- | ---: | ---: |
| PyTorch Eager | 原生库参考基线 | 20.78 | 1.00× |
| Seed 1 | 反向映射策略（含昂贵除法/取模与分支发散） | 29.62 | 0.70× |
| Seed 2 | 朴素嵌套遍历（算术强度极低） | 76.04 | 0.27× |
| Algorithmic Refinement (S1) | 改为正向映射 + 块内累加 | 19.41 | 1.07× |
| Algorithmic Refinement (S2) | 诊断低算术强度 → 重构为 **`im2col` 矩阵乘**（胜出入选） | 12.38 | 1.68× |
| Parallel Mapping | NCU 显示 SM 利用率低 → 将输出像素、输出通道、分组映射到三维 `program_id` | 10.78 | 1.93× |
| Tensor Tiling | 基于寄存器/SMEM 分析，用 `@triton.autotune` 在 3 组 `BLOCK_M/N/K` 中择优 | **9.20** | **2.26×** |

### 3.5 真实生产算子、跨硬件、跨模型与编译器扩展对比（Table 4–9）

**真实生产算子（TritonBench，对比 GitHub 人类手写 Triton 内核）**：

| 真实 LLM 生产算子 | TritonBench 原版耗时 | EGG 生成内核耗时 | 相对手写内核加速比 |
| :--- | ---: | ---: | ---: |
| Flash Attention | 0.046 ms | **0.037 ms** | **1.24×** |
| RoPE Embedding | 0.072 ms | **0.044 ms** | **1.63×** |
| INT8 Dequant MatMul | 0.067 ms | **0.062 ms** | **1.08×** |

**跨平台、跨模型与更强编译器基线汇总（附录 A & B）**：

| 评测维度 | 测试配置 / 对比对象 | Success | $\text{Fast}_1$ | 平均 Speedup |
| :--- | :--- | ---: | ---: | ---: |
| 跨硬件（全量 L1–L3） | NVIDIA RTX 5090（Blackwell，170 SMs） | 100% | 84% | **2.31×** |
| 跨硬件（Level 2） | NVIDIA H20（Hopper，96GB HBM3） | 100% | 88% | **3.23×** |
| 跨硬件（Level 2） | NVIDIA RTX PRO 6000（Blackwell） | 100% | 93% | **2.95×** |
| 跨模型（Level 2） | Claude Opus 4.5 + EGG | 100% | 99% | **2.95×** |
| 强编译器对比（L1 / L2 / L3） | `torch.compile (max-autotune)` vs EGG | 100% | 66/87/84% vs **72/100/94%** | 1.04/1.51/1.48× vs **1.83/2.73/1.52×** |
| 传统编译器对比（25 题子集） | TVM Relax vs EGG（几何均值） | — | — | 1.23× vs **1.92×**（EGG / TVM = **1.56×**） |

---

## 四、局限性评述与对国产异构算子优化的启示

### 4.1 论文局限与评测边界
1. **依赖人工专家先验（附录 G 自承）**：阶段规则卡与算法菜单完全人工预置，难以发现超出专家既定范式的非常规内核设计。
2. **缺乏跨阶段联合探索（附录 G 自承）**：每阶段仅贪心保留单最优解 `best`，局部最优的 Grid 映射搭配后续 Tiling 未必是全局最优（未来可改为保留 Top-$k$ 候选传播）。
3. **单 Shape 特化与评测严谨度边界**：KernelBench 每题仅测一组固定、通常为 2 的幂次对齐的静态 Shape，缺乏非对齐尾块（如 `1003`、`4097`）多尺度泛化验证，也未引入共享设备噪声下的配对统计晋升与分项墙钟成本台账。

### 4.2 可直接借鉴的工程与论文写作要点
- **参数解耦与上下文卫生**：在参数搜索空间中按“并行映射 → 分块 → 访存流水”分层冻结，切换策略时清空旧探索上下文、仅传递压缩后的结构化诊断 JSON，能有效防止轻量模型在长程迭代中发生目标漂移。
- **高频语法红线 + `Bad/Good` 对比排错**：将目标 DSL（如 TileLang-Hygon / `gfx936`）最常见编译坑前置进 Prompt，并在 Debug Prompt 中用正反示例约束行级根因输出，可大幅压缩无效修复预算。
- **高说服力的实验叙事结构**：采用“全基准主表 + 正交消融表 + 阶段累积加速曲线 + 单算子逐步演进拆解表”四件套，同时明确突出**多 Shape 泛化、非对齐尾块校验、硬件计数器缺失下的鲁棒诊断、以及配对统计确认**等差异化贡献。
