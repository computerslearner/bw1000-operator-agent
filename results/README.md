# 实验记录

这里保存你实际运行的 JSON、日志与分析。文件应关联源码 SHA、形状、精度、GPU、环境、计时范围和原始组数据。

- small/medium/large 是同一卡上的输入规模，不是不同机器。
- agent 的 live、grid、replay 必须保留模式标记；回放不能冒充真实调用。
- 正式实验另留未参与调优的测试形状。共享服务器开发结果不能直接当作论文的最终性能结论。
- Git 默认不提交运行数据；需要保留的证据另外归档，部署与 pull 不会删除远程原始结果。

## 当前磐智204 / RTX 5090

当前平台证据维护在 [panzhi204-rtx5090](panzhi204-rtx5090/)：环境、依赖冻结、22 项单元测试、独立 CUDA ReLU、三个算子各 32 个正确性用例、五份计时报告及四候选固定顺序搜索均已验证。入口见 [validation-summary.json](panzhi204-rtx5090/validation-summary.json)。固定顺序搜索没有调用模型；真实 Agent 模型服务由用户选择稍后配置，Profiler 尚未在此平台验证。

失败观察目录保留首次 Python 3.11 mock 目标解析和缺少 setuptools 的完整原始记录；顶层报告为修复后重跑结果。此目录是 RTX 5090 的独立观察，不覆盖以下历史 L40 结果。

## 历史 L40 随课程提供的真实记录

| 文件 | 可以说明什么 |
| --- | --- |
| relu-small/medium/large.json、reduce-sum.json、add-relu.json | 早期三种规模和不同算子的真实计时；保留原始组数据与当时源码 SHA |
| relu-validated.json | 更新后的评测器，先通过完整 32 用例再测量；记录候选和评测器 SHA |
| grid.json、grid-validated.json | 固定顺序基线，分别为 4 次和 2 次尝试；没有模型决策 |
| agent-live.json | 最初 Chat 请求超时的失败观察，best 为 null，不能用来回放成功 |
| agent-qwen3-validated.json | 真实模型两轮：256→工具反馈→128；包含原始请求、回复和完整工具报告 |
| model-*.json | 定位模型模板问题时的原始探测；有失败也有成功 |
| exercise-not-implemented.json | 空白 CUDA 练习的真实编译失败；提醒你手写实现后再运行，不是环境故障 |
| replay-validated.json | 在 WSL 对成功轨迹的离线回放，不调用模型或 GPU |
| profiler.log | 独立小 ReLU 的 Nsight Compute 输出；可观察小 grid 利用率，不能直接作为正常计时 |

成功轨迹的第二次 prompt 已包含第一次实测 latency_ms，可以直接检查反馈是否真的送回模型。模型说出的原因仍是待验证假设。当前数据来自共享服务器，部分测量有其他负载；本轮后段 grid 与 live 验证也有时间重叠，仅用于运行验证，不作为策略性能比较。
