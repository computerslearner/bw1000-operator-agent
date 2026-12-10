# 实验记录

## 当前 202 执行平台（2026-11-21）

当前源码与文档部署到 `/home/zhouhaojie/hanlingkang/operator-agent-study`，Windows／VS Code 连接别名为 `panzhi202`。202 的迁移清单、环境、测试和计时证据维护在 [panzhi202-rtx5090](panzhi202-rtx5090/)，后续步骤见 [202 执行计划](../tasks/plan.md#202-服务器执行计划2026-11-21)。旧 `panzhi204-rtx5090`、历史 L40 以及 `learning/` 记录保留其原始设备和运行身份，不因为重新上传就变成 202 实测。

本次 51 项测试全部通过，六个基础算子和 MatMul 分块版本检查通过，7 份小规模 benchmark 以及两候选 grid／student／replay 通过。最终复制基线为 640 文件；另外取回原 204 上本地缺失的 22 个文件，并恢复原机完成的 `exercises/cuda_ops.cu`。原机 606 文件只读快照、来源清单和合并记录保存在本目录。新机未调用真实模型，所有本次性能仅作共享设备开发验证。

这里保存你实际运行的 JSON、日志与分析。文件应关联源码 SHA、形状、精度、GPU、环境、计时范围和原始组数据。

- small/medium/large 是同一卡上的输入规模，不是不同机器。
- agent 的 live、grid、replay 必须保留模式标记；回放不能冒充真实调用。
- 正式实验另留未参与调优的测试形状。共享服务器开发结果不能直接当作论文的最终性能结论。
- Git 默认不提交运行数据；需要保留的证据另外归档，部署与 pull 不会删除远程原始结果。

## 第 0—2 课个人交付

- [第0—1课：工程、CPU参考实现与正确性](learning/01_reference/README.md)
- [第2课：独立CUDA ReLU与Python扩展](learning/02_cuda_relu/README.md)

2026-11-17整理，验收环境为磐智204的个人RTX5090环境；各阶段保留完整输出、源码SHA256及验证版本快照。当前练习代码继续在服务器项目中维护；Windows/WSL的记录副本不改变各自的练习文件。第1课三个CPU算子各32例、第2课独立程序15组和扩展三种block各32例通过。

## 第 3 课计时记录

[阶段记录、独立任务与代码对照](learning/03_timing/README.md)保留原有三批结果，并新增自己的计时器“保留/删除/恢复同步”的完整实验。32例正确性与27项测试通过；60组原始观察中，删同步12组读取失败如实保存且不参与比较。代码、解释和正确性/性能报告齐备，下一课为ReduceSum。不同观察和历史报告分别保留。

## 第 4—5 课记录

- [第4课：ReduceSum与同步实验](learning/04_reduce_sum/README.md)：正确性、形状迁移、空维度、同步和浮点顺序证据。
- [第5课：block单因素实验](learning/05_optimization/README.md)：可重复实验脚本、三轮36份正确性/性能报告、360行组平均计时与结论。第三轮及脚本由助手按用户要求完成，36项回归通过；Profiler硬件指标仍待权限具备后补采。

## 第 6—7 课记录

- [第6课：Add+ReLU融合](learning/06_fusion/README.md)：四种 block 正确性、三种规模首轮性能和融合数据流分析。
- [第7课：最小优化 Agent](learning/07_agent/README.md)：单次评测工具、预算搜索、固定策略、自写反馈循环和 GPT-6.1-sol live 轨迹；四种模式统一复测已保存。
- [五组基础任务新增算子](learning/08_basic_ops/README.md)：在保留 ReLU、ReduceSum、Add+ReLU 的基础上新增 Softmax、RMSNorm、MatMul，并接入同一 benchmark。
- [第5周 MatMul/Profile 原始证据](learning/09_matmul_profile/README.md)：202 上四组形状、朴素/共享内存/寄存器复用三候选的两轮 Event/wall、p90 和五组原始样本。
- [第5周 Softmax/RMSNorm/ReduceSum 研究](learning/09_reduction_profile/README.md)：逐阶段参考代理、warp 归约候选、正确性、计时和 Agent 入口。

本周分享稿见 [week4_basic_ops_agent/README.md](../week4_basic_ops_agent/README.md)，包含学生视角的代码、结果、加速比和 Agent 四模式对照。

## 第 6 课融合记录

[Add+ReLU实现、正确性和首轮性能](learning/06_fusion/README.md)：四种block各32例通过，三种规模本轮wall加速比约2倍，原报告与源码快照保留；Profiler硬件指标待补。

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
