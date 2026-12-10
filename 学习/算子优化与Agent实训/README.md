# 算子实现、性能优化与 Agent 实训

目标：你能从参考计算出发，手写 CUDA 算子，测准速度，解释优化，再把工具交给模型调用。教材按能力顺序组织，不按固定周数赶进度。

**当前执行约定（2026-11-23用户确认）：**202 / RTX 5090通常用于学习掌握技能与预实验；在BW1000/DCU上沿既有工程逐步实施毕设。每项学习都说明对应的毕设阶段，教学一次一个任务，保留baseline→Profile→假设→改核→正确性→复测。助手运行结果与本人掌握分别记录。

**本周测评标准：**[共享算子规范v2.0](../../流程/share/本周共享算子统一任务规范_v2.0.md)；[当前学习与毕设衔接计划](../第二周任务/韩灵康_第二周学习与毕设衔接计划.md)维护实施顺序和长期v6工程入口。本周六基础任务采用F32-v1，两融合采用F16-RND-v1。八项CUDA数值规则已共同冻结，新入口验收、必测基线计时与Agent技术收尾见[当前交付](results/learning/11_v2_f32/README.md#本周自动化技术收尾与交付2026-11-26)；本人手动复跑已取消，并发负载限制性能收益验收。旧FP16结果和旧计时协议保留历史身份，DCU仍独立验证。

**学习资料入口：[学习手册](docs/学习手册.md)。** 开头CPU ReLU等内容供初学时参考；接手已有进度时按上述衔接计划继续，不重做已掌握任务。

**202 历史进度：**已复制现有成果并恢复原204上完成的CUDA源码，部署时51项测试及旧任务检查通过。后续助手全量对照见[实测报告](week5_matmul_profile/算子基线与优化实测报告.md)和[T19](tasks/todo.md#t19-助手先行全量对照与阅读报告2026-11-23)，属于旧学习协议证据。[原202执行计划P2](tasks/plan.md#p2复现-matmul-联合搜索并建立新平台基线)保留为历史实验路线；新测评口径以上述v2.0为准。

| 入口 | 内容 |
| --- | --- |
| [本周工作与算子版本对照说明](week5_matmul_profile/本周工作与算子版本对照说明.md) | 八项算子通俗例子、六个FP32矩阵乘版本、优化成败、测试与Agent实际进展 |
| [学习手册](docs/学习手册.md) | 必要理论、源码阅读、跟写、独立任务和验收命令 |
| [源码地图与来源](docs/sources.md) | 四个 GitHub 工程的固定提交、实际文件和函数 |
| [202服务器CUDA算子源码压缩包](exports/202_CUDA算子源码.zip) | 当前磁盘源码快照，含11个CU文件、原目录结构、说明和SHA256清单 |
| [环境和运行](docs/环境和运行.md) | WSL、当前 RTX 5090、历史 L40、同步命令和验证状态 |
| [补充学习路线](docs/补充学习路线.md) | 对齐韩灵康26周计划：计时统计、Nsight、精度协议、Triton、IR与文献复现 |
| [exercises](exercises/) | 你要自己完成的代码，默认自测加载这里 |
| [solutions](solutions/) | 可运行参考解答，做完再对照 |
| [tests](tests/) | 工具逻辑与参考实现测试 |
| [202 服务器执行计划](tasks/plan.md#202-服务器执行计划2026-11-21) | 新机部署、六算子复现、联合搜索和后续 Agent 研究 |
| [第 5 周 MatMul/Profile](week5_matmul_profile/README.md) | 四种形状、朴素/共享内存/寄存器复用对照、原始计时与 Profiler 证据 |
| [第 5 周手动实践](week5_matmul_profile/手动实践手册.md) | 逐条完成 Softmax、RMSNorm、ReduceSum、MatMul 的正确性、计时、阶段代理、Profiler 和 Agent |
| [实施清单](tasks/todo.md) | 本工程制作进度及仍待验证的部分 |

## 服务器学习第一步（当前推荐）

只开一个 VS Code 窗口即可：Remote SSH 连接 `panzhi202`，打开 `/home/zhouhaojie/hanlingkang/operator-agent-study`。在资源管理器中打开 [学习手册](docs/学习手册.md)，按 `Ctrl+Shift+V` 预览；在同一个窗口打开 `exercises/` 写作业，用“终端 → 新建终端”运行命令。

**学习顺序：** 手册开头“第一次作业：CPU ReLU” → 第 0—1 课 → 第 2 课 CUDA ReLU → 第 3—6 课计时、归约、优化和融合 → 第 7 课工具与 Agent → 第 8 课扩展。各课都包含理论、指定源码、手写任务和验收要求。

按周推进时，将[补充学习路线](docs/补充学习路线.md)穿插到对应原课中：第2周补原始CSV和p90，第5—9周补性能证据，第10—13周补复杂算子精度、冻结协议与实验收口，后续再学Triton和IR。先完成自己的CUDA基线，不用现在同时学习所有拓展。

第一次先编辑 `exercises/reference.py` 的 `relu(x)`，保存后在远程终端执行：

~~~bash
cd /home/zhouhaojie/hanlingkang/operator-agent-study
bash scripts/run_gpu.sh -m operator_bench.check --target exercises --device cpu --task relu
~~~

初次出现 `NotImplementedError` 表示作业还没写。CPU 练习完成后再进入 CUDA；此时 `exercises/cuda_ops.cu` 中的 `#error` 是待完成提示，不是环境故障。`--target exercises` 检查自己写的实现，`--target solutions` 检查参考答案。

当前将服务器作为作业编辑位置，笔记放 `results/learning/`。WSL 可保留为离线副本；以后更新课程时先合并服务器上的个人修改，不要用整包上传覆盖作业。

## 可选：在本地 WSL 学习

在 WSL：

~~~bash
cd /home/cyrus/operator-agent-study
source .venv/bin/activate
python scripts/env.py
python -m operator_bench.check --task relu
~~~

最后一条初次会报“请手写 ReLU”，这是作业未完成的正常提示。编辑 exercises/reference.py 后重跑。需要核对教学环境时，显式选择答案：

~~~bash
python -m operator_bench.check --target solutions --task relu
python -m unittest discover -s tests
~~~

**测试通过参考答案 ≠ 自己完成作业。** exercises 中的待实现位置是教学任务；运行工具和参考实现不使用这些占位代码。

当前服务器课程目录为 `/home/zhouhaojie/hanlingkang/operator-agent-study`，VS Code 连接 `panzhi202` 后打开此目录。GPU 为 202 上物理 index 0 的 RTX 5090，通过新机 UUID 选择，运行入口为 `bash scripts/run_gpu.sh`。平台环境与结果见上面的“环境和运行”；历史 L40 结果保留原标签。

## 学习顺序

| 课 | 完成后你应当能做什么 |
| --- | --- |
| 0—1 | 解释张量与测试规则，自己写参考计算和反例 |
| 2 | 独立写 CUDA ReLU，解释每个线程处理哪个元素，并从 PyTorch 调用 |
| 3 | 写出可信计时，区别设备时间、完整调用和编译成本 |
| 4—5 | 写行归约，用一次单因素实验检验性能假设 |
| 6 | 写 Add+ReLU 融合，解释访存量和启动次数变化 |
| 7 | 写预算搜索、工具接口和最小反馈循环，接入现成模型 |
| 8 | 继续 Softmax/RMSNorm/MatMul，并规划 DSH 和 DCU 迁移 |

每部分交“自己写的代码 + 原始结果 + 一页以内说明”。作业代码放 exercises，个人记录放 results/learning/；具体目录和验收条件见学习手册开头。第一次交 exercises/reference.py 中的 relu，以及 results/learning/01_reference/README.md。

旧 tutor 归档在 Windows 的 `D:/Job/毕业设计/学习/tutor成果归档/`；WSL 对应 `/mnt/d/Job/毕业设计/学习/tutor成果归档/`。本工程是新的学习入口，旧源码和笔记仍可查阅。

历史 L40 课程验证包括：19 项工具与参考测试；三个 CUDA 算子各 32 个用例；一次真实 Qwen3 模型与 GPU 的两轮反馈；Nsight Compute 采集。当前 RTX 5090 的独立记录与局限见 [环境和运行](docs/环境和运行.md)。这份课程交付不代表你已经完成其中的手写作业。

### 2026-11-26：本周Agent对照收尾

ReduceSum与MatMul已按原共同条件完成四组新的fixed/live开发对照，419份证据、80份正常报告和26,400行CSV核对完成；两组ReduceSum均保留原1段，MatMul均记录BK32为观测最佳。读取[四组结果、模型反馈与成本](results/learning/11_v2_f32/README.md#fixedlive共同条件下的四组执行2026-11-26)或[预算轨迹汇总](results/learning/11_v2_f32/fixed-live-comparison/summary.json)。容差校准/共同冻结、同学独立复跑及最终交付核对仍待完成，当前不宣称正式验收或策略优势。

### 2026-11-26：OP01容差校准记录

Add+ReLU已完成21例CUDA校准诊断、10种受控错误检出及164项回归；原始atol=rtol=1e-6保持不变，候选最大绝对误差为0。查看[误差、检错例子和逐例记录](results/learning/11_v2_f32/README.md#op01-addrelu容差校准实验2026-11-26)。当前等待双方登记确认，仍是provisional；其余7项校准及独立复跑继续逐项推进。

### 2026-11-26：八项CUDA校准实验完成

**当前技术收尾已完成：**[八项覆盖表、计时、Agent与交付说明](results/learning/11_v2_f32/README.md#本周自动化技术收尾与交付2026-11-26)汇总八项16版本数值通过、57个主评测形状及四组新fixed/live；完整201项测试通过。用户本人手动复跑已取消，人工独立复现未代填。当前采集存在其他GPU作业，性能收益暂不验收，默认配置保留。

**冻结入口已接入：**[新数值评价入口与OP01实测](results/learning/11_v2_f32/README.md#冻结数值评价入口接入2026-11-26)读取当前冻结登记；14项新测试、194项完整回归及全部绑定检查通过。OP01首次新运行21例为pass，tolerance_status=frozen；本轮没有性能测速，其余七项新入口复跑仍待逐项推进。

**当前确认状态：**用户已进一步明确“都已经确认了”，双方确认已登记到[共同容差确认表](configs/tolerances_weekly_v2.json)，八项数值规则全部frozen，版本weekly-v2.0-cuda-numeric-rules-20261126；原阈值不变。新数值评价入口已接入，历史校准/测速保留原状态；计时/Agent正式接入及独立复跑分别推进。

OP01—OP08现已完成执行者校准记录：133组用例、283次候选—用例检查，75个预设错误实验及3个漏舍入路径探针全部检出，最终180项回归通过。阅读[八项误差表、检错方案与舍入例子](results/learning/11_v2_f32/README.md#八项容差校准汇总2026-11-26)，或下载[历史校准对照CSV](results/learning/11_v2_f32/tolerance-calibration/comparison.csv)。当前数值规则已共同冻结；独立复跑及最终共同交付继续待办。
