# 算子实现、性能优化与 Agent 实训

目标：你能从参考计算出发，手写 CUDA 算子，测准速度，解释优化，再把工具交给模型调用。教材按能力顺序组织，不按固定周数赶进度。

**从这里开始：[学习手册](docs/学习手册.md)。** 开头是整体路线、每阶段交付物和“第一次作业：CPU ReLU”；先按这份作业开始。

| 入口 | 内容 |
| --- | --- |
| [学习手册](docs/学习手册.md) | 必要理论、源码阅读、跟写、独立任务和验收命令 |
| [源码地图与来源](docs/sources.md) | 四个 GitHub 工程的固定提交、实际文件和函数 |
| [环境和运行](docs/环境和运行.md) | WSL、当前 RTX 5090、历史 L40、同步命令和验证状态 |
| [exercises](exercises/) | 你要自己完成的代码，默认自测加载这里 |
| [solutions](solutions/) | 可运行参考解答，做完再对照 |
| [tests](tests/) | 工具逻辑与参考实现测试 |
| [实施清单](tasks/todo.md) | 本工程制作进度及仍待验证的部分 |

## 本地第一步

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

当前服务器课程目录为 `/disk2/hanlingkang/operator-agent-study`，VS Code 连接 `company-server` 后打开此目录。GPU 使用管理页的 GPU 1，即系统 index 0 的 RTX 5090，运行入口为 `bash scripts/run_gpu.sh`。平台环境与结果见上面的“环境和运行”；历史 L40 结果保留原标签。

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
