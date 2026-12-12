# K7 生成—模型优化联动：公开全形状实测

2026-12-12 完成。八题均以 handoff02 登记的 K7 原始导出为唯一父版，最终版为当时独立采用的模型子版或保留父版；没有引入手工冠军替换。旧 `bw1000-project-blind01` submission 的原源码作为第四参照，仅在本轮公开 D01–D08 复测。**本轮结果不能改称旧盲评成绩，也不能更新旧 E1 判定。**

最终观测为 `recovery03`，物理卡 `0000:86:00.0`（HIP 4）。协议 SHA-256：`9e596cab91c927eaebc549ae1f5f32882b132dd0a205b70c81c5373f86edd66a`。测量代码 Git 提交 `91c32cb`，固定模块与运行时的完整字节身份见 [协议](recovery03/protocol.json) 和 [代码快照索引](code/manifest.json)。

## 结果与含义

以下为每题全部八形状的等权几何均值。先计算每形状三个进程的比值 GM，再对八形状取 GM；没有挑最快进程或删除退化点。比值均为左侧耗时/右侧耗时，大于 1 表示右侧更快。

| 算子 | K7父/联动最终 | PyTorch/K7父 | PyTorch/联动最终 | 旧交付/联动最终 |
|---|---:|---:|---:|---:|
| Add+ReLU | 1.0000 | 1.4061† | 1.4051† | 1.0023 |
| ReduceSum | 1.0230 | 2.1862 | 2.2354 | 0.9273 |
| Softmax | 1.0515 | 0.6687 | 0.7037 | 0.3872 |
| RMSNorm | 1.0598 | 3.5726 | 3.7772 | 0.5453 |
| MatMul | 1.0182 | 0.3183 | 0.3238 | 1.0713 |
| LayerNorm | 1.0792 | 1.2766 | 1.3783 | 0.4611 |
| Residual+RMSNorm | 1.0000 | 5.3848† | 5.3469† | 0.4045† |
| MatMul+Bias+SiLU | 1.0000 | 1.0397 | 1.0397 | 0.5989 |

† 数值完整，但唯一允许的稳定性复查后仍有一个形状不合格，只作描述值，不能称完整集合的稳定收益。Add 的 PyTorch 配对为 D07；Residual 的 PyTorch 及旧交付配对为 D03。原主测、复查及所有 A/A 都保留，不继续追加到通过为止。

八题×八形状的父/最终等权 GM 为 **1.02855×**。五份采用子版都仅改变 D07 的设备图，其余七形状图保持原状。D07 的父/最终分别为 ReduceSum **1.20196×**、Softmax **1.50290×**、RMSNorm **1.58992×**、LayerNorm **1.81916×**、MatMul **1.14926×**，五点均达到各自冻结门槛；各题全形状表现见上表。当前联动实现主要证明了定点修改能力。

Add、投影融合及 Residual 的父/最终源码、plan、设备图相同，增量严格记为 **1.0**，不将 A/A 波动计入模型贡献。Residual 是复用 handoff01 保留原父版的裁决；其 D07 是本次公开形状标签，不能冒充历史 Residual 工程任务的模型优化目标。

“原成绩还能剩多少”采用本轮直接旧交付/联动最终比较。Softmax、RMSNorm、LayerNorm、投影融合的全形状比值分别约为旧实现吞吐的 **38.72%、54.53%、46.11%、59.89%**；这些直接集合均稳定。MatMul 的联动版相对旧交付略快，但仍显著慢于同卡 PyTorch。所有 64 点的旧交付/联动最终 GM 为 **0.62567**；因 Residual D03 未稳定，整体 **62.57% 只作描述值**，不能作为已确认的整体保留率。没有用旧盲评数字与新数字相除。

本公开集合的五基础任务中，只有 **ReduceSum、RMSNorm 两题**同时具有完整稳定窗口和对 PyTorch 的全形状 GM≥1.2。Add 数值达到但稳定性未通过；Softmax、MatMul 的 GM 未达到。此结论只涉及本轮公开集合。

## 覆盖、冻结与身份

- 八题各 D01–D08，64 个公开形状；最终采用窗口每形状三个独立进程，四方数值/功能/生命周期 **768/768 个形状—进程—实现组合通过**。33 个实际新工作进程的全部窗口均保留，包含三题各一次三进程复查。
- D07 为七条 handoff02 交付轨迹的开发目标，D05 为登记回归点；另六形状是公开登记开发形状，相对旧双形状计时属于扩展复测，**不是未见样本**。Residual 单列复用关系。
- 原始模型响应重新生成的 diff 与 CandidateStore、导出、采用回执逐项一致；21 份不同源码/manifest 快照与编译包全部核验。实际 grid、block、发射数、工作区和二进制摘要见 [编译身份审计](compiled-identity.json)，不能仅以请求的 threads=128 代替实际启动事实。
- 旧 submission 的 patched source 快照漏存部分 `change.diff`。其源码与 manifest 均与原 CandidateStore 匹配，原 CandidateStore 的补丁也已核验并保存；没有重新编写旧实现。父/子与旧交付是不同谱系，除明确相同处外不假设父子关系。
- 全部对比使用同卡、相同输入、相同数值契约。模型和旧交付均通过 `optimization.prepared_source.prepare` 加载编译包；每次调用重新分配输出及所有图工作区，执行完整发射。PyTorch 路径同样返回新输出；融合采用契约等价的分步路径，不使用省略舍入的快捷实现。
- 两次 A/A/实现/形状在跨实现配对前冻结门槛 `max(3%,3d)`；IQR≤10%、A/A 漂移≤10%、三进程速度比跨度≤10%。Event 单次与 wall 均保留，结论固定使用 wall 完整调用，没有选择最快计时器。
- 数值普通输入为公开 seeds 2026/2027，另含 zeros、tail probe、同一 prepared 调用的原地输入更新及旧输出保护。Residual 另含每列宽的 U 分子/分母舍入反例。

原始 `cold` 字段是在正确性检查之后测得的 prepare 加首次调用耗时，**不是进程冷启动或冷编译**，不用于收益判定。正常调用的稳态边界与此前毕业指标工作分别保留。

## 成本及失败记录

| 范围 | 实际提案服务请求 | tokens | 模型服务秒 |
|---|---:|---:|---:|
| 本轮选定八个 K7 父版的生产链，含失败 | 12 | 115296 | 2826.725 |
| 七条选定 F3 轨迹及 Residual 复用轨迹，含保留/失败/重复 | 16 | 187628 | 2458.412 |
| handoff02 全部反馈对照，另一个统计范围 | 128 | 2109389 | 20954.934 |
| 本次公开复测新提案 | 0 | 0 | 0 |

选定优化链中的 14 个 handoff02 请求已经包含在 128 次研究请求里，不能相加。生成 release 摘要另有 32 次/409081 tokens 的阶段队列统计，与选定父版生产链范围不同，也不相加。无登记计费单价，不推算货币费用。Codex 编写/运行评测与源模型提出内核补丁的分工分别记录，未把工程协助写成作者本人掌握或无人介入。

最终有效观测：21 份不同源码包的构建墙钟 **265.747 秒**；33 工作进程墙钟合计 **933.058 秒**；其中验对约 **70.526 秒**、计时阶段约 **661.899 秒**，两者包含在进程墙钟内；最终观测实际经过 **1262.816 秒**。三类成本不能重复相加。此前环境恢复与失败成本逐次列在 [成本账本](costs.json)。

先前失败原样保留：固定 Docker 镜像维护后缺失；首次透明目录镜像的 Docker init 路径错误；恢复控制器先导入运行时、后绑定 HIP 的顺序错误；同卡准入不通过。最后增加有界重新采样，保持五采样、≤10%负载和≥8GiB余量的原门槛。没有重置模型预算、修改内核或放宽数值/噪声条件。

`recovery02` 的日志曾显示 12 个角色编译成功，按不同源码包去重实际为 **10**；最终账本以真实 receipt 为准。编译后出现忙碌的具体原因未确认，不将其写成已证明的驱动因果。`recovery01` 留有原生参考的检查/A/A，但未获得候选四方对比，未纳入最终成绩。

替代镜像为本地透明目录/链接脚手架，所有可执行运行时继续用原只读宿主挂载，**不是官方发行版镜像**；身份 `sha256:1dcedaa3229a479a7345d3ee014966b9c24fbdeeebb8dee572665eaf0cbbd67d`。已保存 rootfs、Docker save 包、inspect、非 root/只读根/无外部路由/单卡及合法编译与尾部验对证据。只对本次进程覆盖 IMAGE，未修改全局 `optimization/isolation.py`、共享服务或 production 分派；没有在宿主导入模型候选源码。

## 证据及复现

- [最终逐形状 CSV](recovery03/shapes.csv)：256 行，含四组比值、三个进程、门槛判定、目标/回归/其他标签及完整候选 ID。
- [逐进程配对 CSV](process-pairs.csv)：包括主测和复查，含双方完整调用中位耗时、输入摘要、PID/时间、PCI、源码/协议/原始回执绑定；相同源码的比值为 1.0，耗时留空而非伪造实测。
- [机器摘要](recovery03/summary.json)、[独立原始样本重算](recomputed.json)、[编译身份](compiled-identity.json)、[成本](costs.json)、[原模型来源](historical-generation-cost.json)。旧封存输入、种子和真值从未读取或导入。
- 完整 `evidence.zip` 保留逐次 JSON、raw Event/wall 样本、A/A、失败、源码及环境恢复包；[归档索引](archive.json) 记录 SHA-256。大型原件留在原证据目录，不上传 Git。

在仓库根目录进行本地标准库复算，不需要 GPU、模型或旧私有集：

```bash
python -m analysis.linkage_recompute <证据目录>/recovery03 --output <证据目录>/recomputed-local.json
```

本轮已实际在 BW1000 和 Windows 各重算，核对 21 份源码、696 组独立直接配对，结果一致。不是只解析一条命令；独立第三方人员仍待亲自执行。

在原 BW1000 工程恢复归档环境并新建公开观测，完整重复所有比较：

```bash
cd /srv/shaowenjie-storage/hlk
source env/activate.sh
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1
docker load -i results/engineering/operator_skills/handoff02_effects01/runtime-recovery/scaffold02/image.tar
python -m optimization.linkage_evaluation freeze --out results/engineering/operator_skills/REVIEWER_PUBLIC_ID --image sha256:1dcedaa3229a479a7345d3ee014966b9c24fbdeeebb8dee572665eaf0cbbd67d
python -m optimization.linkage_evaluation run --out /srv/shaowenjie-storage/hlk/results/engineering/operator_skills/REVIEWER_PUBLIC_ID
```

已完成观测的 `run` 仅复用冻结回执，不覆盖重测。新观测应使用新 ID 并记录自己的卡；须保有原 handoff02、K7 导出、CandidateStore 和正常工程依赖，克隆摘要不等于已经恢复运行环境。冻结代码和必要依赖快照见 `code/`，原始引用快照见 `references/`。

后续深挖应先针对公开性能反例扩展模型优化目标，特别是 Softmax 长行、MatMul 大矩阵、RMSNorm/LayerNorm 长行及两融合；采用全形状 GM、最差点和同卡强基线约束，检验冻结的新模型轨迹。当前仅 D07 的源码改动不足以恢复旧工程实现的多形状能力。本轮冻结评测已收口，没有继续调参或向旧私有最终集回流。
