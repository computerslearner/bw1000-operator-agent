# BW1000 项目独立盲评与 E0–E6 验收

版本 `bw1000-project-blind01`；唯一提交 SHA-256：`e3f5a20a23c5b1bdb8ff36c63c9aa244b75c4081f2b8f06a590341517a96f05f`。

五基础完整最终集合正确 **5/5**，达到 1.2× 的合格任务 **3/5**；项目 M2 判定：**True**。

本次三项达标均由主测三进程支持，所有已登记窗口稳定的达标项为 **3/5**，不依赖用复查替代主测来凑足三项。

这是项目自建独立盲评：最终集在调优前封存，具体形状、种子和真值未进入调优上下文；评价由同一项目账户下的隔离进程执行。没有导师材料或签认，也没有独立人员上机背书。

## 最终集合

| 任务 | 完整最终形状数 | 合格三进程 GM 范围 | 合格窗口最差点速度比 | 使用窗口 | 1.2× |
|---|---:|---:|---:|---|---|
| Add+ReLU | 8 | 2.3766–2.4001× | 2.1662× | primary | 通过 |
| LayerNorm（兼容） | 8 | 未确认 | 未确认 | 无合格窗口 | 未通过 |
| MatMul+Bias+SiLU | 8 | 1.2096–1.2186× | 0.6279× | primary | 通过 |
| MatMul | 8 | 0.3321–0.3342× | 0.1628× | primary | 未通过 |
| ReduceSum | 8 | 2.3130–2.3261× | 2.0717× | primary | 通过 |
| Residual+RMSNorm | 8 | 10.1360–10.1986× | 7.9494× | primary | 通过 |
| RMSNorm | 8 | 未确认 | 未确认 | 无合格窗口 | 未通过 |
| Softmax | 8 | 1.7756–1.7957× | 1.0659× | primary | 通过 |

五基础为 Add+ReLU、ReduceSum、Softmax、RMSNorm、MatMul。每题八个等权工程分布形状；两融合及 LayerNorm 分列。FP16 输入，ReduceSum 输出 FP32，其余输出 FP16；周 F32 不混入本次分母。

主测三进程全部合格则采用主测；仅主测不稳定时，允许一次事先登记的完整三进程稳定性复查。正确性失败或稳定的低收益不能借复查改选。原主测、复查和更严格的“所有窗口均稳定”诊断全部保留，阈值仍为 IQR≤10%、A/A偏差≤10%及 g=max(3%,3d)。毕业 1.2× 与改动收益门槛分别报告。

逐点回执由评价方保管。公开的最终逐点表使用不透明 case ID 和输入摘要；具体几何、种子、真值及私有原始包不进入调优/公开传输包。最终集合共64形状，其中七个主任务56形状、兼容任务8形状。

## 正常入口和公平调用

八题各三个日常新进程，共 24 次消费全部验对。预编译主路径为 `optimization.prepared_source.prepare`；使用明确源候选及编译包，不通过库回退冒充自研。固定输入缓冲，原地更新可见；改变缓冲或几何需要重新 prepare。每次调用正常分配新输出、工作区并完成所有发射。PyTorch 对手用相同输入、精度和中间舍入。两侧使用同一 weekly 完整调用计时器。

冷编译重建、进程总耗时、加载加首次调用、SDK导入与build分别保存。SDK比较用同一入选源码的调用方副本；历史原稿SDK的旧四形状成绩仍在 validation01，不与本次新版本合并。首次SDK导入产生字节码的副作用已隔离保留，原候选字节及manifest恢复原值。

## 五法与消融

48条真实轨迹、1767次真实提交；编译或数值失败0次。16/32/64是同一预算无关轨迹的合法前缀，不能当成三次独立搜索。独立重复来自三个预登记种子。Residual空间仅18，固定融合消融更小，实际耗尽分母保留。MatMul融合的三条网格轨迹各测完108计划，作为同空间全枚举对照。

| 任务 | 方法 | 32预算实际提交（三运行） | 32预算独立确认速度比中位数 | 确认均稳定 |
|---|---|---|---:|---|
| Residual+RMSNorm | random | [18, 18, 18] | 10.8090× | True |
| Residual+RMSNorm | grid | [18, 18, 18] | 10.7666× | True |
| Residual+RMSNorm | static | [18, 18, 18] | 10.7666× | True |
| Residual+RMSNorm | structural | [18, 18, 18] | 10.7666× | True |
| Residual+RMSNorm | calibrated | [18, 18, 18] | 10.8090× | True |
| MatMul+Bias+SiLU | random | [32, 32, 32] | 3.6010× | True |
| MatMul+Bias+SiLU | grid | [32, 32, 32] | 5.1086× | True |
| MatMul+Bias+SiLU | static | [32, 32, 32] | 未确认（2/3有选中确认） | False |
| MatMul+Bias+SiLU | structural | [32, 32, 32] | 未确认（1/3有选中确认） | False |
| MatMul+Bias+SiLU | calibrated | [32, 32, 32] | 3.8272× | True |

确认数据来自搜索结束后锁定的10个不同计划，在两个任务各三个新进程、三组新公开种子上的完整调用。预算或方法共享同一实现时复用确认原件，不重复算独立样本。投影融合 static 种子81043、structural 种子81017/81043，以及残差 fixed_fusion 种子81017，因原搜索校准/配对不合格而没有选中候选，缺少确认不能补作成功，也不能用剩余种子的中位数替代完整三种子汇总。校准联合在32预算未胜过合格网格汇总，64预算可追平部分网格结果；这些数据不支持“校准总是更优”。

去生命周期和去校准只改排序输入/更新；固定融合改变候选空间，单独标记；去选择器对应相同候选集的 single 与 rule。E5在独立验证集上，冻结规则和最近形状均未普遍优于单一配置，负结果保留。没有根据验证结果改阈值。

| 任务 | 移除项 | 全方法相对消融的耗时比（三种子中位数） | 两版本确认均稳定 |
|---|---|---:|---|
| Residual+RMSNorm | without_lifecycle | 1.0000× | True |
| Residual+RMSNorm | without_calibration | 1.0000× | True |
| Residual+RMSNorm | fixed_fusion | 未确认（完整配对缺项） | False |
| MatMul+Bias+SiLU | without_lifecycle | 0.7378× | True |
| MatMul+Bias+SiLU | without_calibration | 0.7378× | True |
| MatMul+Bias+SiLU | fixed_fusion | 0.7378× | True |

表中比值为消融候选耗时/全方法候选耗时，来自同种子选中身份在同一独立确认进程内各自对原生路径配对后的中位耗时；不冒充新增的双候选直接A/B。大于1表示该确认中全方法更快；小于1或不稳定的结果照常保留。缺少任一完整独立确认时不计算三种子汇总，不以较少成功项替代。

| 任务 | 冻结选择器 | 三进程完整验证集 GM 范围 | 三进程稳定 |
|---|---|---:|---|
| MatMul+Bias+SiLU | nearest | 1.9685–1.9709× | True |
| MatMul+Bias+SiLU | rule | 2.1032–2.1238× | True |
| MatMul+Bias+SiLU | single | 2.1136–2.1329× | True |
| Residual+RMSNorm | nearest | 8.2504–8.4044× | True |
| Residual+RMSNorm | rule | 10.0780–10.1717× | True |
| Residual+RMSNorm | single | 10.1330–10.2317× | True |

## 融合、强基线与真实 Profile

两融合各三结构，固定线程和基础tile，分别测完整调用；完整分块空间的观测在 E3。六份真实 hipprof 的活动数量均与编译发射图及固定调用序列匹配。启动时已记录的10次warmup与两组各20次调用分开；每个完整调用的多核活动先相加。插桩时间只用于诊断，主成绩来自无插桩配对。

Residual 的 FP32 DTK fused RMSNorm 对照通过数值及两处 U 舍入检查；FP16路径不合格。投影 TorchScript 路径在普通容差检查通过，但在 C/D 舍入见证中同时等于省略舍入的错误答案，拒绝作为同语义强基线；保留符合 C/D 舍入的 FP32 BLAS完整路径。两融合均另外比较同空间全枚举。未声称这些覆盖所有可能的库实现。

DTK融合强库的直接比较覆盖E2的两个公开几何；最终八形状采用开盲前登记的原生/等价PyTorch路径。公开强库对照不改标成最终八形状强库全量对照。

编译 .text/.rodata、发射参数、工作区与ABI用于核对重复设备实现；不同字节不等于新算法。资源表的逻辑流量、显式工作区和生命周期估计与实测活动分列。动态DRAM事务、占用率及真实寄存器生命周期未采集，不伪造计数器。

## 固定 FFN 片段

真实执行 A=SiLU(XW+b)，Y=RMSNorm(A+R)。两个公开几何、三个独立进程均验对；参考、仅前替换、仅后替换和双替换分别计时，未相加两个独立算子的最短时间。中间转换、新输出、分发和工作区均保留。

- back_only：六次真实配对速度比范围 2.2645–2.2839×。
- both：六次真实配对速度比范围 2.8757–8.3342×。
- front_only：六次真实配对速度比范围 1.0759–1.3965×。

## 成本与失败

模型调用和tokens均为0。共享候选池准备墙钟累计1035.189秒；所有可记录隔离及普通消费者进程累计3062.204秒、334份回执。共享准备、逐次验证/计时、Profile、复查与消费者成本分别列入 costs.json；这些分项重叠，不能相加后称作纯GPU核时或日历总耗时。

各方法从同一不可变预编译池启动，采用相同热包缓存条件。池的真实编译成本单列并平均分配给48条主轨迹，未当成免费，也未把假想逐搜索冷编译写成实测。

维护中断后独立核对126份包和126份编译退出码，均完整；旧SSH未保存总驱动退出码，因此不补造。保留初次PYTHONPATH导入失败、两个不区分列宽的探针失败、两个Profile启动参数失败、SDK字节码副作用以及首次全套CPU测试的设备环境冲突。修复均有原版、登记及新回执。后一次全套518项CPU回归、另15项评价脚本测试通过。

## 恢复和复现

在原工程激活环境并设置 PYTHONPATH=.。正常源码重建及消费见 delivery.md。原32预算全新观测 fresh01 已完成32次真实提交、零模型调用；它不是历史轨迹重放。新增观测使用新的ID：

```bash
python results/engineering/operator_skills/v6_evaluation01/phase.py reproduce32 --name NEW_ID --task matmul_bias_silu_v1
python results/engineering/operator_skills/v6_evaluation01/analyze.py
python results/engineering/operator_skills/v6_evaluation01/finalize.py --verify
```

不要重新调用 vault.py、register、submit 或改写原冻结记录。私有最终集只供受控评价复核；后续若把它用于开发，必须登记已见并新建独立最终集。

当前共享生产发布指针保留原版；本轮交付独立冻结的项目评价版本与正常消费者入口。个人贡献、本人掌握、独立他人复现和导师签认仍待对应真实记录；F0–F3及七题交接由生成对话负责；L40后置。

[匿名逐点中位耗时与窗口](opaque-evaluation-cases.csv) · [匿名数据来源回执](anonymous-evaluation-receipt.json) · [标准库M2重算](recompute_m2.py) · [独立人员复现说明](delivery.md) · [开盲状态](blind-evaluation-status.json)

[逐项验收矩阵](acceptance-matrix.json) · [最终结构化结果](result.json) · [搜索与消融](E3-E4-results.json) · [成本](costs.json) · [Profile](profile-analysis.json) · [外层封存](evaluation-outer.json) · [归档摘要](archive.json)
