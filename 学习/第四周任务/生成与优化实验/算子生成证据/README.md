# Residual+RMSNorm 并行写入诊断与 BW1000 复核

模型首稿的 `partial[t]` 在同一次二维并行循环中由不同的 `k` 更新。TileLang 的 `VerifyParallelLoop` 给出的逻辑例子为 `(t,k)=(0,0)` 与 `(0,1)`。补丁从本次编译日志中提取警告与坐标，在同一模型源码中匹配缓冲区和并行轴，附上公开数值失败。历史日志覆盖多个形状，警告本身没有逐形状标签。[发生写入的第 71 行](first/generated.py#L71) · [原始修复反馈回放](historical-numeric-witness.json)

在八卡各五次采样后选中物理卡 `0000:bf:00.0`。固定同一张卡、同一数值契约和同一组输入，比较上批模型生成的原稿与此前的模型补丁。用设备包测试的两个新输入种子为 34123、34147；直接调用原始源码测试的种子为 1237、1291。

| 同卡结果 | 模型首稿 | 此前模型修复稿 |
|---|---:|---:|
| 八形状 × 两个新输入种子，数值通过 | 12/16 | 16/16 |
| 同一批新输入的生命周期通过 | 12/16 | 16/16 |
| 原始 callable 数值通过 | 12/16 | 16/16 |
| 直接编译日志出现并行写入警告 | 有 | 无 |

四次新输入失败集中在 `[7,1003]` 和 `[129,4097]`。两种子在两个形状上均复现。修复稿将平方值写入独立位置后归约，并调整每线程工作量。对照检验的是整个模型补丁对这两个形状的作用。[逐项实测](device-results.json) · [首稿逐形状结果](first/extra/report.json) · [修复稿逐形状结果](repaired/extra/report.json) · [修复稿源码](repaired/generated.py)

两批历史记录合计 53 次模型请求，其中 42 份有可解析源码，39 份同时有编译日志。三份源码的日志出现过这类警告，其中两份通过原合同。新反馈只在公开数值失败与警告同时出现时添加定位。本次回放的 7 次数值失败中命中 1 次，21 份合格源码均未被追加此条反馈。[历史回放](history.json)

补丁提交 `4f2de98` 基于 HCU 正式工程 `1deb7f6`，干净基版加补丁后 364 项回归通过。HCU 正式分区空间不足，用户指定优先本地留存。补丁通过对正式工作树的 `git apply --check`，增量 Git 包通过基版校验。应用后可在正常生成入口显式选择 `configs/source_generation_ownership.json`。本次使用既有模型原文，新模型请求为零。Residual+RMSNorm 新种子的两组独立生成已冻结协议；派发时共享千问服务有其他请求，当时暂缓派发，后续执行结果见下节。[工程补丁](implementation.patch) · [Git 增量包](implementation.bundle) · [回归结果](../../../../../temp/2026-11-29-BW1000工程负载/generation_parallel_writes14/device-replay/regression.log) · [新生成对照协议](fresh/protocol.json)

## 新种子生成和修复结果

同卡、同种子 34159 的 Residual+RMSNorm 对照已完成。A（原源码诊断）首稿第 43 行发生 Python 语法错误，第二份源码通过板上公开数值检查，但临时检出目录缺少报告发布目录，工程错误触发第三次模型请求。第三稿通过公开契约、额外输入和生命周期验证，原始 callable 在 8 个形状、每个形状 2 个种子上通过。独立回放第二稿原文同样通过直接调用 16/16，回放新增模型请求为零。B（增加并行写入提示）首次请求于 900 秒截止时缺少返回，实际派发计入成本，源码正确性未测。全批四次派发，三次有响应，已知总用量下界 28,134 tokens。本次无法估计提示策略的增益。[逐请求记录](fresh/summary.json) · [交付源码](fresh/p01/A/source/generated.py) · [第二份源码复核](fresh/p01/A/second-source-replay/result.json)

本地累计补丁 `be26765` 针对正式工程基版 `1deb7f6`。它在提取编译反馈时滤除设备包编码，保留数值警告和异常，语法修复携带模型原文和解析器行列。评测发布自动创建目标目录，已评分报告发生目录发布错误后可以用同次运行的 resume 恢复。用本次实际报告重放，恢复前后摘要一致，无需重测或重新请求模型。修正后 368 项回归通过。本次生成对照运行的是已冻结的 `4f2de98`。HCU 正式工程分区仍满，累计补丁已在正式工作树上通过应用检查，尚待持久部署。[可应用补丁](fresh/generation-feedback.patch) · [反馈验证](fresh/feedback-verification.json) · [报告恢复验证](fresh/publication-verification.json)

完整运行日志、本次请求与返回、验证脚本及原始传输包存放在本地临时目录。[日志索引](../../../../../temp/2026-11-29-BW1000工程负载/generation_parallel_writes14/README.md)

迁移后已在正式工程安装生成器累计修复与定向优化修复。千问开启思考、种子 34171，三次真实请求共 39,148 tokens。首稿截断，第二稿设备契约检查 19/19 通过，但宿主与评分进程使用的输入路径记录不同，控制器判为失败，第三稿编译失败。按第二稿原始输出重放，19/19 及直接调用八形状 16/16 通过，新增模型调用为零。已改善截断反馈，并把评测绑定错误标为验证未决；最终 385 项回归通过。新控制器的独立种子成功率待测。[本次回执](post-migration/result.json) · [第二稿源码](post-migration/generated.py) · [原始日志和修复补丁](../../../../../temp/2026-11-29-BW1000工程负载/generation_parallel_writes14/post-migration-validation.zip)

正式工程新增 `python -m agent.generation verify-source <run_id>`。绑定原评测物理卡后，该命令在隔离容器中逐形状编译和直接调用源模块，核对输入摘要、正确性和生命周期。千问开启思考，种子 34183 和 34211 分别生成 Residual+RMSNorm，两份首稿各通过 19 项契约检查及 8 形状 16 组直接调用。合计 2 次请求、16,147 tokens，388 项回归通过。两份源码均可作为后续优化起点。[逐种子结果](post-migration/independent-seeds.json) · [第一份源码](post-migration/generated-34183.py) · [第二份源码](post-migration/generated-34211.py)

2026-12-02 在 BW1000 上验证 MatMul+Bias+SiLU 的两个独立千问种子。首稿通过 1/2，三次预算内原始源码通过 1/2，共 4 次实际调用，已知 41,224 tokens。正确候选覆盖八个开发形状、输出生命周期和两处 FP16 舍入。失败种子首稿在 D04、D08 共五个元素超差，两次修复编译失败。已用原日志复核新增的设备编译文件、行列及原始错误反馈，390 项工程回归通过。[逐稿结果](post-migration/matmul-bias-silu/results.json)

新契约生成任务签发正确性回执前，自动在同卡直接调用原始源码并核验输入摘要、数值及生命周期。两份正确融合源码各通过 19 项契约和 16 组直接调用；矩阵融合失败首稿复现 3 个失败输入并拦截交付。旧运行副本补证及重复导出通过。393 项回归，0 次新增模型调用。[交付验证结果](post-migration/callable-delivery.json)

种子 34211 的失败首稿在独立分支上新增两次千问修复。HCU5 上超差元素依次为 5、4、0，最终源码通过 19 项契约检查、两处舍入见证和 16 组直接调用。公开点的 FP32 累加顺序对照已接入矩阵算子的数值修复反馈。401 项工程回归通过。[逐稿回执](post-migration/matmul-bias-silu/midpoint-repair.json) · [源码](post-migration/matmul-bias-silu/generated-34211-repaired.py)


千问开启思考，从相同契约独立生成 MatMul+Bias+SiLU。HCU7（PCI `0000:9e:00.0`）上，34303 的首稿因分支局部标量在分支外被读取而编译失败，一次局部修复后通过。34319 首稿通过。冻结版本首稿 1/2，三次调用预算内交付 2/2，实际 3 次调用、26,359 tokens。更新生成提示后，同种子 34303 在 HCU7 首稿通过。[逐稿结果](post-migration/matmul-bias-silu/fresh-scope-results.json) · [工程补丁](post-migration/matmul-bias-silu/scope-update/implementation.patch)


新版分支作用域提示在两个新种子上首稿通过 1/2，预算内交付 2/2。独立形状检查已接入生成 CLI；本批两份交付及历史修复稿逐份通过额外 20 项检查。[逐稿回执](post-migration/matmul-bias-silu/scope-update/independent-shape-results.json)


矩阵融合尾块提示的新种子 34513、34549 首稿均通过 HCU7 契约与直接调用。九份源码共完成八类算子的 180 项独立形状检查。舍入回执现核对观测值及差异计数。[逐项结果](post-migration/matmul-bias-silu/tail-layout-results.json)


七类算子针对种子 34607、34631 从契约独立生成，预算为首稿及最多两次修复。开发交付与四个额外形状的检查分别计数，模型请求超时保留状态和成本。[逐题与逐稿结果](post-migration/seven-task-fresh-seeds/results.json) · [通过独立形状的源码包](post-migration/seven-task-fresh-seeds/sources.zip)


LayerNorm 两份源码在公开非整除形状、近常量输入上复查。34607 两种形状均通过，34631 第二稿两种形状均失败。[同卡复查原始数值](post-migration/seven-task-fresh-seeds/layernorm-tail-validation.json)

七题共 14 次独立生成。首稿通过开发检查 6/14，三次调用预算内通过开发检查 10/14，通过四个独立工程形状 9/14。四个超时试次没有收到源码，LayerNorm 34631 第二稿通过开发检查后在独立形状得 17/20。原批次共发出 19 个模型请求，其中 15 个有用量回执，共 140855 tokens。源码包收录九份，已逐文件核对 SHA-256。[冻结批次](post-migration/seven-task-fresh-seeds/results.json) · [九份源码](post-migration/seven-task-fresh-seeds/sources.zip)

工程默认 LayerNorm 检查升级到 contract_boundaries_v3。新增两个公开非整除近常量用例，交付入口复核后保留 34607，阻断 34631 第二稿。HIP 头文件报错可追到生成内核的模板实例化行。Add+ReLU 的第二次原始回复含说明和唯一的完整尾部补丁，按父源码摘要重建后以零次模型请求通过 19 项契约和直接调用。此次回放单列。部署后 412 项软件回归通过。[工程补丁](post-migration/seven-task-fresh-seeds/generation-correctness.patch) · [回归及重放](post-migration/seven-task-fresh-seeds/diagnostic-validation.json) · [交付复核](post-migration/seven-task-fresh-seeds/layernorm-delivery-recheck.json)

冻结批次归档后，LayerNorm 34631 使用本试次剩余的一次调用，从公开 D07 输入的实测误差修复方差累加。第三稿在计算平方偏差时将无效列的贡献置零，通过 HCU4 的 19 项契约、五组公开边界、16 组源码直接调用及 20 项独立形状检查。该次用量为 13384 tokens。此修复单列于原批次 9/14 之后。[修复源码](post-migration/seven-task-fresh-seeds/repaired-layernorm.py) · [实机回执](post-migration/seven-task-fresh-seeds/layernorm-repair-result.json)

共享千问的独立源码交付增加 verified-run 入口。它在扣减模型预算前检查服务负载，串行派发本入口的请求，并在交付与后续完整评测前核对独立工程形状。局部补丁从回复解析到交付溯源共用同一解析器。417 项回归通过。回放旧 LayerNorm 第二稿时交付被拦截，修复后的第三稿在 HCU4 再次通过 20 项工程检查，复用回执新增模型调用为 0。新种子 34703 在空闲采样后发出，期间服务观测到 5 个运行请求，900 秒后仍未收到响应。34721 派发前观测到 4 个运行请求，保留准备状态，调用数为 0。新种子首稿正确率尚无可评测样本。[运行证据](post-migration/seven-task-fresh-seeds/verified-run-result.json) · [工程补丁](post-migration/seven-task-fresh-seeds/verified-run-implementation.patch)

Residual+RMSNorm 的 verified-run 现在在四个独立形状上对分子和平方和各检查一次 FP16 残差舍入，核对整张输出并保存首元素。HCU4 上种子 34631 的模型源码通过原 20 项和新增 8 项。仅在分子、仅在平方和、两处同时跳过舍入的三个对照版本均通过原 20 项检查，在新增项中分别失败 4、4、8 项。已将多处消费同一舍入值的约束写入后续生成提示，419 项软件回归通过。新种子 34721 在派发前观测到共享千问有 4 个活跃请求，模型调用为零，保留原试次待续。[实测结果](post-migration/seven-task-fresh-seeds/residual-rounding-result.json) · [工程补丁](post-migration/seven-task-fresh-seeds/residual-rounding.patch)

Residual+RMSNorm 新建生成任务在预算内修复前先检查公开 D02（16×256）与 D07（7×1003）的分子、平方和 FP16 舍入。HCU4 上，三份仅在非整除尾块省略舍入的对照源码都通过原 19 项契约，并在新开发检查进入 counterexample_fail。只改分子时 D07 有 7 个输出偏差，只改平方和时有 7021 个，同时出错时反馈包含两组实测数值。原模型源码通过四组公开输入和独立形状的 20+8 项检查。422 项软件回归通过。34721 尝试派发时模型服务有 4 个活跃请求，新增模型调用为零，本轮未实测模型收到该反馈后的修复成功率。[实测与反馈](post-migration/seven-task-fresh-seeds/public-residual-feedback.json) · [工程补丁](post-migration/seven-task-fresh-seeds/public-residual-feedback.patch)

<a id="generation-k7-release"></a>

K.7 当前部署为 generation-K7-0bfbd77d2843。OP07 最终固定四种子首稿 4/4、预算内 4/4，4 次请求、40460 tokens；其余七题沿用冻结 K.7，首稿 14/28、预算内 25/28，当前版本重新核对来源、回执与源码重建。此前完整组和中断格式探针独列，本阶段共 32 请求、409081 tokens，另 9 个起点未派发、零调用。502 项软件回归通过。四种子结果不构成每次正确保证。正式跨模块交接仍由指导对话协调。

[逐题八项验收、部署版本与 SHA-256](post-migration/generation-release.json) · [八题源码包](post-migration/generation-release-sources.zip) · [OP07 原始导出](post-migration/matmul-bias-silu/generated-46477-release.py) · [实现补丁](post-migration/generation-release.patch)

<a id="generation-k7-revalidation"></a>

已保存 generation-K7-0bfbd77d2843 的八题代表源码完成零模型实机复验。预登记 68603/68629，333 个输入在 16 个独立正例进程中完成 666 次初始及 666 次生命周期检查，全部通过；4 个历史负例按预期拒绝，错误放行 0/4。OP07 两个进程各通过 85 个输入。原源码、388 个部署文件和发布指针未变，历史成绩与复验分列。初始 20 个导入失败容器保留，候选调用为零；修正执行环境后完成有效复验。507 项软件回归通过，928 项证据成员校验通过。

[冻结方案](post-migration/generation-revalidation-plan.json) · [八题结果](post-migration/generation-revalidation.json) · [哈希与复现入口](post-migration/generation-revalidation-checks.json) · [复验工具补丁](post-migration/generation-revalidation.patch)
