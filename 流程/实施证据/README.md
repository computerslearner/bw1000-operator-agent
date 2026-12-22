# 毕设工程证据与外部依赖索引

## V3-02 单次机会与数值失败恢复

## V3-03 同预算初版归因

原始目录位于 dcu-hlk 的 `/srv/shaowenjie-storage/hlk/results/engineering/operator_skills/v3-02/runs/v3-03`。安全版使用 rule-safe-751-r2、model-safe-751、rule-safe-761 和 model-safe-761。每条链路 100 个形状、三窗口搜索和三窗口最终复测，最终清单各用十套新增输入复查。未加安全门的早期目录保留为失败观测，不参与统计。

| 文件 | SHA-256 |
|---|---|
| [V3-03 安全版逐形状汇总](多算子优化平台/engineering_workflow/operator_skills/all_v2/agent-v3-03-safe-summary.json) | `23a342b958b8f1231fbb2c5f3cbf1c8b769dff1e0416cac438c8c79facf6fcf6` |

模型初版与规则初版共用同一规则优化器，模型初版每个 seed 十次生成请求。两个 seed 的最终几何平均分别为 2.9615× 和 3.0511×，安全版扩展精度检查 4,000/4,000 通过。原始回执、每窗口设备信息、失败 halfmm 观测和完整输入检查留在服务器目录。

### V3-03 第三臂：模型优化 pilot

在服务器同一隔离根目录下复用 `model-safe-751`，只增加一次模型优化决策。`model-opt-safe-751` 覆盖 100 个形状、三窗口搜索、三窗口最终复测，最终使用新的不可变 record `extended-modelopt-v4.dispatch.json` 完成 1,000/1,000 扩展输入精度验收。模型额外请求 10 次、30,348 token。候选挑战为确认 22、持平 33、退化 20、不稳定 25，选择后相对初版几何平均 1.11462×，相对 PyTorch 几何平均 3.01198×。同一模型初版进入规则优化时分别为 1.23947× 和 3.06570×，因此该 pilot 不支持默认启用再次模型优化。首次复用旧 record 和一次 `__pycache__` 源目录错误均保留原始日志，不计入性能统计。

| 文件 | SHA-256 |
|---|---|
| [V3-03 模型优化 pilot 汇总](多算子优化平台/engineering_workflow/operator_skills/all_v2/agent-v3-03-model-opt-only-summary.json) | `734f663649d43175f4499e27940e35c44617b6e27995de21f366ecf36b6164ac` |

见[研究方案和解释](../../docs/BW1000算子生成与自适应优化V3.md#v3-02-主实验实测)。原始目录位于 dcu-hlk 的 `/srv/shaowenjie-storage/hlk/results/engineering/operator_skills/v3-02`。实验使用独立 src，未覆盖原部署或 v3-01。主实验模型决策回执、输入摘要、数值与生命周期、每进程设备信息、HIP、A/A 和 A/B 样本均留服务器。runs/design.md 是主实验测量前的方案。runs/main 为单次机会对照，runs/delivery 为后续直接比较，runs/recovery 是数值失败过滤补测。runs/runtime 为重新生成的中间版本，runs/runtime-api.json 保留两个扩展精度反例。研究清单不能直接用于交付。主表 strong_to_model_selection 在两组搜索保留版之间比较，补充 JSON 的 delivery 在回退后版本间比较，方向均为强规则耗时除以模型耗时。

| 研究文件 | SHA-256 |
|---|---|
| [同起点对照](多算子优化平台/engineering_workflow/operator_skills/all_v2/agent-v3-02.csv) | `7fe3d51df3d829f8dde12312afcd543f66fc94b184aed603b48f9648396133cd` |
| [补充复测及恢复](多算子优化平台/engineering_workflow/operator_skills/all_v2/agent-v3-02-supplement.json) | `26e94e9daa2ac4f7adee2f19dd7bb30aeadcc08792df16029abfda6dcefae153` |
| [第二次生成的研究数据](多算子优化平台/engineering_workflow/operator_skills/all_v2/agent-v3-02-runtime.csv) | `8ba127d44bcd96d2c9c39270d091ada8c80d22b75eb09995bc7aac4a39a0628c` |
| [交付复核](多算子优化平台/engineering_workflow/operator_skills/all_v2/agent-v3-02-validated.csv) | `316f84017f417620e8137048ba71e14c577aedca67e0d9f81b43793388648fd7` |

复算主表时从隔离源码目录执行 `HLK_V3_PANEL=transfer python -B -m analysis.v3_compact ../runs/main`。对第二次生成的数据将目录替换为 ../runs/runtime。软件回归在重建本地投影绑定的测试副本执行，见 runs/validated-tests.log 和 runs/validated-projection.json。未经派生的副本仍受旧投影绝对路径限制，详见[仓库说明](../../docs/仓库协作说明.md#软件验证与适用环境)。

首次复核 runs/qualified 保留归约超差记录，无发布清单。当前交付只用 runs/validated/release.json。复算执行 `HLK_V3_PANEL=transfer python -B -m agent.v3 ../runs/runtime --qualify-to ../runs/validated`，见 runs/validated-resume.log。源码 bbda750 的变动文件与 runs/validated.sha256 逐一核对，base.tar 为 48a7bb5 工程基线。postfreeze 保存清单冻结后另采样的协议、脚本、设备和数值结果。两份包均只留在上述 v3-02 目录，已通过 gzip 完整性检查。

| 服务器归档 | SHA-256 |
|---|---|
| v3-02-evidence.tar.gz | `ab292d32c0de377f77637945882a9fbffcb59904fa851bf3001d70bda9191b4c` |
| v3-02-postfreeze.tar.gz | `ea1a892a3160ca92830c4672fe5ede9cc4392e0f6e4a426c7fcea043b51fc2e1` |

## V3 生成与自适应优化

[方案、裁决与复现方法](../../docs/BW1000算子生成与自适应优化V3.md) · [主实验逐项 CSV](多算子优化平台/engineering_workflow/operator_skills/all_v2/agent-v3-01.csv) · [单次机会复验 JSON](多算子优化平台/engineering_workflow/operator_skills/all_v2/agent-v3-01-repeat.json)。源码 7f3e67d。CSV 左列为基准，右列为候选，wall1–3 是完整调用比值。same 的 1 是恒等值，diagnostic_only 为单独补测，不计入交付。JSON 的 seed 是公开模型采样编号，direct 比较固定与模型各自保留的方案。文件及包的 SHA-256 如下。

| 归档 | SHA-256 |
|---|---|
| agent-v3-01.csv | `a22582f2c81e297ca54579acd3154cf6d8e4cc0086ffff25d7bf952c9f2f59e6` |
| agent-v3-01-repeat.json | `02b67c00187e503797f26ce508a25790c0192122a0f48f52bbcbd9b64d49a494` |
| v3-evidence.tar.gz | `7c00a9bd8c5e050c1d68b2e9e9cf0ba77d2fca4192fbcdb044bad7b7405a8fd0` |

dcu-hlk 归档根为 `/srv/shaowenjie-storage/hlk/results/engineering/operator_skills/v3-01`。包内 initial.tar 保存起点源码，runs/launch-source.tar 保留搜索时源码，src 中是交付实现。runs/main 保留预登记、原始回执、候选、HIP、数值、计时、各轮历史与 release.json，runs/repeat 为独立复验，runs/api.json 为交付验收。原始包留服务器，不上传模型回执。激活项目环境后从隔离 src 运行 `python -B -m analysis.v3_results ../runs/main` 可离线核验主实验。复验结果文件为 runs/repeat/results.json。全仓基线与最终测试见 runs/control.log 和 runs/branch-final.log。不要覆盖该次运行。

## 双起点与连续继承配对小试

[实验判断](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#双-g0-和连续继承的同卡对照)与[逐组 CSV](多算子优化平台/engineering_workflow/operator_skills/all_v2/paired-agent-01.csv)。模型首轮共享、相同候选复用计时。CSV 每行 wall1–3 是同一对候选三个进程的加速比，same 表示同方案，1 为恒等值。reopen 是事后分支，contrast 是定向配对。seed 是公开的模型采样编号。CSV SHA-256 为 `5579add68559676a78a11b6d30705e0948402765d277d4b2122bd962436583c1`。

原始归档在 dcu-hlk 的 `/srv/shaowenjie-storage/hlk/results/engineering/operator_skills/paired-agent-01/`，保留 `base.tar`、`regression.tar`、`pilot/`、`src/` 及 `pilot-evidence.tar.gz`。证据包 SHA-256 为 `246b426d7bf4ae0a0ec34c137919265274cf3ea32f33abfb655cc7d7ef08c076`，含旧输入源码 original_ln.py、原始回执、预登记、失败记录、执行脚本和生成 HIP。不要覆盖此目录。在仓库检出下，指定已解包的 pilot 目录和未占用的 CSV 路径执行：

```bash
python -B analysis/paired_agent_audit.py "$EXTRACTED/pilot" "$EXTRACTED/verified-again.csv"
```

复算程序针对本次归档校验三窗、模型响应、编译源、输入、正确性和晋升。重做实验须在 BW1000 独立工作目录准备相同 Git 基线的 runner、agent、optimization、env/device_mapping.json、configs、三项 tasks、MatMul 与 ReduceSum 内核、归档 src/original_ln.py 和 4022132 的两个 scripts/paired_agent_*.py。激活固定环境，对接共享模型准入锁和物理卡锁，取消预绑定库和设备可见性，先执行 runner.device_pool 八卡扫描。设置 PAIR_OUT 为新证据目录，PAIR_PCI 为选出的 PCI，执行 `python -B -m scripts.paired_agent_pilot`。旧轨迹只读用离线复算入口。实时模型结果可能变化。

本次 30 个工作进程都绑定 runtime 4，PCI 0000:86:00.0。1,128 项数值及生命周期检查含重复。主任务按 FP16-dev-v1 各八形状检查共用父路径，改动只编译目标几何。另测 LayerNorm、MatMul D01 和 ReduceSum D01、D04 作开发回归。首次 confirm 将 PyTorch 对 MMAC 误分到 LayerNorm，三个进程各留一项调度异常，未得到这项时间。修正按候选分派后 reference 仅补足缺失的 PyTorch 对照并执行回归。以 reviewed.json 和三窗原始数据为准。所有结果均属开发小试。

## 三轮探索与整版复测

[十五起点及共享首稿](多算子优化平台/engineering_workflow/operator_skills/all_v2/exploration-study.csv)由 `analysis.study_results` 从 study-01 的全部原始证据复算。15 个起点及 6 对共享续写全部完成，无缺测，主要判据 2/15、共享首稿 0/6。每题三个不同 G0 在目标形状采用同一共同计算图，泛化结论受此限制。[分析和停止结论](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#十五起点与共享首稿复核)。CSV 的 SHA-256 为 `84c00fbda883c1be6e1fde9c9524de49b4f01b5df6f631f90c6372fc4a26d70f`。

[六窗 100 项](多算子优化平台/engineering_workflow/operator_skills/all_v2/exploration-six.csv)由 combined-02 复算。[迁移首测](多算子优化平台/engineering_workflow/operator_skills/all_v2/transfer-first.csv)保留数值失败。[迁移修复后复测](多算子优化平台/engineering_workflow/operator_skills/all_v2/transfer-corrected.csv)来自 transfer-on-9e，清单与中断的 transfer-03 字节一致，50 项全部从头实测。三份 CSV 均已核对服务器原件 SHA-256。

服务器隔离工程 `/srv/shaowenjie-storage/hlk/tmp/2026-12-13-BW1000硬件感知优化验证/reduce-sum-v2/shape-search/results/matrix-exploration/`。原始响应、编译日志、设备包回执和全部失败记录保留在服务器。[结果解释](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#分轮提案与归因实测)。

- `development-01`、`development-02` 由 `analysis.exploration_gate` 复算。原版搜索代码存于前者的 `code/`。第二批使用 392ee6d 的分轮协议。`rounds-02/fused-tail/result.json` 是后续版本对第一轮的独立复核。
- `split-01`、`epilogue-01` 是两次发射诊断。按核活动合计解释，完整调用决定去留。
- `confirmed-tail`、`combined-01`、`combined-02` 各有独立 release.json。六窗只按同一目录、同一物理卡的报告复算。前两版的 acceptance.csv 已验证。
- `transfer-02` 首测保留失败证据及原迁移程序。`transfer-03` 同面板修复复测。使用 `analysis.holdout` 从原始采样核对。两批均不属于导师封存评价。
- `study-01/plan.json` 固定 15 个生成请求身份、组顺序、预算、共享首稿和判据。各起点的原始 G0 与共同计算框架分列，同图计零增益。
- `g0-guidance-pilot/` 保存[生成与交接小试](../../tasks/plan.md#bw1000-小试结果)。`plan.json`、`replay.json`、`contract/result.json`、`simple/result.json` 的 SHA-256 前 12 位依次为 `f94b5b6dbcb1`、`9fe07f4ac1ac`、`0a3070ba33bc`、`2fd074a187e2`。回放覆盖 15 份历史 G0，另有两份新生成的 MatMul G0。同图后停止，未新增多轮结果。

本仓库以核心工程为主，保留选定的实验摘要、协议和学习材料。原始记录继续在现有归档中维护；本索引不改变实验资格或数值版本。

| 材料 | 既有维护位置 | GitHub 范围 |
|---|---|---|
| 2026-12-15 M04 单核探索 | 服务器 shape-search/results/matrix-exploration 下 replay.json、probes3、paths1、fringe1、agent1、agent-repair、agent-branch。后五项 result.json 的 SHA-256 前 12 位依次为 b6d48053a910、430f0d7e9097、c947edeca94b、235297bbd421、46ed479ca2d6。probes1、probes2 保留目标上下文与反汇编工具错误记录。 | [实测与限制](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#m04-单核探索)。源码见 a4d9044、f852c13、bbd4f84。早期版本按 Git 字节与服务器归档核对，不从后续版本覆盖历史回执。 |
| 2026-12-15 矩阵三形状增量试验 | 本地 [matrix.csv](多算子优化平台/engineering_workflow/operator_skills/all_v2/matrix.csv) SHA-256 为 `0eb39369b98a22b8fedf566ab0d3e06c2ceb995e0184dfc8e35250048d17de81`。 | [结论与口径](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#三个矩阵形状的增量试验)。服务器 shape-search/results 下 matrix-sweep、matrix-feedback、matrix-joint，原始回执保留。 |
| 2026-12-15 矩阵恢复与 L04 合并 | 本地 [recovery.csv](多算子优化平台/engineering_workflow/operator_skills/all_v2/recovery.csv) SHA-256 为 `84e99ffc6406ee936bdba1d6e1dcaf92092428270be648e54489dfdb0ff3d623`，[confirmation.csv](多算子优化平台/engineering_workflow/operator_skills/all_v2/confirmation.csv) 为 `6525a911a5d0f1e456e1f50b45285082be60e5d961d96c2d82da9b2b294fcb07`。 | [实测分析](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#历史分支恢复与融合-l04-试验)。服务器 shape-search/results 下 body-recovery/paired/0000_9e_00.0、body-diagnostic 下 tall、compact、confirm 与 frozen。原始证据留服务器，旧代码字节见 body-recovery/code-history。 |
| 2026-12-15 合并版六窗验收 | 本地 [acceptance.csv](多算子优化平台/engineering_workflow/operator_skills/all_v2/acceptance.csv) SHA-256 为 `f16174b60d3649f3012beb24726f55db3f8a37e0f467dc54485ce1e9cd3529ba`，[acceptance-evidence.tar.gz](多算子优化平台/engineering_workflow/operator_skills/all_v2/acceptance-evidence.tar.gz) 为 `eac50e931c5af129c885900c01c02a5aa720a9e9074da14e0cf6adb4fb48f87d`。 | [复测分析](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#合并版六窗验收)。服务器 shape-search/results/body-acceptance/pci-0000_bf_00.0。 |
| 2026-12-15 核体改写实卡验证 | 本地 [body.csv](多算子优化平台/engineering_workflow/operator_skills/all_v2/body.csv) SHA-256 为 `7595b83eb5942eb27b32c2c6e6ab0e6f58494c12c6e7ad8c194fee98226987e4`，[body-evidence.tar.gz](多算子优化平台/engineering_workflow/operator_skills/all_v2/body-evidence.tar.gz) 为 `d3153fd904796936aeca203240e4c34e3c8431312c9e687bdebf9f5ef1f6a14c`。 | [五项同卡复测](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#五个目标的同卡复测)，服务器 shape-search/results/body-search/pci-0000_bf_00.0。 |
| 2026-12-15 首批受限源码提案 | 本地 [body-proposals.tar.gz](多算子优化平台/engineering_workflow/operator_skills/all_v2/body-proposals.tar.gz) SHA-256 为 `cdcc0b0cc368d519e4309a09c20d997a0653be1142bf1bcd2ce4065f63fdc371`，含 14 份真实请求、原始候选、25 次八卡准入记录。 | [首批改写与断点](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#首批模型改写与断点)已登记。仅源码和 CPU 诊断。 |
| 2026-12-15 十算子源码对照 | 本地 [source-comparison.html](多算子优化平台/engineering_workflow/operator_skills/all_v2/source-comparison.html)，SHA-256 为 `f458254c3b468720460a91c7f288698d2725dcd341606be214ee268c8b613db6`。原始字节、来源地址、候选 ID 或上游版本和逐份摘要内嵌，可导出。 | [源码差距与实施次序](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#从调度选择到核体改写)入库。页面和公开源码快照仅本地保留，性能来自历史主测。 |
| 2026-12-15 继承优化及反馈对照 | 本地 `多算子优化平台/engineering_workflow/operator_skills/all_v2/`。inherited.csv SHA-256 为 `904e95e7f24d624380cd4749946e5b90e1a1449b907367f59fc9e0de6195e92a`。inherited-evidence.tar.gz 为 `5ecee3311511b03964991ed3a027367ca21f2f36b61d7860582707d8693ee7bc`。设备包、受控试验和回执依赖保留于服务器 shape-search，原始归档共 2786 项。 | [三组对照、主动探索和迁移](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#继承最优版本的三组对照)，主测 100 项和额外验证分开。 |
| 2026-12-15 同 G0 调度消融 | 本地 `多算子优化平台/engineering_workflow/operator_skills/all_v2/`。schedules.csv SHA-256 为 `d428b1e14b8a35efe64da2495471f426c897a5f4c66619a100dec31ef283bfa3`。schedule-evidence.tar.gz 为 `38e907d9f84292a5493e9bbff47c67c5544cf47a56e76194ba069e8e95a49516`。服务器 shape-search/results/paired-schedules 和 results/schedule-probe 保留设备包引用、模型动作、预检和独立复核。 | [逐形状调度与自主性对照](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#逐形状调度与自主性对照)与代码入库，CSV 和运行记录留在本地。 |
| 2026-12-15 十算子 BW1000 完整复测 | 本地 `多算子优化平台/engineering_workflow/operator_skills/all_v2/`。full.csv SHA-256 为 `f9b99a1cfd800b509044834dc02864202216cd9b65ec92ec3582d33e5deb0eb8`。full-v2-evidence.tar.gz 为 `df5301fd8a052169fcda157bebcb52ca2ca0e410a9929f57b053cbc020f2222a`。原始运行留在服务器 shape-search/results/all-v2。 | [十题结果及独立 MMAC 对照](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#十算子完整开发复测)与复算入口，原始材料不入库。 |
| 2026-12-15 跨列宽配对 | 本地 `多算子优化平台/engineering_workflow/operator_skills/reduce_sum_v2/shape-search/reduce-crosswidth-device-evidence.tar.gz`，SHA-256 `70a906fd2fa35d6c2133ea42a93d863d3dc146b565f1bb9f972d265d4b6d2fca` | [迁移与留出](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#reducesum-跨列宽及误差归因)。回退图复核在十算子归档内。 |
| ReduceSum 跨列宽离线诊断 | 本地 `多算子优化平台/engineering_workflow/operator_skills/reduce_sum_v2/shape-search/reduce-crosswidth-offline-evidence.tar.gz`，SHA-256 `0f80059061f44455e70afb4f6762efc3af6e279c33d894c8d9af27a5a0f91cf2` | [编译观察、回放和误差归因](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#reducesum-跨列宽及误差归因)，无新增实卡性能结论。 |
| ReduceSum 新 G0 泛化复测，2026-12-14 | 本地 `多算子优化平台/engineering_workflow/operator_skills/reduce_sum_v2/shape-search/`，服务器原 shape-search 下 `results/reduce-general/` | [完整复测](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#reducesum-新源码与扩展行数复测)。本地 `reduce-general-evidence.tar.gz` SHA-256 为 `15f09b80bbe0d92e7d1159a0839f0c5a214474674d7c7398323e6cd23f78cfd5`，`reduce-general-summary.json` 为 `bb5a7460a87e0f5b5e77876b065c08f94e656fa83c5bdc671bb29f93cdd9c56f`。 |
| ReduceSum L04 保序归约，2026-12-14 | 本地 `多算子优化平台/engineering_workflow/operator_skills/reduce_sum_v2/shape-search/`，服务器原 shape-search 下 `results/reduce-order/` | [实测](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#reducesum-l04-保序归约)。本地 `reduce-order-evidence.tar.gz` SHA-256 为 `9958c487485493e82a3c2f58ff76cdf2dad4892a1ef2b3c3c9cb45665a5a6b9b`，`reduce-order-summary.json` 为 `4fda7d27dd32c0e6eaa4eec34595246f4d158d692d092698309fdc462518c756`。 |
| ReduceSum V3，2026-12-14 | 本地 `多算子优化平台/engineering_workflow/operator_skills/reduce_sum_v2/shape-search/`，服务器原 shape-search 下 `results/reduce-v3/` | [实测](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#reducesum-v3-硬件诊断与组合搜索)。本地 `reduce-v3-evidence.tar.gz` SHA-256 为 `b65416a0b14ad2d22af4e59b278e60a442890aba9d2db869ad66ca5baadada7a`，`reduce-v3-summary.json` 为 `5db972d9ad2ded04b50df9275497f09360f4ec79bc3d1e16ab8f0af9592860f6`。 |
| ReduceSum 精简反馈，2026-12-14 | 本地 `多算子优化平台/engineering_workflow/operator_skills/reduce_sum_v2/shape-search/`，服务器同逐形状先导目录下 `results/reduce-adaptive/` | [完整复测](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#reducesum-精简反馈与机制切换)。本地 `reduce-adaptive-evidence.tar.gz` SHA-256 为 `e3834adc480ac9cbfd0abf676eca560a458daa82b248271dde7c11893374faca`，`reduce-adaptive-summary.json` 为 `3d4fdddaaf2c2ab589a0334ff3b78c4c5f01f1cc3dd13d697a74ba3ef545f039`。 |
| ReduceSum 新生成起点，2026-12-14 | 本地 `多算子优化平台/engineering_workflow/operator_skills/reduce_sum_v2/shape-search/`，服务器同逐形状先导目录下 `results/reduce-endpoint/` | [完整复测](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#reducesum-新生成起点完整复测)。本地 `reduce-retest-evidence.tar.gz` SHA-256 为 `7aa3b1d0b46fca60ce6fd8235564a644ec6b16f39f149013203f5098ea4c6e96`，`reduce-retest-summary.json` 为 `2a4bdfc0c07ccc9005e7f5d1a0bbb072d1576e81686c09fb6e93b7148c917e8f`。 |
| ReduceSum 三分支，2026-12-14 | 本地 `多算子优化平台/engineering_workflow/operator_skills/reduce_sum_v2/shape-search/`，服务器同逐形状先导目录下 `results/launch-study/wide/` | [实测](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#reducesum-三分支与模型对照)。本地 `prepared-wide-evidence.tar.gz` SHA-256 为 `3c91856b02bb166bef8a9d6bc046909b4eb93d86c8af56b3527c9c6835d54384`，`prepared-wide-summary.json` 为 `9324c1a43ff3330d44d3554df31079198535a7efb2f9a4f82c67e4ea1ba41e52`。 |
| ReduceSum 启动路径与双行组合，2026-12-14 | 本地 `多算子优化平台/engineering_workflow/operator_skills/reduce_sum_v2/shape-search/`，服务器同逐形状先导目录下 `results/launch-study/` | [实测](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#reducesum-启动路径与双行组合实测)。本地 `reduce-launch-evidence.tar.gz` SHA-256 为 `cd6538ea530536abc20ae5aa8bc870a200f844b95efea7892e6200f92b6c9d2e`，`reduce-launch-summary.json` 为 `b9ba6c10b78178c407f6da0c5c1530d49de7575b4f1bc1518b72dc2e193d9ff9`。保留准入、编译、诊断、配对与回归记录。 |
| ReduceSum 宽行有限搜索，2026-12-14 | 与下方逐形状先导共用本地和服务器的 `reduce_sum_v2/shape-search/` 归档入口，服务器目录为 `reduce-sum-v2/shape-search/` | [实测与复核](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#reducesum-宽行搜索与调用成本实测)。本地 `reduce-width-evidence.tar.gz` SHA-256 为 `73342281433458958d3ab8930d36533bbc66baae685931e8079903748286ea41`，`reduce-width-summary.json` 为 `bc35842395a0d35792a49b9c63bbdc1f21c03f863ea8dee8654e7b4e2d54b457`。保留三批尝试、模型回执、设备包、检查和配对报告。 |
| ReduceSum 调用成本，2026-12-14 | 同上，服务器过程文件在 `temp/call-cost/` | 本地 `reduce-call-cost-evidence.tar.gz` SHA-256 为 `f673bc0ffc9608af1226786447ebaf46fcc7f2f06bf88f448521751dda8491d9`，`reduce-call-cost-summary.json` 为 `b9e0153e8f857b27d853de5a79f80216897e790be1d73b188e4fe0cd6ca0042b`。第 1 次编译包格式被拒，解包 gfx936 ELF 后第 2–4 次完成。摘要各对数值为 wall 中位数和相对四分位距，拷贝为 GB/s 和相对四分位距。只作诊断。 |
| ReduceSum 逐形状搜索先导，2026-12-14 | 本地 `多算子优化平台/engineering_workflow/operator_skills/reduce_sum_v2/shape-search/`，服务器 `/srv/shaowenjie-storage/hlk/tmp/2026-12-13-BW1000硬件感知优化验证/reduce-sum-v2/shape-search/` | [逐形状结果](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#reducesum-逐形状选择先导实测)。`shape-search-evidence.tar.gz` SHA-256 为 `f42c39b9f26604da81fd460238c1c7b073908ab0cab5a32d807321329ec84170`，`shape-search-summary.json` 为 `5228eea4dcd08eef5ed059d22dd813a8c79134fb6c2f4d7116cddc68de7dc159`。包省略原始数据集、隐藏检查目录及大体积跟踪文件，原件留服务器。 |
| ReduceSum v2 新生成及多轮闭环，2026-12-14 | 本地 `多算子优化平台/engineering_workflow/operator_skills/reduce_sum_v2/` 和服务器 `/srv/shaowenjie-storage/hlk/tmp/2026-12-13-BW1000硬件感知优化验证/reduce-sum-v2/` 同名子目录 | [结果及限制](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md)。generated-closed-loop 首次失败包及摘要 SHA-256 分别为 `5d3295f61402cc356e9ff994af0d0baa8f3f54885712c525a1f3e34cd6090145`、`07d27fda6499b35a127e2f85715710bc3456687d5e132c15eedfa335aa62f9c9`。generated-guided 包为 `51876feb635126f613a43082c45751246efc64592ac4748e29eb27c22485ee92`，行分组与宽行摘要分别为 `ec28fc0da20a31f26af7d6290bc45160989d13178dc778d910da52585e863400`、`295e0c838a9cf149f1ae80d152053a3e8fe5024d5441e2a25ba0d54d70305123`。包省略输入数据集和隐藏检查目录。 |
| Softmax G0 公开反例反馈后的自动验收，2026-12-14 | 本地 `多算子优化平台/engineering_workflow/operator_skills/softmax_v2/g0-feedback/`，服务器 `/srv/shaowenjie-storage/hlk/tmp/2026-12-13-BW1000硬件感知优化验证/softmax-v2/g0-feedback/` | 三请求、六目标形状，编辑、数值及编译错误均拦截，最终G0三进程和170项通过。整体优化验收未通过。包 `softmax-g0-feedback-evidence.tar.gz` SHA-256 为 `18ccf41e68e457edad14f5b3de36523e9c4052be13b53e2ab248d1255afcf595`，摘要为 `f537cd56c75cdec14fb3cf0672a64c7a8d7aa20a355d1946f7dac7981619219b`。最后的软件修复与68项回归单列于包内 `post-run-fixes`，未追改现场结果 |
| Softmax 真实生成 G0 的 v2 交接及失败回退，2026-12-14 | 本地 `多算子优化平台/engineering_workflow/operator_skills/softmax_v2/g0-handoff/`，服务器 `/srv/shaowenjie-storage/hlk/tmp/2026-12-13-BW1000硬件感知优化验证/softmax-v2/g0-handoff/` | G0 新26项、三进程及170项通过，两个错误候选自动拒绝。包 `softmax-g0-handoff-evidence.tar.gz` SHA-256 为 `2823a51a9771bd992a1c9d1d3f022034797ff135597d3509cdd97f83e1833543`，摘要 `softmax-closed-loop-summary.json` 为 `b7332e99c1bb0629b353e0165e72f12913dfedadd551ab43aad5c2777c2cd674` |
| Softmax v2 登记父版自动闭环验收，2026-12-14 | 本地 `多算子优化平台/engineering_workflow/operator_skills/softmax_v2/closed-loop/`，服务器 `/srv/shaowenjie-storage/hlk/tmp/2026-12-13-BW1000硬件感知优化验证/softmax-v2/closed-loop/` | 五请求、两份有效候选、全十形状独立确认及 510 项附加检查。[方案和边界](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md)。包 `softmax-closed-loop-evidence.tar.gz` SHA-256 为 `65b2249243dbe213b19544733ceb3493a811cad04534e54b5e7df272a8fdb4cd`，摘要为 `27ffda1fbef3ed98f09460783bf09ae4369a56d4b43fa0068ca8a01b183d8dfc` |
| Softmax FP16 v2 开发实测，2026-12-14 | 本地 `多算子优化平台/engineering_workflow/operator_skills/softmax_v2/`，服务器 `/srv/shaowenjie-storage/hlk/tmp/2026-12-13-BW1000硬件感知优化验证/softmax-v2/` | [逐形状结果与边界](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md)入库。原始包 `softmax-v2-evidence.tar.gz` SHA-256 为 `561c40ae142e32e845041ba8c76af357c1093d25a5c110dcdaf210cc89b87ac5`，摘要 `softmax-v2-summary.json` 为 `b1d4c3608f888216fd40b607432728cb7accf3a076c01d22e3167fe5dbb4b65d` |
| ReduceSum FP16 v2 开发实测，2026-12-14 | 本地 `多算子优化平台/engineering_workflow/operator_skills/reduce_sum_v2/`，服务器 `/srv/shaowenjie-storage/hlk/tmp/2026-12-13-BW1000硬件感知优化验证/reduce-sum-v2/` | [结论和计时边界](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md)入库。原始包 `reduce-sum-v2-evidence.tar.gz` SHA-256 为 `976ecf2f54c67b641d451cddeeb24bae84011a7d3983c93661f59252f8ba0da3`，摘要 `reduce-sum-v2-summary.json` 为 `fa0d326c12b3a4453500ee66f994991fa65f1fcf52dd98d03c2009c8d8ada703` |
| BW1000 核心源码 | `/srv/shaowenjie-storage/hlk/{agent,optimization,runner,kernels,tasks,...}` | 当前源码及历史已导入仓库根目录；身份见 `docs/repository-source-manifest.json` |
| 工程实验、候选及设备包 | 服务器 `results/engineering/`、`reports/` | 原始材料留在服务器；已部署配置可能依赖这些材料，克隆后须按具体任务恢复 |
| 本地工程历史归档 | `流程/实施证据/多算子优化平台/`、`OP02-v2-DCU/` | 大量冻结快照与压缩包留在本地，选定 v6 评价摘要入库 |
| v6 项目盲评摘要 | [报告](多算子优化平台/engineering_workflow/operator_skills/v6_evaluation01/report.md)、[交付说明](多算子优化平台/engineering_workflow/operator_skills/v6_evaluation01/delivery.md) | 报告和选定小型回执入库，隐藏评价输入、种子和真值留在评价侧 |
| 第三、第四周观测 | `学习/第三周任务/`、`学习/第四周任务/` | 任务、报告、图、脚本及选定小型 JSON/CSV 入库；压缩包、日志、数据库和临时文件保留原位置 |
| 教学工程完整结果 | `学习/算子优化与Agent实训/results/` | 沿用学习工程忽略规则；源码和已纳入的样例结果仍随 Git 保存 |
| 环境重建与 editable 依赖 | 服务器 `env/`、`third_party/`、`runtime/`、`packages/`、`.venv/` | `env/` 的依赖说明、版本与补丁入库；已安装环境、源码依赖及二进制包保留原位置 |

仓库中的旧报告可能指向未上传的原始文件或服务器绝对路径。这些链接是原始材料定位信息，不代表网页上都可直接打开。正式复现必须取得对应归档并核验其既有 manifest/哈希，不能用摘要替代原始证据。

归档传输或未来新增证据时，继续记录任务/源码版本、协议、设备 PCI 身份、运行编号、采样边界和 SHA-256。独立观测分别保留，不能把旧材料改标成新设备实测。
