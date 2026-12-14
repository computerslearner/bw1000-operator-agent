# 毕设工程证据与外部依赖索引

本仓库以核心工程为主，保留选定的实验摘要、协议和学习材料。原始记录继续在现有归档中维护；本索引不改变实验资格或数值版本。

| 材料 | 既有维护位置 | GitHub 范围 |
|---|---|---|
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
