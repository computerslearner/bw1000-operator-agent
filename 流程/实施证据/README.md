# 毕设工程证据与外部依赖索引

本仓库以核心工程为主，保留选定的实验摘要、协议和学习材料。原始记录继续在现有归档中维护；本索引不改变实验资格或数值版本。

| 材料 | 既有维护位置 | GitHub 范围 |
|---|---|---|
| BW1000 核心源码 | `/srv/shaowenjie-storage/hlk/{agent,optimization,runner,kernels,tasks,...}` | 当前源码及历史已导入仓库根目录；身份见 `docs/repository-source-manifest.json` |
| 工程实验、候选及设备包 | 服务器 `results/engineering/`、`reports/` | 原始材料留在服务器；已部署配置可能依赖这些材料，克隆后须按具体任务恢复 |
| 本地工程历史归档 | `流程/实施证据/多算子优化平台/`、`OP02-v2-DCU/` | 大量冻结快照与压缩包留在本地，选定 v6 评价摘要入库 |
| v6 项目盲评摘要 | [报告](多算子优化平台/engineering_workflow/operator_skills/v6_evaluation01/report.md)、[交付说明](多算子优化平台/engineering_workflow/operator_skills/v6_evaluation01/delivery.md) | 报告和选定小型回执入库，隐藏评价输入、种子和真值留在评价侧 |
| K7 生成→优化八题交接 | [handoff02 归档复核](../../docs/handoff02交接归档复核.md)；原 owner 下 `handoff02/revisions/archive-r1/` | 核验工具、测试及小型摘要入库；1,821 成员原始来源/模型回复包保留本地与 BW1000，原冻结记录不覆盖 |
| 第三、第四周观测 | `学习/第三周任务/`、`学习/第四周任务/` | 任务、报告、图、脚本及选定小型 JSON/CSV 入库；压缩包、日志、数据库和临时文件保留原位置 |
| 教学工程完整结果 | `学习/算子优化与Agent实训/results/` | 沿用学习工程忽略规则；源码和已纳入的样例结果仍随 Git 保存 |
| 环境重建与 editable 依赖 | 服务器 `env/`、`third_party/`、`runtime/`、`packages/`、`.venv/` | `env/` 的依赖说明、版本与补丁入库；已安装环境、源码依赖及二进制包保留原位置 |

仓库中的旧报告可能指向未上传的原始文件或服务器绝对路径。这些链接是原始材料定位信息，不代表网页上都可直接打开。正式复现必须取得对应归档并核验其既有 manifest/哈希，不能用摘要替代原始证据。

归档传输或未来新增证据时，继续记录任务/源码版本、协议、设备 PCI 身份、运行编号、采样边界和 SHA-256。独立观测分别保留，不能把旧材料改标成新设备实测。
