# formal-adaptive04 完整冻结实验

- 设备：`0000:86:00.0`；镜像：`sha256:1dcedaa3229a479a7345d3ee014966b9c24fbdeeebb8dee572665eaf0cbbd67d`。
- source registry SHA-256：`285265da43445929ccf436871171e188c89c6ec7137720d6e4283cfdafa9369c`。
- 模型请求：30；输入 tokens：37337；输出 tokens：23781；思考 tokens：11490；服务时间：1510.934s。
- 正确性报告：各 case 均为 [('layernorm_compat_v1', 36, 36), ('matmul_v1', 24, 24), ('reduce_sum_v1', 36, 36)]。
- 隐藏/导师封存集：不存在；`formal_performance_eligible=false`。
- 控制器/平台/编译/数值/性能失败分类：{'controller': 30}。

## 结果边界

LayerNorm 与 MatMul 的固定/Menu 臂复用了 adaptive-04 已冻结的正确候选，反馈与盲臂的模型提案在本适配器中因 controller 错误未进入新候选计时；因此本批不能支持反馈相对盲臂的独立增益结论。ReduceSum 按预登记 no-new-mechanism 规则四臂均为 G0 控制。

原始服务器冻结目录：`/srv/shaowenjie-storage/hlk/tmp/2026-12-13-BW1000硬件感知优化验证/reduce-sum-v2/shape-search/results/matrix-exploration/formal-adaptive04-20261218-01/runner/formal_adaptive04.json` 的同一 `freeze-20261218-01` 运行目录；完整原始 result/cost 仍保留在服务器，当前目录只保存小型摘要与哈希入口。
