# 数值语义与验收状态

首题add_relu_fp32_v1四件套已经可执行：同形1D连续FP32输入，y=relu(a+b)，不修改输入，rtol=1e-5，atol=1e-6。6个初始随机用例和18个边界检查通过。参考验证不混入计时。

八项毕设开发契约已接入统一评测。每项均有独立 PyTorch 参考、登记内核、八个开发形状和 19 项正确性检查。契约、容差及其哈希见 `configs/bw1000_optimization_study.json` 引用的任务目录。每周 F32-v1 另行登记。

| 任务 | 当前开发契约 |
|---|---|
| Add+ReLU FP16 | 同形 FP16 输入，加法结果先舍入至 FP16，再执行 ReLU，返回 FP16。 |
| ReduceSum | 二维 FP16 输入，最后一维 FP32 求和，保留该维并返回 FP32。 |
| Softmax | 最后一维 FP32 稳定计算，结果转换为 FP16。 |
| RMSNorm | 最后一维 FP32 均方，epsilon 为 1e-5，乘以 gamma 后转为 FP16。 |
| MatMul | 连续非转置 FP16 输入，矩阵乘 FP32 累加，返回 FP16。 |
| Residual+RMSNorm | 残差加法先舍入至 FP16，再执行 FP32 统计和仿射变换，只返回 FP16 的 Y。 |
| MatMul+Bias+SiLU | FP32 矩阵累加后舍入至 FP16，加 bias 后再舍入至 FP16，FP32 SiLU 后转换为 FP16。 |
| LayerNorm 兼容项 | 最后一维以 FP32 计算均值、方差和仿射变换，epsilon 为 1e-5，返回 FP16。 |

开发结果入口为 `results/research/optimization-v1/summary.json`。直接库对照、模型生成、搜索和独立复核均保留各自的候选及报告身份。

最终清单由导师及协作方另行确认并隔离保管；目前未生成或读取最终验收样本。Agent可见开发数据不冒充隐藏最终测试。
