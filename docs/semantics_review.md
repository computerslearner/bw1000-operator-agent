# 数值语义与验收状态

首题add_relu_fp32_v1四件套已经可执行：同形1D连续FP32输入，y=relu(a+b)，不修改输入，rtol=1e-5，atol=1e-6。6个初始随机用例和18个边界检查通过。参考验证不混入计时。

其余任务目前仅保留实施手册约定，尚无可执行基线，不标记阶段02全部完成：

| 任务 | 已知约定 | 后续需落实 |
|---|---|---|
| Add+ReLU FP16 | 加法先FP16舍入，再ReLU | 正式输入域和容差 |
| ReduceSum | 2D最后一维，keepdim=True，FP32输出 | FP16输入/FP32累加与参考细则 |
| Softmax | 最后一维稳定计算 | 指数、归约和输出精度及容差 |
| RMSNorm | 最后一维，gamma长度D，eps=1e-5 | 中间舍入和容差 |
| MatMul | 连续非转置A[M,K]×B[K,N] | 累加及输出舍入、容差 |
| Residual+RMSNorm | U=X+R先FP16舍入，仅返回Y | 正式参考与结构基线 |
| MatMul+Bias+SiLU | bias长度N | 矩阵结果、bias、SiLU各阶段舍入 |
| LayerNorm兼容 | 单独维护 | 归一化维度、epsilon、gamma/beta |

最终清单由导师及协作方另行确认并隔离保管；目前未生成或读取最终验收样本。Agent可见开发数据不冒充隐藏最终测试。
