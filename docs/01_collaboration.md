# 共享评测接口草案（待韩灵康、张昊共同确认）

双方共用任务四件套和报告Schema，个人方法模块分别维护。当前仅实现add_relu_fp32_v1。

入口：python -m runner.evaluate --candidate kernels/<source>.py --block <int> --threads <int>。
候选接口：build(n, *, block=256, threads=128)，返回接受(a,b,y)并写满输出的对象。
执行顺序：设备核验→编译→开发正确性→正确后计时→报告。只检查时加--check-only。
报告：schemas/evaluation_result.json；每个字段的实际数据见reports/evaluations/<run_id>/report.json。
失败状态分别包含compile_failed、correctness_failed、timing_failed、timing_unstable、timed_out、output_limit、platform_error；错误候选不进入性能排名。

拟共享：任务定义、差分检查、进程控制、计时和报告。韩灵康个人主线：融合/分块/数据保存、候选选择、性能实验；张昊主线：正确性错误定位与修复。共享模块作者和复用修改应如实记录，不重复主张公共平台创新。

需人工完成：双方共同运行同一候选，确认任务、容差、计时口径和状态字段；明确公共模块维护人。当前文档不是已经达成的团队协议。
