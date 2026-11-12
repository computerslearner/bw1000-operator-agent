# 首题FP32 Add+ReLU

从项目根目录激活环境后，执行：

```bash
python examples/add_relu_fp32/check.py
```

终端打印实际report.json路径。预期24个开发检查通过，其中6个随机用例对应首题要求，18个覆盖零值、交替符号与正值尾块。

唯一维护的代码位于：
- ../../tasks/add_relu_fp32_v1/reference.py：参考与输入生成。
- ../../kernels/add_relu_fp32.py：HCU实现、block/threads与尾块保护。
- ../../tasks/add_relu_fp32_v1/cases.json、eval_config.json：测试与精度计时规则。
- ../../runner/：编译、验证和计时。

本目录reference.py、kernel.py只转出上述维护入口，避免两份实现发生漂移。详细命令与限制见项目根README.md。
