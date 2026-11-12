# HLK BW1000 算子实验

当前已通过G1环境验收，并完成首题FP32 Add+ReLU的独立开发评测。代码由Codex协助实现，使用者应亲自理解、修改和复现；公共评测工具不作为个人研究创新。

## 运行

```bash
cd /home/ubuntu/hlk
source env/activate.sh
python examples/add_relu_fp32/check.py
python -m runner.evaluate --candidate kernels/add_relu_fp32.py --block 256 --threads 128
```

第一条只检查正确性；第二条在正确性通过后计时。终端打印report.json的绝对路径。报告目录唯一，不覆盖先前运行。当前任务固定读取tasks/add_relu_fp32_v1四件套，CLI不能传入更宽松容差或最终测试路径。

错误反例：

```bash
python -m runner.evaluate --candidate tests/fixtures/missing_tail.py --fixture
```

预期返回correctness_failed和非零退出码，计时not_run。这个结果表示反例被检出，不表示平台故障。fixture始终不参加性能排名。

## 测试

```bash
python -m unittest discover -s tests
python scripts/validate_runner.py
```

unit测试不执行设备计算；第二条串行执行三次真实正确候选评测和两个错误反例，会新增独立原始报告。开发计时采用多组正常调用摊销墙钟时间，输入和编译在计时外，输出分配及完整计算在计时内；参考/候选交替先后顺序。详情见reports/runner_validation.md。

## 范围与后续

- 本CLI只用于已审阅的本地代码，子进程控制不构成安全沙箱，尚未向模型开放工具。
- 编译缓存当前强制关闭，编译时间单独记录；没有实现跨环境缓存复用。
- 独占设备与正式测试清单尚未确认，所有测量标为development_only。
- 模型服务、模型名称和入口依用户要求留空。
- 项目在feature/add-relu-evaluator分支，提交由Codex署名，仅保存在本机服务器，未推送远程。
- 当前环境与补丁见env/activate.README.md；不要删除editable安装依赖的third_party/tilelang-hygon目录。
