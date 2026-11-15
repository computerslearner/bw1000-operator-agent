# 源码地图与来源

阅读顺序：KernelBench 的小任务 → CUDA Samples 索引与归约 → PyTorch 扩展 → smolagents 工具与循环。先读表中指定函数，再回到练习，不要求通读四个仓库。

## 读哪些文件

| 课程 | 本地源码 | 先找什么 | 学完手写什么 |
| --- | --- | --- | --- |
| 1 | [KernelBench ReLU](../third_party/KernelBench/KernelBench/level1/19_ReLU.py) | Model.forward、get_inputs、get_init_inputs | 参考计算、输入与比较规则 |
| 2 | [vectorAdd.cu](../third_party/cuda-samples/Samples/0_Introduction/vectorAdd/vectorAdd.cu) | vectorAdd；main 中的分配、复制、启动、检查 | 独立 CUDA ReLU |
| 2 | [muladd.cu](../third_party/extension-cpp/extension_cpp/extension_cpp/csrc/cuda/muladd.cu)、[muladd.cpp](../third_party/extension-cpp/extension_cpp/extension_cpp/csrc/muladd.cpp) | mymuladd_cuda、TORCH_LIBRARY、CUDA 实现注册 | Python 调用 C++/CUDA 的包装 |
| 3、5 | [bandwidthTest.cu](../third_party/cuda-samples/Samples/1_Utilities/bandwidthTest/bandwidthTest.cu) | CUDA Event、传输方向、字节数与带宽 | 区分计时边界，计算有效带宽 |
| 4 | [reduction_kernel.cu](../third_party/cuda-samples/Samples/2_Concepts_and_Techniques/reduction/reduction_kernel.cu) | reduce0、reduce1 的索引、共享内存和同步 | 行归约，随后逐项优化 |
| 7 | [KernelBench eval.py](../third_party/KernelBench/src/kernelbench/eval.py) | eval_kernel_against_ref；编译、正确性、性能阶段 | 可独立运行的评测工具 |
| 7 | [tools.py](../third_party/smolagents/src/smolagents/tools.py)、[agents.py](../third_party/smolagents/src/smolagents/agents.py) | Tool、MultiStepAgent、ToolCallingAgent | 参数验证、工具调用、反馈与停止 |

每次读源码只做三件事：写出函数的输入输出；画出调用顺序；关掉源码写一个缩小版。随后换一个形状或错误输入检查理解。

## 固定版本

本地保留的是选定原文件，不是完整可安装仓库。不要进入 third_party 执行整个工程安装。

| 工程 | 本课程固定提交 | 使用范围 |
| --- | --- | --- |
| [NVIDIA/cuda-samples](https://github.com/NVIDIA/cuda-samples/tree/3559ca4d088e12db33d6918621cab5c998ccecf1) | 3559ca4d088e12db33d6918621cab5c998ccecf1（v12.4） | 三个教学样例；未宣称所有样例都在 CUDA 12.2 构建过 |
| [pytorch/extension-cpp](https://github.com/pytorch/extension-cpp/tree/9f8446e25710c83d85ec26fc55f3ebed2b937767) | 9f8446e25710c83d85ec26fc55f3ebed2b937767 | 标准 ATen 示例；Stable ABI 分支需要 PyTorch 2.10+，本环境不使用 |
| [ScalingIntelligence/KernelBench](https://github.com/ScalingIntelligence/KernelBench/tree/423217d9fda91e0c2d67e4a43bf62f96f6d104f1) | 423217d9fda91e0c2d67e4a43bf62f96f6d104f1 | 任务语义与评测源码导读；本教材的小工具不等于完整 KernelBench |
| [huggingface/smolagents](https://github.com/huggingface/smolagents/tree/cd1a6b6e8badbe0d37721ed8d5b87209bb715916) | cd1a6b6e8badbe0d37721ed8d5b87209bb715916 | 工具和循环导读；最小 Agent 不依赖安装该框架 |

[manifest.json](../third_party/manifest.json) 记录逐文件原始路径、固定 URL、导入日期和 SHA256。NVIDIA、KernelBench、smolagents 的许可证随原文件保留；extension-cpp 此固定树未找到独立 LICENSE，不为它补造许可证。其快照仅作本地源码导读；后续公开再分发前需核实授权。

solutions/ 和 operator_bench/ 是本课程的教学实现。它们采用上述概念组织，不冒充上游实现；例如这里使用 pybind，小于上游 dispatcher 注册示例的覆盖范围。第三方原文件不在练习中修改。

## 核对接口的官方文档

- [CUDA 编程指南](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html)：线程层级、内存与同步；阅读时留意对应 Toolkit 版本。
- [PyTorch 2.5 C++ 扩展](https://pytorch.org/docs/2.5/cpp_extension.html)：load、编译参数和缓存。
- [PyTorch 2.5 CUDA Event](https://pytorch.org/docs/2.5/generated/torch.cuda.Event.html)：记录、同步与时间单位。
- [Ollama Chat API](https://docs.ollama.com/api/chat)：messages、stream、format、options；ollama_chat 适配器使用此路径。
- [Ollama Generate API](https://docs.ollama.com/api/generate)：raw prompt 和结构化输出；现有 Qwen3 模板使用此请求路径，适配范围见环境说明。

这些链接是接口依据，不代替本课程在具体环境上的验证。CPU 使用 PyTorch 2.5.1，远程复用 2.9.1；实际通过项目见 [环境和运行](环境和运行.md)。

DSH 当前尚未取得可核对的固定可用版本；DCU/TileLang-Hygon 也未在本轮验证。第 8 课给出接入任务，不能将这些部分计为已完成实验。
