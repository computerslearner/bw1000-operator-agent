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

## 补充课程的一手资料（2026-11-16）

详细学习顺序见[补充学习路线](补充学习路线.md)，对应计划表的“韩灵康”工作表。原始页面、三篇论文全文和计划表副本保存在 `third_party/reading/`；[清单](../third_party/reading/manifest.json)记录来源URL、导入日期、原始名称、实际保存路径和SHA256。原有上游代码清单保持独立，不将网页和源码混为同一固定版本。

| 用途 | 原始来源 | 先读什么 | 本地阅读副本 |
| --- | --- | --- | --- |
| 可信计时、带宽、访存 | [CUDA Best Practices 12.9.1](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-c-best-practices-guide/index.html) | Timing、Effective Bandwidth、Coalescing | [HTML](../third_party/reading/cuda-best-practices.html) |
| Event单位与同步 | [PyTorch 2.9 Event](https://docs.pytorch.org/docs/2.9/generated/torch.cuda.Event.html) | record/synchronize/elapsed_time | [HTML](../third_party/reading/torch-event.html) |
| 性能证据 | [Nsight Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)、[CLI](https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html) | Occupancy、MemoryWorkloadAnalysis、replay、section/export | [Guide](../third_party/reading/nsight-profiling.html)、[CLI](../third_party/reading/nsight-cli.html) |
| 当前权限错误 | [ERR_NVGPUCTRPERM](https://developer.nvidia.com/ERR_NVGPUCTRPERM) | 错误含义与管理员权限策略 | [HTML](../third_party/reading/nsight-permissions.html) |
| 精度和任务语义 | [Numerical Accuracy](https://docs.pytorch.org/docs/2.9/notes/numerical_accuracy.html)、[LayerNorm](https://docs.pytorch.org/docs/2.9/generated/torch.nn.LayerNorm.html)、[RMSNorm](https://docs.pytorch.org/docs/2.9/generated/torch.nn.RMSNorm.html)、[Softmax](https://docs.pytorch.org/docs/2.9/generated/torch.nn.functional.softmax.html) | 累加、TF32、轴、eps、有偏方差 | [Numerics](../third_party/reading/torch-numerics.html)、[LN](../third_party/reading/torch-layernorm.html)、[RMS](../third_party/reading/torch-rmsnorm.html)、[Softmax](../third_party/reading/torch-softmax.html) |
| 归一化论文 | Ba等，[*Layer Normalization*，2016](https://arxiv.org/abs/1607.06450)；Zhang/Sennrich，[*RMSNorm*，2019](https://arxiv.org/abs/1910.07467) | 统计方式、重新居中与缩放、实验前提 | [LN全文](../third_party/reading/paper-layernorm.pdf)、[RMS全文](../third_party/reading/paper-rmsnorm.pdf) |
| 评价和复现 | Ouyang等，[*KernelBench*，2025](https://arxiv.org/abs/2502.10517) | 任务、正确性、fast_p、反馈和平台差异 | [全文](../third_party/reading/paper-kernelbench.pdf) |
| Triton | [VectorAdd](https://triton-lang.org/main/getting-started/tutorials/01-vector-add.html)、[LayerNorm](https://triton-lang.org/main/getting-started/tutorials/05-layer-norm.html) | program/tile/mask，归一化前向 | [VectorAdd](../third_party/reading/triton-vector-add.html)、[LayerNorm](../third_party/reading/triton-layernorm.html) |
| Triton驱动链接 | [官方driver](https://github.com/triton-lang/triton/blob/main/third_party/nvidia/backend/driver.py)、[knobs](https://github.com/triton-lang/triton/blob/main/python/triton/knobs.py) | libcuda查找与TRITON_LIBCUDA_PATH，已与安装的3.5.1核对 | [driver快照](../third_party/reading/triton-driver-source.py)、[knobs快照](../third_party/reading/triton-knobs-source.py) |
| IR与lowering | [MLIR Toy 1](https://mlir.llvm.org/docs/Tutorials/Toy/Ch-1/)、[5](https://mlir.llvm.org/docs/Tutorials/Toy/Ch-5/)、[6](https://mlir.llvm.org/docs/Tutorials/Toy/Ch-6/) | 高层语义、partial lowering、LLVM与JIT | [Ch1](../third_party/reading/mlir-toy.html)、[Ch5](../third_party/reading/mlir-lowering.html)、[Ch6](../third_party/reading/mlir-llvm.html) |

在线滚动文档不等于本机软件版本；版本边界以环境说明为准。论文用于方法与概念依据，其原文性能数字不转用为当前RTX5090结果。计划表和引用材料是输入证据，不会随课程进度自动更新。
