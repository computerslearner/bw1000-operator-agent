# 第 1 周毕设交付：CUDA ReLU baseline

这是一份独立、可复现的 Week 1 交付包，不覆盖课程 `exercises/` 中的个人作业。目标是把 PyTorch ReLU 参考实现转换为最小 CUDA baseline，并先完成正确性再进入计时。

## 固定实验约定

| 项目 | 固定值 |
| --- | --- |
| 输入 dtype | FP32 |
| 输入生成 | `x[i] = float(i % 11 - 5)` |
| 输入长度 | 31、32、33、1000、1003 |
| CUDA block | 256 threads |
| Grid | `(n + 256 - 1) / 256` |
| 设备 | 磐智204分配的 RTX 5090；进程内 device 0 |
| 编译架构 | `sm_120` |
| 编译器 | `/usr/local/cuda-12.9/bin/nvcc` |

管理页的 GPU 1 在当前服务器进程中通过 `CUDA_VISIBLE_DEVICES` 映射为 `cuda:0`，因此 baseline 固定调用 `cudaSetDevice(0)`。这不会选择另一张物理卡。

## 文件说明

- `src/reference.py`：PyTorch reference，使用 `torch.relu(x)` 生成期望输出。
- `src/relu_baseline.cu`：CUDA baseline。每个线程处理一个元素，包含边界检查和 CUDA 错误检查。
- `src/compare.py`：逐个元素比较 reference 与 CUDA 输出。
- `scripts/run_week1.sh`：固定编译、运行、生成 reference 和比较报告。
- `results/`：运行后保存两份原始输出和正确性报告。

## 运行命令

在服务器 VS Code 终端中：

```bash
cd /disk2/hanlingkang/operator-agent-study/week1_cuda_relu
bash scripts/run_week1.sh
```

脚本实际执行的关键编译命令是：

```bash
/usr/local/cuda-12.9/bin/nvcc \
  -std=c++17 -O2 -arch=sm_120 \
  src/relu_baseline.cu \
  -o build/relu_baseline
```

然后通过个人 GPU 入口运行：

```bash
/disk2/hanlingkang/environment/bin/run-on-gpu.sh \
  build/relu_baseline results/baseline.json
```

reference 使用课程统一 Python 入口：

```bash
bash ../scripts/run_gpu.sh src/reference.py \
  --device cuda --output results/reference.json
```

## 实现逻辑

CUDA kernel 中线程索引为：

```cpp
const int i = blockIdx.x * blockDim.x + threadIdx.x;
if (i < n) {
    y[i] = x[i] > 0.0f ? x[i] : 0.0f;
}
```

例如 `n=33`、`block=256` 时启动一个 block、256 个线程；只有前 33 个线程写结果，其余线程被 `i < n` 拦截。为了覆盖课程要求的边界，测试还包括 `31/32/33` 和 `1000/1003`。

主机端流程是：创建固定输入 → `cudaMalloc` → Host-to-Device 拷贝 → 启动 kernel → `cudaGetLastError` → `cudaDeviceSynchronize` → Device-to-Host 拷贝 → 与参考输出比较 → 释放显存。`CUDA_OK` 宏会把 CUDA 错误转换为可读信息并终止程序。

## 验收标准

1. baseline 可以用固定命令编译。
2. 五个边界长度全部打印 `passed`。
3. PyTorch reference 与 CUDA baseline 的输入逐项一致。
4. 输出逐元素一致，比较报告的 `correct` 为 `true`。
5. Git 提交只包含本周独立目录，不包含已有课程作业的未提交修改。

性能计时不放在本周 baseline 验收前面；先证明结果正确，下一阶段再使用预热、同步、CUDA Event 和多组统计。

## 本周实际验收结果

2026-11-18 在磐智204的 RTX 5090 上执行 `bash scripts/run_week1.sh`：baseline 编译成功，`N=31/32/33/1000/1003` 全部打印 `passed`；PyTorch reference 生成 5 组期望值；逐元素比较结果为 `correct=true`、`mismatches=[]`。

- [CUDA baseline stdout](results/run.log)
- [PyTorch reference 输出](results/reference.json)
- [CUDA baseline 输出](results/baseline.json)
- [正确性报告](results/correctness.json)
- [来源与结果清单](results/manifest.json)

本周先完成正确性，没有把性能数字混入 baseline 验收。
