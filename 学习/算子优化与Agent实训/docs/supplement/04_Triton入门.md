# 补充04：从 CUDA 线程到 Triton 的 tile 与 mask

前置：自己完成CUDA逐元素算子，理解尾块与边界。对应计划第21周；不用提前跳过CUDA基础。目标是读懂并重写VectorAdd，再改成Add+ReLU，比较不同表达方式。

## 1. 理论：改变的是编程抽象

CUDA起步示例常让一个线程处理一个元素。Triton让一个program instance描述一组元素的工作，用向量化的索引表示tile。编译器再将这些操作映射到GPU线程与指令。

| CUDA中熟悉的概念 | Triton中先理解什么 |
| --- | --- |
| blockIdx与threadIdx算单个索引 | `program_id`定位一组工作，`arange`生成一组偏移 |
| `if (i < n)`保护尾部 | `mask = offsets < n`保护load和store |
| 指针读取/写入 | `tl.load`、`tl.store` |
| grid覆盖输入 | program数量按ceil(N/BLOCK_SIZE)计算 |

`BLOCK_SIZE`是本例一个program处理的元素数，不是CUDA线程数。`num_warps`也不能随意等同于一个算法tile的大小。先读[官方VectorAdd教程](https://triton-lang.org/main/getting-started/tutorials/01-vector-add.html)的kernel与launch段落，只解释每个索引、mask和指针含义。

手算：N=1003，BLOCK_SIZE=256，共4个program。最后一个覆盖768—1023；合法到1002，后21个位置必须被mask挡住。mask应同时用于输入load和输出store，不只保护其中一个。

## 2. 检查当前环境

~~~bash
bash scripts/run_gpu.sh -c 'import torch, triton; print(torch.__version__, triton.__version__); print(torch.cuda.get_device_name())'
~~~

当前个人环境已有Triton 3.5.1，不需要另建环境或覆盖PyTorch依赖。import成功只是前置检查；下面内核能编译、正确运行才算完成本平台示例验证。官方在线文档是滚动更新页，复现时记录本机版本和本章资料快照日期。

### 本机已处理的链接前置

首次实际编译出现 `cannot find -lcuda`：驱动运行库 `/lib/x86_64-linux-gnu/libcuda.so.1` 存在，但编译器需要的无版本链接名 `libcuda.so` 不存在。现已在个人环境创建 `/disk2/hanlingkang/environment/lib/triton-driver/libcuda.so`，指向系统已有的 `libcuda.so.1`，未改系统库或安装新驱动。

[官方驱动查找代码](https://github.com/triton-lang/triton/blob/main/third_party/nvidia/backend/driver.py)和[配置定义](https://github.com/triton-lang/triton/blob/main/python/triton/knobs.py)说明 `TRITON_LIBCUDA_PATH` 的用途；当前安装的3.5.1实现也已检查并实测。使用下面命令级变量指定个人目录，不需要写入`.bashrc`或修改全局配置：

~~~bash
readlink -f /disk2/hanlingkang/environment/lib/triton-driver/libcuda.so
~~~

不要把CUDA Toolkit的stub库当作真实驱动库使用。下面运行命令已包含本机需要的变量；换服务器时先重新检查实际驱动路径，不能照搬这个个人目录。

## 3. 跟写：最小可运行VectorAdd

阅读后保存为自己的 `exercises/triton_vector_add.py`。以下是参考演示，不代替后面的独立任务。

~~~python
import torch
import triton
import triton.language as tl


@triton.jit
def add_kernel(A, B, Y, n, BLOCK_SIZE: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n
    a = tl.load(A + offsets, mask=mask, other=0.0)
    b = tl.load(B + offsets, mask=mask, other=0.0)
    tl.store(Y + offsets, a + b, mask=mask)


def vector_add(a, b, block=256):
    if not a.is_cuda or not b.is_cuda or a.device != b.device:
        raise ValueError("两个输入需要在同一CUDA设备")
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError("起步版只接受同形一维输入，不支持广播")
    if a.dtype != torch.float32 or b.dtype != torch.float32:
        raise ValueError("起步版只支持FP32")
    if not a.is_contiguous() or not b.is_contiguous():
        raise ValueError("起步版只支持连续输入")
    if block not in (64, 128, 256, 512):
        raise ValueError("非法block")
    with torch.cuda.device(a.device):
        y = torch.empty_like(a)
        if a.numel() > 0:
            grid = (triton.cdiv(a.numel(), block),)
            add_kernel[grid](a, b, y, a.numel(), BLOCK_SIZE=block)
    return y


def main():
    torch.manual_seed(23)
    cases = 0
    for n in (0, 1, 31, 32, 33, 1003, 65536):
        for block in (128, 256):
            a = torch.randn(n, device="cuda")
            b = torch.randn_like(a)
            before_a, before_b = a.clone(), b.clone()
            y = vector_add(a, b, block)
            assert y.shape == a.shape and y.dtype == a.dtype and y.device == a.device
            torch.testing.assert_close(y, a + b)
            torch.testing.assert_close(vector_add(a, b, block), y, rtol=0, atol=0)
            assert torch.equal(a, before_a) and torch.equal(b, before_b)
            cases += 1
    print({"status": "ok", "task": "triton_vector_add", "cases": cases})


if __name__ == "__main__":
    main()
~~~

~~~bash
TRITON_LIBCUDA_PATH=/disk2/hanlingkang/environment/lib/triton-driver bash scripts/run_gpu.sh -m exercises.triton_vector_add
~~~

首次包含JIT编译，不能把首次耗时与缓存后的CUDA版本直接比较。空输入直接返回而不启动零grid。不要去掉mask后在共享GPU上制造越界；用纸上索引推演解释反例即可。

## 4. 独立手写操作

1. 关掉示例，自建 `exercises/triton_add_relu.py`，从空白重写索引、load、相加、ReLU和store。
2. 保留同shape、FP32、同设备、连续输入的约束，先不支持广播。
3. 写自己的边界检查，至少包含上述7种长度、全零、正负交替、相加后跨过零点的输入。
4. 用PyTorch `torch.relu(a+b)`做数值标准，记录输出属性、输入保护与重复一致性。
5. 按补充01测小中大三组输入，比较PyTorch、自己的CUDA融合版、Triton版，使用相同dtype/输出分配范围与统计协议。
6. 只改变BLOCK_SIZE做单因素实验，不在入门阶段同时启用Autotune、改变warp数量和精度。

在 `results/learning/12_triton/README.md` 回答：为什么一个program描述多个元素？最后一个program哪些元素无效？`mask`与CUDA的边界判断如何对应？性能差异是否稳定？

## 5. 再阅读LayerNorm教程时看什么

[官方LayerNorm教程](https://triton-lang.org/main/getting-started/tutorials/05-layer-norm.html)结合前向和反向，起步只读前向部分，标出均值、方差、gamma/beta、行索引和mask。先用补充03的FP32语义核对，不要求立即复制反向、锁、完整benchmark或训练集成。

## 6. 验收

VectorAdd的14个参考用例通过只是起点；个人交付是自己重写的Add+ReLU、扩展边界输入、三组正常计时、版本与源码哈希、一页CUDA/Triton表达对照。Triton写法更短不代表自然更快；没有实测前不写性能结论。

本章原样参考代码已在当前RTX5090、Triton3.5.1上通过14例，使用了上述命令级驱动路径。首次链接失败与修复后成功分开保留；这不将你的独立Add+ReLU任务标为完成。

回到[学习路线](../补充学习路线.md)。
