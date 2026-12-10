"""第4课：阅读并重复运行学生 CUDA ReduceSum 的正确性测试。

在服务器课程根目录执行：
    timeout 120 bash scripts/run_gpu.sh -m unittest discover \
        -s tests -p test_reduce_sum_cuda.py -v

只检查 exercises/cuda_ops.cu，不调用 solutions，不进行性能计时。
没有 NVIDIA CUDA 时标记 skipped；skipped 不代表 CUDA 实现通过。
"""

import unittest

import torch

from operator_bench.check import check
from operator_bench.cuda import load_cuda


BLOCKS = (64, 128, 256)


@unittest.skipUnless(
    torch.cuda.is_available() and torch.version.hip is None,
    "需要 NVIDIA CUDA；请在服务器使用 scripts/run_gpu.sh 运行",
)
class ReduceSumCudaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # 整个测试类只加载一次学生扩展；读取这个模块的 reduce_sum。
        cls.module = load_cuda("exercises")

    def _assert_reduction(self, x, block, expected=None):
        """一次检查：准备原始副本 → 调用学生函数 → 对比 → 复查输入。"""
        before = x.clone()

        if expected is None:
            # 从调用前的副本计算标准答案，避免输入被修改污染标准答案。
            expected = torch.sum(before, dim=-1, keepdim=True)

        # 真正调用 Python → C++ 包装 → CUDA 内核的地方。
        y = self.module.reduce_sum(x, block)
        torch.cuda.synchronize()

        # 属性检查：二维行求和必须输出 [R,1]，类型和设备也要保持。
        self.assertEqual(tuple(y.shape), (x.size(0), 1))
        self.assertEqual(y.dtype, x.dtype)
        self.assertEqual(y.device, x.device)

        # 数值检查：允许 FP32 归约顺序引起的小误差，沿用迁移检查容差。
        torch.testing.assert_close(y, expected, rtol=1e-4, atol=1e-3)

        # 输入保护：检查输出正确之外，输入是否仍保持原样。
        self.assertTrue(torch.equal(x, before), "reduce_sum 修改了输入")

        # 重复性：同一输入再调用一次，应得到完全一致的输出。
        again = self.module.reduce_sum(x, block)
        torch.cuda.synchronize()
        torch.testing.assert_close(again, y, rtol=0, atol=0)
        self.assertTrue(torch.equal(x, before), "第二次调用修改了输入")

    def test_hand_calculated_example(self):
        """先用可手算的结果判断归约轴与输出形状。"""
        for block in BLOCKS:
            with self.subTest(block=block):
                x = torch.tensor(
                    [[1.0, -1.0, 3.0], [-4.0, 5.0, 0.0]],
                    device="cuda", dtype=torch.float32,
                )
                # 第一行=3，第二行=1；不能把整个矩阵加成一个数4。
                expected = torch.tensor(
                    [[3.0], [1.0]], device="cuda", dtype=torch.float32,
                )
                self._assert_reduction(x, block, expected)

    def test_three_shapes(self):
        """3种形状 × 3种block：检查短行、跨步读列与多行寻址。"""
        torch.manual_seed(7)
        for rows, cols in [(1, 33), (7, 1003), (128, 4097)]:
            x = torch.randn(rows, cols, device="cuda", dtype=torch.float32)
            for block in BLOCKS:
                # subTest让失败信息指出具体shape和block，并继续其他子用例。
                with self.subTest(shape=(rows, cols), block=block):
                    # 各子用例使用独立副本，不相互污染。
                    self._assert_reduction(x.clone(), block)

    def test_empty_dimensions(self):
        """3种空维度 × 3种block；[7,0]必须写出7个零。"""
        for rows, cols in [(7, 0), (0, 33), (0, 0)]:
            for block in BLOCKS:
                with self.subTest(shape=(rows, cols), block=block):
                    x = torch.empty(rows, cols, device="cuda", dtype=torch.float32)
                    expected = torch.zeros(rows, 1, device="cuda", dtype=torch.float32)
                    self._assert_reduction(x, block, expected)

    def test_existing_checker(self):
        """复用原check.py：每种block检查8种列数×4种数值模式。"""
        for block in BLOCKS:
            with self.subTest(block=block):
                result = check(
                    target="exercises", device="cuda",
                    task="reduce_sum", block=block,
                )
                self.assertEqual(result["status"], "ok")
                self.assertEqual(result["cases"], 32)


if __name__ == "__main__":
    unittest.main(verbosity=2)
