"""在分配 GPU 上验证所有 tile/block 组合及非默认流。"""
import unittest

import torch

from operator_bench.advanced_check import check_advanced
from operator_bench.advanced_cuda import load_advanced_cuda
from operator_bench.agent import MATMUL_CONFIGS


@unittest.skipUnless(torch.cuda.is_available(), '需要 NVIDIA CUDA GPU')
class MatmulTuningCudaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = load_advanced_cuda('exercises')

    def test_all_pairs_pass_existing_shapes(self):
        for config in MATMUL_CONFIGS:
            with self.subTest(**config):
                result = check_advanced(task='matmul_tiled', **config)
                self.assertEqual(result['cases'], 4)

    def test_hand_example_and_partial_tiles_on_current_stream(self):
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            a = torch.tensor([[1, 2, 3], [4, 5, 6]], device='cuda', dtype=torch.float16)
            b = torch.tensor([[1, 2], [3, 4], [5, 6]], device='cuda', dtype=torch.float16)
            expected = torch.tensor([[22, 28], [49, 64]], device='cuda', dtype=torch.float16)
            for config in MATMUL_CONFIGS:
                with self.subTest(**config):
                    y = self.module.matmul_tiled(a, b, config['block'], config['tile'])
                    torch.testing.assert_close(y, expected, rtol=0, atol=0)
            a = torch.randn((33, 65), device='cuda', dtype=torch.float16)
            b = torch.randn((65, 35), device='cuda', dtype=torch.float16)
            before_a, before_b = a.clone(), b.clone()
            expected = (a.float() @ b.float()).half()
            for config in MATMUL_CONFIGS:
                y = self.module.matmul_tiled(a, b, config['block'], config['tile'])
                torch.testing.assert_close(y, expected, rtol=2e-2, atol=2e-2)
            self.assertTrue(torch.equal(a, before_a))
            self.assertTrue(torch.equal(b, before_b))
        stream.synchronize()

    def test_legacy_three_argument_interface_and_invalid_parameters(self):
        a = torch.ones((2, 3), device='cuda', dtype=torch.float16)
        b = torch.ones((3, 5), device='cuda', dtype=torch.float16)
        expected = torch.full((2, 5), 3, device='cuda', dtype=torch.float16)
        torch.testing.assert_close(self.module.matmul_tiled(a, b, 256), expected)
        for tile, block in ((8, 128), (16, 512), (24, 64), (32, 32)):
            with self.subTest(tile=tile, block=block), self.assertRaises(RuntimeError):
                self.module.matmul_tiled(a, b, block, tile)


if __name__ == '__main__':
    unittest.main()
