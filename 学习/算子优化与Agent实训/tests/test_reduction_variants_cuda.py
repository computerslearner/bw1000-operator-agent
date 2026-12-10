import unittest

import torch

from operator_bench.advanced_check import check_advanced
from operator_bench.check import check


@unittest.skipUnless(torch.cuda.is_available(), "需要 NVIDIA CUDA GPU")
class ReductionVariantCudaTests(unittest.TestCase):
    def test_softmax_and_rmsnorm_warp_variants(self):
        for task in ("softmax_warp", "rmsnorm_warp"):
            with self.subTest(task=task):
                self.assertEqual(check_advanced(task=task, target="exercises", block=256)["cases"], 4)

    def test_reduce_sum_warp_variant(self):
        self.assertEqual(check(target="exercises", device="cuda", task="reduce_sum_warp", block=256)["cases"], 32)


if __name__ == "__main__":
    unittest.main()
