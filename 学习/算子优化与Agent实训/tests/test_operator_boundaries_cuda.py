"""Additional zero/near-zero/shift/spike cases, retaining the existing tolerances."""
import unittest

import torch

from exercises.operator_comparison import ROWS
from operator_bench.advanced_cuda import load_advanced_cuda


@unittest.skipUnless(torch.cuda.is_available(), '需要 NVIDIA CUDA GPU')
class OperatorBoundaryCudaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = load_advanced_cuda('exercises')

    def check_case(self, task, x, gamma, pattern, seed):
        before, gamma_before = x.clone(), gamma.clone()
        reference = torch.softmax(x.float(), dim=-1).half() if task == 'softmax' else (
            torch.nn.functional.rms_norm(x.float(), (x.shape[-1],), gamma.float(), eps=1e-5).half())
        for entry in (task, task + '_warp'):
            with self.subTest(task=entry, shape=tuple(x.shape), pattern=pattern, seed=seed):
                fn = getattr(self.module, entry)
                y = fn(x, 256) if task == 'softmax' else fn(x, gamma, 256)
                self.assertEqual((y.shape, y.dtype, y.device),
                                 (reference.shape, reference.dtype, reference.device))
                torch.testing.assert_close(y, reference, rtol=5e-3, atol=5e-3)
                self.assertTrue(torch.isfinite(y).all().item())
                self.assertTrue(torch.equal(x, before) and torch.equal(gamma, gamma_before))
                if task == 'softmax':
                    self.assertTrue((y >= 0).all().item())
                    torch.testing.assert_close(y.float().sum(dim=-1),
                                               torch.ones(x.shape[0], device=x.device), rtol=0, atol=2e-3)
                elif pattern == 'zero':
                    self.assertEqual(torch.count_nonzero(y).item(), 0)

    def test_softmax_zero_shift_spike_all_eight_shapes(self):
        for seed in (17, 23):
            torch.manual_seed(seed)
            for rows, cols in ROWS:
                gamma = torch.ones(cols, device='cuda', dtype=torch.float16)
                for pattern in ('zero', 'shift', 'spike'):
                    x = torch.zeros((rows, cols), device='cuda', dtype=torch.float16)
                    if pattern == 'shift':
                        x = (torch.randn_like(x) * 5 + 1000).half()
                    elif pattern == 'spike':
                        x[:, -1] = 80
                    self.check_case('softmax', x, gamma, pattern, seed)

    def test_rmsnorm_zero_nearzero_random_all_eight_shapes(self):
        for seed in (17, 23):
            torch.manual_seed(seed)
            for rows, cols in ROWS:
                gamma = torch.randn(cols, device='cuda', dtype=torch.float16)
                for pattern in ('zero', 'nearzero', 'random'):
                    x = torch.zeros((rows, cols), device='cuda', dtype=torch.float16)
                    if pattern != 'zero':
                        x = torch.randn_like(x) * (1e-5 if pattern == 'nearzero' else 1)
                    self.check_case('rmsnorm', x, gamma, pattern, seed)


if __name__ == '__main__':
    unittest.main()
