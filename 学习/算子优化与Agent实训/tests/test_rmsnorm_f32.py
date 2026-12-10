import unittest
import torch

from operator_bench.advanced_f32_check import _rmsnorm_cases, _check_rmsnorm_case, check_f32
from operator_bench.advanced_f32_reference import ref_rmsnorm_f32
from operator_bench.advanced_f32_cuda import load_advanced_f32_cuda


class RMSNormEvaluatorTests(unittest.TestCase):
    def test_near_zero_detects_missing_epsilon(self):
        cases = {name: args for name, _, args in _rmsnorm_cases()}
        args = cases['R02-near_zero']
        with self.assertRaises(AssertionError):
            _check_rmsnorm_case(lambda x, g: x * torch.rsqrt((x*x).mean(-1, keepdim=True)) * g,
                                args, 'cpu')
        self.assertEqual(_check_rmsnorm_case(ref_rmsnorm_f32, args, 'cpu')['over_threshold_count'], 0)

    def test_gamma_is_required_and_protected(self):
        args = (torch.tensor([[1., -2., 3.]]), torch.tensor([.5, 1., 1.5]))
        with self.assertRaises(AssertionError):
            _check_rmsnorm_case(lambda x, g: ref_rmsnorm_f32(x, torch.ones_like(g)), args, 'cpu')
        def changes_gamma(x, g):
            g.zero_()
            return torch.zeros_like(x)
        with self.assertRaisesRegex(AssertionError, 'input modified'):
            _check_rmsnorm_case(changes_gamma, args, 'cpu')
        with self.assertRaisesRegex(AssertionError, 'dtype'):
            _check_rmsnorm_case(lambda x, g: ref_rmsnorm_f32(x, g).half(), args, 'cpu')


@unittest.skipUnless(torch.cuda.is_available() and not torch.version.hip, 'NVIDIA CUDA required')
class RMSNormCudaTests(unittest.TestCase):
    def test_v2_matrix_specials_and_lifecycle(self):
        result = check_f32(task='rmsnorm_f32', device='cuda')
        self.assertEqual(result['cases'], 20)
        self.assertTrue(result['same_input_address_check'])
        self.assertTrue(result['output_lifetime_check'])

    def test_current_stream_block_extremes_and_invalid_inputs(self):
        module = load_advanced_f32_cuda()
        with torch.cuda.stream(torch.cuda.Stream()):
            x = torch.rand(3, 4097, device='cuda')
            gamma = torch.linspace(.5, 1.5, 4097, device='cuda')
            for block in (32, 1024):
                torch.testing.assert_close(module.rmsnorm_f32(x, gamma, block),
                                           ref_rmsnorm_f32(x, gamma), atol=1e-5, rtol=1e-5)
        for a, g, block in ((x.half(), gamma, 256), (x, gamma.half(), 256),
                             (x[:, ::2], gamma, 256), (x, gamma[:-1], 256),
                             (x[:0], gamma, 256), (x, gamma, 96)):
            with self.subTest(block=block, shape=a.shape), self.assertRaises(RuntimeError):
                module.rmsnorm_f32(a, g, block)


if __name__ == '__main__':
    unittest.main()
