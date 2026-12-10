import unittest

import torch

from operator_bench.advanced_f32_check import _layernorm_cases, _check_layernorm_case, check_f32
from operator_bench.advanced_f32_reference import ref_layer_norm, configure_cuda_precision
from operator_bench.advanced_f32_cuda import load_advanced_f32_cuda
from operator_bench.benchmark_f32 import _shape_label


class LayerNormEvaluatorTests(unittest.TestCase):
    def test_constant_rows_require_beta(self):
        cases = {name: args for name, _, args in _layernorm_cases()}
        args = cases['R02-constant']
        torch.testing.assert_close(ref_layer_norm(*args), args[2].expand_as(args[0]),
                                   atol=1e-5, rtol=1e-5)
        with self.assertRaises(AssertionError):
            _check_layernorm_case(lambda x, g, b: ref_layer_norm(x, g, torch.zeros_like(b)), args, 'cpu')

    def test_different_rows_reject_global_statistics_and_sample_variance(self):
        args = next(args for name, _, args in _layernorm_cases() if name == 'R02-row_difference-2026')
        def global_stats(x, g, b):
            return (x - x.mean()) * torch.rsqrt(x.var(unbiased=False) + 1e-5) * g + b
        def sample_variance(x, g, b):
            return (x - x.mean(-1, keepdim=True)) * torch.rsqrt(x.var(-1, keepdim=True) + 1e-5) * g + b
        for wrong in (global_stats, sample_variance):
            with self.assertRaises(AssertionError):
                _check_layernorm_case(wrong, args, 'cpu')
        self.assertEqual(_check_layernorm_case(ref_layer_norm, args, 'cpu')['over_threshold_count'], 0)
        self.assertEqual(_shape_label('layer_norm', 2), 'R04')

    def test_gamma_beta_protection_and_output_contract(self):
        args = (torch.tensor([[1., -2., 3.]]), torch.tensor([.5, 1., 1.5]), torch.tensor([-.2, 0., .2]))
        with self.assertRaises(AssertionError):
            _check_layernorm_case(lambda x, g, b: ref_layer_norm(x, torch.ones_like(g), b), args, 'cpu')
        def modifies_beta(x, g, b):
            b.zero_()
            return ref_layer_norm(x, g, b)
        with self.assertRaisesRegex(AssertionError, 'input modified'):
            _check_layernorm_case(modifies_beta, args, 'cpu')
        with self.assertRaisesRegex(AssertionError, 'dtype'):
            _check_layernorm_case(lambda x, g, b: ref_layer_norm(x, g, b).half(), args, 'cpu')


@unittest.skipUnless(torch.cuda.is_available() and not torch.version.hip, 'NVIDIA CUDA required')
class LayerNormCudaTests(unittest.TestCase):
    def test_spec_matrix_specials_and_same_address_lifecycle(self):
        result = check_f32(task='layer_norm')
        self.assertEqual(result['cases'], 8)
        self.assertEqual(result['task_id'], 'OP05')
        self.assertTrue(result['same_input_address_check'])
        self.assertTrue(result['output_lifetime_check'])

    def test_current_stream_blocks_and_invalid_parameters(self):
        configure_cuda_precision()
        module = load_advanced_f32_cuda()
        with torch.cuda.stream(torch.cuda.Stream()):
            x = torch.rand(3, 33, device='cuda')
            g = torch.linspace(.5, 1.5, 33, device='cuda')
            b = torch.linspace(-.25, .25, 33, device='cuda')
            for block in (32, 1024):
                torch.testing.assert_close(module.layer_norm(x, g, b, block), ref_layer_norm(x, g, b),
                                           atol=1e-5, rtol=1e-5)
        torch.cuda.synchronize()
        invalid = ((x.half(), g, b, 256), (x, g.half(), b, 256), (x, g, b.half(), 256),
                   (x[:, ::2], g, b, 256), (x, g[:-1], b, 256), (x, g, b[:-1], 256),
                   (x[:0], g, b, 256), (x, g, b, 96))
        for a, gamma, beta, block in invalid:
            with self.subTest(shape=a.shape, block=block), self.assertRaises(RuntimeError):
                module.layer_norm(a, gamma, beta, block)


if __name__ == '__main__':
    unittest.main()
