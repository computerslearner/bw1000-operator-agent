import unittest
import torch

from operator_bench.advanced_f32_check import _check_matmul_case, _matmul_cases, check_f32
from operator_bench.advanced_f32_reference import ref_matmul_f32
from operator_bench.advanced_f32_cuda import load_advanced_f32_cuda


class MatMulEvaluatorTests(unittest.TestCase):
    def test_rectangular_hand_example(self):
        cases = {name: args for name, _, args in _matmul_cases()}
        args = cases['H01-hand']
        torch.testing.assert_close(ref_matmul_f32(*args), torch.tensor([[4., 5.], [10., 11.]]))
        result = _check_matmul_case(ref_matmul_f32, args, 'cpu')
        self.assertEqual(result['output_shape'], [2, 2])
        self.assertEqual(result['over_threshold_count'], 0)

    def test_rejects_wrong_output_and_input_mutation(self):
        args = (torch.ones(2, 3), torch.ones(3, 4))
        for wrong in (lambda a, b: torch.zeros_like(a),
                      lambda a, b: (a @ b).half(),
                      lambda a, b: torch.full((2, 4), float('nan'))):
            with self.assertRaises(AssertionError):
                _check_matmul_case(wrong, args, 'cpu')
        def mutates_b(a, b):
            b.zero_()
            return a @ b
        with self.assertRaisesRegex(AssertionError, 'input modified'):
            _check_matmul_case(mutates_b, args, 'cpu')


@unittest.skipUnless(torch.cuda.is_available() and not torch.version.hip, 'NVIDIA CUDA required')
class MatMulCudaTests(unittest.TestCase):
    def test_both_variants_full_matrix_and_lifecycle(self):
        for task in ('matmul_f32', 'matmul_f32_tiled'):
            with self.subTest(task=task):
                result = check_f32(task=task)
                self.assertEqual(result['cases'], 18)
                self.assertTrue(result['same_input_address_check'])
                self.assertTrue(result['output_lifetime_check'])

    def test_current_stream_and_invalid_inputs(self):
        module = load_advanced_f32_cuda()
        with torch.cuda.stream(torch.cuda.Stream()):
            a = torch.rand(17, 33, device='cuda')
            b = torch.rand(33, 19, device='cuda')
            for task in ('matmul_f32', 'matmul_f32_tiled'):
                fn = getattr(module, task)
                torch.testing.assert_close(fn(a, b, 256), a @ b, atol=1e-4, rtol=1e-4)
                for x, y, block in ((a.half(), b, 256), (a, b.half(), 256),
                                    (a[:, ::2], b, 256), (a, b[:-1], 256),
                                    (a[:0], b, 256), (a, b, 96)):
                    with self.subTest(task=task, shape=x.shape), self.assertRaises(RuntimeError):
                        fn(x, y, block)
            for block in (32, 1024):
                torch.testing.assert_close(module.matmul_f32(a, b, block), a @ b, atol=1e-4, rtol=1e-4)
                with self.assertRaises(RuntimeError):
                    module.matmul_f32_tiled(a, b, block)


if __name__ == '__main__':
    unittest.main()
