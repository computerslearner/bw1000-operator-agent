import unittest
from unittest.mock import patch

import torch

from operator_bench.advanced_f32_check import MATMUL_BK, _inputs, _matmul_cases, _reference, check_f32
from operator_bench.advanced_f32_cuda import load_advanced_f32_cuda
from operator_bench.advanced_f32_reference import configure_cuda_precision
from exercises.matmul_bk_compare import _paired_baseline_round


class MatMulBKContractTests(unittest.TestCase):
    def test_row_load_versions_have_separate_candidate_identities(self):
        self.assertIn('matmul_f32_row_bk16', MATMUL_BK)
        self.assertIn('matmul_f32_row_bk32', MATMUL_BK)
        self.assertEqual(MATMUL_BK['matmul_f32_row_bk16'], 16)
        self.assertEqual(MATMUL_BK['matmul_f32_row_bk32'], 32)

    def test_pair_labels_identify_cuda_baseline_without_replacing_pytorch_reference(self):
        fixture = dict(candidate={'sample': 1}, reference={'sample': 2},
                       pair_order={'event': [['reference', 'candidate']], 'wall': [['candidate', 'reference']]})
        with patch('exercises.matmul_bk_compare._paired_round', return_value=fixture):
            record = _paired_baseline_round(None, None, None)
        self.assertNotIn('reference', record)
        self.assertEqual(record['baseline']['sample'], 2)
        self.assertEqual(record['pair_order']['event'], [['baseline', 'candidate']])
        self.assertEqual(record['pair_order']['wall'], [['candidate', 'baseline']])

    def test_variants_keep_fp32_inputs_and_the_same_reference(self):
        for task in MATMUL_BK:
            args = _inputs(task, (2, 3, 4), 2026, 'cpu')
            self.assertTrue(all(t.dtype == torch.float32 for t in args))
            torch.testing.assert_close(_reference(task, args), args[0] @ args[1], atol=0, rtol=0)


@unittest.skipUnless(torch.cuda.is_available() and not torch.version.hip, 'NVIDIA CUDA required')
class MatMulBKCudaTests(unittest.TestCase):
    def test_row_bk16_preserves_legacy_bits_for_all_registered_inputs(self):
        configure_cuda_precision()
        module = load_advanced_f32_cuda()
        for name, _, cpu_args in _matmul_cases():
            with self.subTest(case=name):
                a, b = (t.cuda() for t in cpu_args)
                original = module.matmul_f32_tiled(a, b, 256)
                row_load = module.matmul_f32_row_bk16(a, b, 256)
                self.assertTrue(torch.equal(original.view(torch.uint8), row_load.view(torch.uint8)))

    def test_both_variants_pass_all_shapes_specials_and_lifecycle(self):
        for task in MATMUL_BK:
            report = check_f32(task=task)
            self.assertEqual(report['cases'], 18)
            self.assertEqual(report['bm'], 16)
            self.assertEqual(report['bn'], 16)
            self.assertEqual(report['block'], 256)
            self.assertEqual(report['bk'], MATMUL_BK[task])
            self.assertTrue(report['same_input_address_check'] and report['output_lifetime_check'])

    def test_bk16_adapter_is_bitwise_equal_to_legacy_on_all_cases(self):
        configure_cuda_precision()
        module = load_advanced_f32_cuda()
        for name, _, cpu_args in _matmul_cases():
            with self.subTest(case=name):
                a, b = (t.cuda() for t in cpu_args)
                legacy = module.matmul_f32_tiled(a, b, 256)
                adapted = module.matmul_f32_bk16(a, b, 256)
                self.assertTrue(torch.equal(legacy.view(torch.uint8), adapted.view(torch.uint8)))

    def test_current_stream_tails_and_invalid_inputs(self):
        configure_cuda_precision()
        module = load_advanced_f32_cuda()
        with torch.cuda.stream(torch.cuda.Stream()):
            a, b = _inputs('matmul_f32_bk32', (127, 257, 129), 2026, 'cuda')
            for task in MATMUL_BK:
                fn = getattr(module, task)
                torch.testing.assert_close(fn(a, b, 256), a @ b, atol=1e-4, rtol=1e-4)
        torch.cuda.synchronize()
        for task in MATMUL_BK:
            fn = getattr(module, task)
            for x, y, block in ((a.half(), b, 256), (a, b.half(), 256), (a[:, ::2], b, 256),
                                (a, b[:-1], 256), (a[:0], b, 256), (a, b, 32), (a, b, 1024)):
                with self.subTest(task=task, shape=x.shape, block=block), self.assertRaises(RuntimeError):
                    fn(x, y, block)


if __name__ == '__main__':
    unittest.main()
